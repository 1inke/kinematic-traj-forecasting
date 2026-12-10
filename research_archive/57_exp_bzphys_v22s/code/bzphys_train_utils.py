"""EXP-BZ-PHYS (Phase 57) training utilities: arm registry, model builder, masked I-B losses,
evaluation extras and the unified (O5) latency benchmark.

Integration into the trainer (copy of 55's train_eval_bzsel.py -> train_eval_bzphys.py), five points:
  (1) model, base_spec, spec = U57.build_model(arm, device, seed)        (replaces build_bzsel_model)
  (2) I-B losses:  loss_ib, ib_logs, frac = U57.ib_loss(model, aux, fut_aug, target_mask, spec)  (None -> skip);
      history[epoch]["ib_phys_masked_frac"] = epoch mean of frac (0.0 for arms without physics modes)
  (3) evaluate_dataset: metrics.update(physics_modes.phys_window_extras(paths_np, logits_np, fut_np, n_learned))
      with n_learned = U57.n_learned(model); add checks U57.phys_checks(metrics, n_learned, K);
      on the first test batch: bz_checks["phys_exact_maxabs_m"] = U57.phys_exact_maxabs(model, aux, agent_mask)
  (4) latency: bz_checks.update(U57.measure_latency_v5(model, spec, device))  (replaces measure_latencies)
  (5) SEEDS = U57.SEEDS (47..51); study tag "EXP-BZ-PHYS-V22S"; first batch: TrajectoryKinModelV5.assert_full_obs
Everything else (data, SE(2) augmentation, noise routing S.route_noise, EMA, schedule, losses_v2b,
E-stage robust evaluation) is the Phase 55 code unchanged.
"""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn

import bezier_decoder_v4 as V4
import bzsel_train_utils as S            # SIGMA_N2, SIGMA_N3, IB_ON, route_noise, TEST_SIGMAS, ...
import cp_codebook_decoder as CPCB       # ib_losses
import physics_modes as PM
from arms_demo_fair import ARM_SPECS_DEMO_FAIR
from art_decoder import ARTNonARDecoder
from demo_fair_decoder import TrajectoryDemoFairModel
from encoder_v22s import EncoderV22Spec

SEEDS = (47, 48, 49, 50, 51)             # fresh seeds: this phase is also the confirmation round (O4)
FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
SIGMA_N2, SIGMA_N3 = S.SIGMA_N2, S.SIGMA_N3   # 0.020 m, 0.030 m
K_TOTAL = 20

INC = dict(prior="none", cp_param="inc")                              # == Phase 55 C1_inc
PHI5_INC = dict(prior="gate", gate_input="phi", cp_param="inc")       # O6: phi6 dropped (H-S3 EQUIVALENT)
PHI6 = S.PHI6                                                         # Phase 55 C3phi6_N3 (confirmation)
P2 = ("zero", "last")
P3 = ("zero", "last", "mean4")

#   dec: "art"      Phase 55 A0 path (TrajectoryDemoFairModel, R_ART)        K = 20 learned
#        "bz"       TrajectoryKinModelV5 + BezierFreeDecoderV4(cfg)           K = cfg.num_modes (default 20)
#        "art_phys" TrajectoryKinModelV5 + PhysicsModeDecoder(ARTNonARDecoder(K-P), phys)
#        "bz_phys"  TrajectoryKinModelV5 + PhysicsModeDecoder(BezierFreeDecoderV4(cfg, K-P), phys)
#   sigma: training observation noise (m), full path; ib: I-B losses on Bezier learned modes
ARMS: dict[str, dict] = {
    # controls (rerun with seeds 47-51 = confirmation round)
    "A0":           dict(dec="art"),
    "A0_N2":        dict(dec="art", sigma=SIGMA_N2),
    "C1_inc":       dict(dec="bz", cfg=INC),
    "C3phi_inc_N2": dict(dec="bz", cfg=PHI5_INC, sigma=SIGMA_N2),
    "C3phi6_N3":    dict(dec="bz", cfg=PHI6, sigma=SIGMA_N3),
    # O9: physics hypothesis modes (K = 18 learned + 2 physics, or 17 + 3)
    "A0_P2":        dict(dec="art_phys", phys=P2),
    "C1inc_P2":     dict(dec="bz_phys", cfg=INC, phys=P2),
    "A0_P2_N2":     dict(dec="art_phys", phys=P2, sigma=SIGMA_N2),
    "C1inc_P2_N2":  dict(dec="bz_phys", cfg=INC, phys=P2, sigma=SIGMA_N2),
    "C1inc_P3":     dict(dec="bz_phys", cfg=INC, phys=P3),
    "C3phi_inc_N2_P2": dict(dec="bz_phys", cfg=PHI5_INC, phys=P2, sigma=SIGMA_N2),
    # isolation: 18 learned modes and nothing else (evaluated best-of-18)
    "C1inc_K18":    dict(dec="bz", cfg=dict(INC, num_modes=18)),
    # O7b: I-B losses off on the prior-free increment head
    "C1_inc_noIB":  dict(dec="bz", cfg=INC, ib=False),
}
STAGE_C = ["A0", "A0_N2", "C1_inc", "C3phi_inc_N2", "C3phi6_N3"]
STAGE_P = ["A0_P2", "C1inc_P2", "A0_P2_N2", "C1inc_P2_N2", "C1inc_P3", "C3phi_inc_N2_P2"]
STAGE_X = ["C1inc_K18", "C1_inc_noIB"]
# arm set to train, chosen by the Stage 0 decision (o9pre_ceiling.py -> STAGE0_SUMMARY.json "decision");
# identical to analyze_bzphys.STAGE_ARMS
STAGE_ARMS = {"GO": STAGE_C + STAGE_P + STAGE_X,
              "REDUCED": ["A0", "C1_inc", "A0_P2", "C1inc_P2", "C1inc_K18"],
              "STOP": ["A0", "A0_N2", "C1_inc", "C3phi_inc_N2", "C3phi6_N3", "C1_inc_noIB"]}
SEEDS_T2 = (52, 53, 54, 55, 56)          # Stage T2 (only if H-P1 bezier is DIRECTIONAL): C1_inc and C1inc_P2 only


def arm_spec(arm: str) -> dict:
    s = dict(ARMS[arm])
    s.setdefault("cfg", {})
    s.setdefault("sigma", 0.0)
    s.setdefault("path", "full")
    s.setdefault("phys", ())
    s.setdefault("ib", True)
    s["is_bezier"] = s["dec"] in ("bz", "bz_phys")
    s["ib_kw"] = S.IB_ON if (s["is_bezier"] and s["ib"]) else None
    s["needs_kx"] = s["cfg"].get("gate_feat", "phi5") == "phi6"
    return s


def seed_all(seed: int) -> None:          # == train_eval_bzsel.seed_all
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(arm: str, device: str, seed: int) -> tuple[nn.Module, dict, dict]:
    spec = arm_spec(arm)
    seed_all(seed)
    base_spec = ARM_SPECS_DEMO_FAIR["R_ART"]
    enc = EncoderV22Spec(copy.deepcopy(base_spec["enc_cfg"]))
    d = enc.cfg.d_model
    if spec["dec"] == "art":
        model = TrajectoryDemoFairModel(enc, copy.deepcopy(base_spec["dec_cfg"]))
    elif spec["dec"] == "bz":
        model = PM.TrajectoryKinModelV5(enc, V4.make_decoder(spec["cfg"]), needs_kx=spec["needs_kx"])
    else:
        k_l = K_TOTAL - len(spec["phys"])
        if spec["dec"] == "art_phys":
            base = ARTNonARDecoder(d_model=d, num_modes=k_l)
        else:
            base = V4.make_decoder(dict(spec["cfg"], num_modes=k_l))
        model = PM.TrajectoryKinModelV5(enc, PM.PhysicsModeDecoder(base, spec["phys"], d_model=d),
                                        needs_kx=spec["needs_kx"])
    return model.to(device), base_spec, spec


def n_learned(model: nn.Module) -> int:
    dec = model.decoder
    if isinstance(dec, PM.PhysicsModeDecoder):
        return dec.n_learned
    return int(dec.num_modes if hasattr(dec, "num_modes") else dec.cfg.num_modes)


def ib_loss(model: nn.Module, aux: dict, fut_aug: torch.Tensor, target_mask: torch.Tensor, spec: dict):
    """I-B losses on the Bezier learned modes; windows won by a physics mode are masked out
    (their ADE winner has no parameters, consistent with the WTA regression term). Returns (loss, logs, frac_masked)."""
    if spec["ib_kw"] is None:
        return None, {}, 0.0
    tm = target_mask
    frac = 0.0
    if isinstance(model.decoder, PM.PhysicsModeDecoder):
        win = PM.learned_win_mask(aux["Y_local"], fut_aug, aux["p_ref"], aux["R"], target_mask,
                                  model.decoder.n_learned)
        frac = float(1.0 - win.sum().item() / max(int(target_mask.sum().item()), 1))
        tm = win
    loss, logs = CPCB.ib_losses(PM.bezier_core(model.decoder), aux["dec_extra"], aux, fut_aug, tm, **spec["ib_kw"])
    return loss, logs, frac


def phys_checks(metrics: dict, n_learned_: int, k_total: int) -> dict:
    """Run-level summary of the physics extras (MC-P4 / MC-P5)."""
    out = {"n_learned": int(n_learned_), "k_total": int(k_total)}
    if k_total > n_learned_:
        w = metrics["winner_fde"]
        out["phys_win_rate_fde"] = float((w >= n_learned_).mean())
        out["phys_win_rate_by_mode"] = {int(j): float((w == j).mean()) for j in range(n_learned_, k_total)}
        out["top1_phys_rate"] = float(metrics["top1_is_phys"].mean())
        sg = metrics.get("speed_group")
        if sg is not None:
            out["phys_win_rate_by_group"] = {g: float((w[sg == i] >= n_learned_).mean()) if (sg == i).any() else None
                                             for i, g in enumerate(("static", "slow", "moving"))}
        out["minFDE_learned_mean"] = float(metrics["minFDE_learned"].mean())
    return out


@torch.no_grad()
def phys_exact_maxabs(model: nn.Module, aux: dict, agent_mask: torch.Tensor) -> float | None:
    """MC-P1 at run time: the physics block of Y_local against an independent closed form built from the
    observed positions aux["P"] (not from the velocity-bank matrix), real agents only. None if no physics modes."""
    dec = model.decoder
    if not isinstance(dec, PM.PhysicsModeDecoder):
        return None
    P, R = aux["P"], aux["R"]
    vel = {"zero": torch.zeros_like(P[:, :, -1]), "last": P[:, :, 7] - P[:, :, 6], "mean4": (P[:, :, 7] - P[:, :, 3]) / 4.0}
    t = torch.arange(1, dec.pred_len + 1, device=P.device, dtype=P.dtype).view(1, 1, -1, 1)
    ref = torch.stack([t * torch.einsum("bnji,bnj->bni", R, vel[n]).unsqueeze(2) for n in dec.phys], 2)  # [B,N,P,T,2]
    got = aux["Y_local"][:, :, dec.n_learned:]
    return float((got - ref).abs().amax(dim=(-3, -2, -1))[agent_mask].max().item())


@torch.no_grad()
def measure_latency_v5(model: nn.Module, spec: dict, device: str, B: int = 16, N: int = 8, iters: int = 100) -> dict:
    """O5: one protocol for every arm = decoder-side work per forward (velocity bank and second differences
    where the arm needs them, then the decoder), timed with a single sync at each end. ART controls: decoder only."""
    model.eval()
    d = model.encoder.cfg.d_model
    E = torch.randn((B, N, d), device=device)
    p_ref = torch.randn((B, N, 2), device=device)
    th = torch.rand((B, N), device=device) * 6.283185307
    R = torch.stack((torch.stack((torch.cos(th), -torch.sin(th)), -1), torch.stack((torch.sin(th), torch.cos(th)), -1)), -2)
    P = torch.randn((B, N, 8, 2), device=device)
    av = torch.ones((B, N, 8), dtype=torch.bool, device=device)

    if spec["dec"] == "art":
        fn = lambda: model.decoder(E, (p_ref, R))                                   # noqa: E731
    else:
        fn = lambda: model.decoder(E, (p_ref, R), *model.kinematics(P, av))         # noqa: E731

    def _bench(f) -> float:
        for _ in range(20):
            f()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            f()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    return {"lat_v5_ms": float(_bench(fn)), "lat_B": B, "lat_N": N}

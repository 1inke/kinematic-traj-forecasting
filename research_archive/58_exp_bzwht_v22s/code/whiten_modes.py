"""EXP-BZ-WHT (Phase 58) core module: whitened and speed-conditional increment heads for the Bezier decoder.

Only the last layer of the learned Bezier head changes (bezier_decoder_v3.CumsumLinear -> WhitenedIncrementHead):

    control (inc) : d = W_c h + b_c                 P_i = d_1 + ... + d_i
    this phase    : d = s(v) * (A (W_z h + b_z))    P_i = d_1 + ... + d_i
                    A, s(v) fixed buffers from Stage 0 (whiten_fit.py, training windows of the fold only)
                    W_z, b_z initialised as A^{-1} W_c, A^{-1} b_c of the control built with the same seed
                    -> "global" arms start from exactly the control's function; "speed" arms from control * s(v)

Trainable parameters, prior, physics modes, losses, data and schedule are those of Phase 57.

Integration into the trainer (copy of 57's train_eval_bzphys.py -> train_eval_bzwht.py), see design doc §7.
"""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

import bezier_decoder_v3 as V3
import bezier_decoder_v4 as V4
import bzphys_train_utils as U57
import bzsel_train_utils as S
import physics_modes as PM
import whiten_fit as WF
from arms_demo_fair import ARM_SPECS_DEMO_FAIR
from encoder_v22s import EncoderV22Spec

STUDY = "EXP-BZ-WHT-V22S"
SEEDS = (47, 48, 49, 50, 51)
FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
INC, PHI5_INC, P2, SIGMA_N2 = U57.INC, U57.PHI5_INC, U57.P2, U57.SIGMA_N2

#   dec "bz" / "bz_phys" / "art" / "art_phys": built by the Phase 57 builder (unchanged)
#   dec "bzw" / "bzw_phys": BezierWhitenedDecoder (alone / inside PhysicsModeDecoder with K = 18 + 2)
#   wmode: whiten_fit mode; wprior: target definition used to fit it ("none" or "cv")
ARMS: dict[str, dict] = {
    # family A: no prior, no physics modes (cleanest test of the head coordinates)
    "C1_inc":      dict(dec="bz", cfg=INC),                                                  # control
    "C1_wht":      dict(dec="bzw", cfg=INC, wmode="global", wprior="none"),
    "C1_swht":     dict(dec="bzw", cfg=INC, wmode="speed", wprior="none"),
    # family B: Phase 57 final configuration (gated phi5 prior + increments + 2 cm noise + 2 physics modes)
    "F0":          dict(dec="bz_phys", cfg=PHI5_INC, phys=P2, sigma=SIGMA_N2),               # control == P57 C3phi_inc_N2_P2
    "F_wht":       dict(dec="bzw_phys", cfg=PHI5_INC, phys=P2, sigma=SIGMA_N2, wmode="global", wprior="cv"),
    "F_swht":      dict(dec="bzw_phys", cfg=PHI5_INC, phys=P2, sigma=SIGMA_N2, wmode="speed", wprior="cv"),
    # ART reference on the same backend
    "A0_N2":       dict(dec="art", sigma=SIGMA_N2),
    # optional
    "C1_swht_iso": dict(dec="bzw", cfg=INC, wmode="speed_iso", wprior="none"),
    "F0_noIB":     dict(dec="bz_phys", cfg=PHI5_INC, phys=P2, sigma=SIGMA_N2, ib=False),
    "A0_P2_N2":    dict(dec="art_phys", phys=P2, sigma=SIGMA_N2),
}
CORE = ["C1_inc", "C1_wht", "C1_swht", "F0", "F_wht", "A0_N2"]          # Stage T1, 150 runs
SECOND = ["F_swht", "C1_swht_iso"]                                       # Stage T2, only if the T2 trigger holds (doc §4)
OPTIONAL = ["F0_noIB", "A0_P2_N2"]                                       # paper table / Phase 57 O10c
CONTROL_OF = {"C1_wht": "C1_inc", "C1_swht": "C1_inc", "C1_swht_iso": "C1_inc", "F_wht": "F0", "F_swht": "F0"}
WHITEN_FILES = sorted({(a["wmode"], a["wprior"]) for a in ARMS.values() if "wmode" in a})


def arm_spec(arm: str) -> dict:
    s = dict(ARMS[arm])
    s.setdefault("cfg", {})
    s.setdefault("sigma", 0.0)
    s.setdefault("path", "full")
    s.setdefault("phys", ())
    s.setdefault("ib", True)
    s.setdefault("wmode", None)
    s.setdefault("wprior", None)
    s["is_bezier"] = s["dec"] in ("bz", "bz_phys", "bzw", "bzw_phys")
    s["ib_kw"] = S.IB_ON if (s["is_bezier"] and s["ib"]) else None
    s["needs_kx"] = False
    return s


def whiten_path(whiten_dir: str | Path, fold: str, wmode: str, wprior: str) -> Path:
    return Path(whiten_dir) / f"WHITEN_{fold}_{wmode}_{wprior}.json"


# ----------------------------------------------------------------------------- head and decoder
class WhitenedIncrementHead(nn.Module):
    """Drop-in for bezier_decoder_v3.CumsumLinear: forward(x [...,d]) -> cumulated control points [..., m*2]."""

    def __init__(self, d_model: int, m: int, W: dict, init_from: tuple[Tensor, Tensor] | None = None) -> None:
        super().__init__()
        self.m = m
        with torch.random.fork_rng(devices=[]):            # keep the global RNG stream equal to the control arm
            self.lin = nn.Linear(d_model, m * 2)
        A = torch.tensor(W["A"], dtype=torch.float64)
        assert A.shape == (2 * m, 2 * m)
        self.register_buffer("A", A.float())
        self.register_buffer("L", torch.tril(torch.ones(m, m)))
        law = W.get("law")
        self.use_speed = law is not None
        beta = torch.zeros(2 * m)
        if law is not None:
            beta[0::2], beta[1::2] = float(law["beta_long"]), float(law["beta_lat"])
        self.register_buffer("beta", beta)
        self.v_ref = float(law["v_ref"]) if law is not None else 1.0
        self._speed: Tensor | None = None
        if init_from is not None:                          # transport the control's initial map: A W_z = W_c
            Wc, bc = init_from
            Ainv = torch.linalg.inv(A)
            with torch.no_grad():
                self.lin.weight.copy_((Ainv @ Wc.double()).float())
                self.lin.bias.copy_((Ainv @ bc.double()).float())

    def scale(self, speed: Tensor) -> Tensor:
        """speed [...] (m/s) -> s(v) [..., 2m]; same law as whiten_fit.speed_scale."""
        x = speed.clamp(WF.V_LO, WF.V_HI) / self.v_ref
        return torch.exp(torch.log(x).unsqueeze(-1) * self.beta)

    def increments(self, x: Tensor) -> Tensor:
        dflat = self.lin(x) @ self.A.T
        if self.use_speed:
            if self._speed is None:
                raise RuntimeError("speed-conditional head: the decoder must set _speed before calling the head")
            s = self.scale(self._speed)                    # [B,N,2m]
            dflat = dflat * (s.unsqueeze(-2) if dflat.dim() == s.dim() + 1 else s)
        return dflat

    def forward(self, x: Tensor) -> Tensor:
        y = self.increments(x).unflatten(-1, (self.m, 2))
        return torch.einsum("ij,...jd->...id", self.L, y).flatten(-2)


class BezierWhitenedDecoder(V4.BezierFreeDecoderV4):
    """BezierFreeDecoderV4 (cp_param="inc") whose CumsumLinear is replaced by WhitenedIncrementHead."""

    def __init__(self, cfg: V4.BZ4Config, W: dict) -> None:
        assert cfg.cp_param == "inc", "whitening is defined on the increment head"
        super().__init__(cfg)
        fh = self.free_head
        assert isinstance(fh, V3.CumsumLinear)
        self.free_head = WhitenedIncrementHead(cfg.d_model, self.m, W,
                                               init_from=(fh.weight.detach().clone(), fh.bias.detach().clone()))
        law = W.get("law")
        self.whiten_meta = {"mode": W["mode"], "prior": W.get("prior"), "fold": W.get("fold"), "kappa": W["kappa"],
                            "A_sha256": W["A_sha256"],
                            "law": None if law is None else {k: law[k] for k in ("beta_long", "beta_lat", "v_ref")}}

    def forward(self, E: Tensor, frame_info, v_bank: Tensor, kin_extra: Tensor | None = None):
        if self.free_head.use_speed:     # last-step speed of the input the model sees (noisy in N2 arms), m/s
            self.free_head._speed = v_bank[..., 1, :].norm(dim=-1) / self.cfg.dt
        try:
            return super().forward(E, frame_info, v_bank, kin_extra)
        finally:
            self.free_head._speed = None

    def folded(self):
        raise NotImplementedError("Phase 58 measures latency unfolded (U57.measure_latency_v5 does not fold)")


def make_decoder(cfg_overrides: dict, W: dict) -> BezierWhitenedDecoder:
    return BezierWhitenedDecoder(replace(V4.BZ4Config(), **cfg_overrides), W)


def build_model(arm: str, device: str, seed: int, *, fold: str, whiten_dir: str | Path) -> tuple[nn.Module, dict, dict]:
    spec = arm_spec(arm)
    if spec["dec"] in ("art", "bz", "bz_phys", "art_phys"):
        key = f"_P58_{arm}"
        U57.ARMS[key] = {k: v for k, v in ARMS[arm].items() if k != "ib"}
        model, base_spec, _ = U57.build_model(key, device, seed)
        return model, base_spec, spec
    W = json.loads(whiten_path(whiten_dir, fold, spec["wmode"], spec["wprior"]).read_text(encoding="utf-8"))
    assert (W["mode"], W["prior"], W["fold"]) == (spec["wmode"], spec["wprior"], fold), "whitening file mismatch"
    U57.seed_all(seed)                                     # same construction order as U57.build_model
    base_spec = ARM_SPECS_DEMO_FAIR["R_ART"]
    enc = EncoderV22Spec(copy.deepcopy(base_spec["enc_cfg"]))
    d = enc.cfg.d_model
    if spec["dec"] == "bzw":
        dec = make_decoder(spec["cfg"], W)
    else:
        k_l = U57.K_TOTAL - len(spec["phys"])
        dec = PM.PhysicsModeDecoder(make_decoder(dict(spec["cfg"], num_modes=k_l), W), spec["phys"], d_model=d)
    model = PM.TrajectoryKinModelV5(enc, dec, needs_kx=False)
    return model.to(device), base_spec, spec


def whiten_meta(model: nn.Module) -> dict | None:
    core = PM.bezier_core(model.decoder)
    return getattr(core, "whiten_meta", None)


# ----------------------------------------------------------------------------- evaluation extras
def long_lat_extras(y_local: np.ndarray, gt_local: np.ndarray) -> dict:
    """y_local [M,K,T,2] predictions, gt_local [M,T,2], both in the local frame (x = last observed heading).
    Signed along/lateral error of the FDE winner at the last frame, and mean |along| / |lateral| over all
    frames of the ADE winner. Saved into METRICS.npz."""
    y = np.asarray(y_local, np.float64)
    e = y - np.asarray(gt_local, np.float64)[:, None]
    n = np.linalg.norm(e, axis=-1)
    kf, ka = n[:, :, -1].argmin(1), n.mean(-1).argmin(1)
    r = np.arange(len(y))
    return {"fde_err_long": e[r, kf, -1, 0], "fde_err_lat": e[r, kf, -1, 1],
            "ade_abs_long": np.abs(e[r, ka, :, 0]).mean(-1), "ade_abs_lat": np.abs(e[r, ka, :, 1]).mean(-1)}


@torch.no_grad()
def realized_head_targets(model: nn.Module, past: Tensor, future: Tensor, avail_mask: Tensor, agent_mask: Tensor,
                          target_mask: Tensor) -> np.ndarray:
    """Targets the learned head must output for the ground truth, given the arm's own prior (clean input):
    inc head z* = d*; whitened heads z* = A^{-1}(d* / s(v)). Returns [M, 2m] (target agents only)."""
    _, _, aux = model(past, avail_mask, agent_mask, past_prior=past, target_mask=target_mask)
    dec = PM.bezier_core(model.decoder)
    tm = target_mask
    R, p_ref = aux["R"][tm], aux["p_ref"][tm]
    gt = torch.einsum("mji,mtj->mti", R, future[tm] - p_ref.unsqueeze(1)).double()
    Pstar = torch.einsum("ct,mtd->mcd", torch.linalg.pinv(dec.B.double()), gt)
    c = aux["dec_extra"]["prior"][tm].double()             # [M, m, 2] control-point prior (zeros for prior="none")
    m = Pstar.shape[1]
    d = torch.einsum("ij,mjd->mid", torch.linalg.inv(torch.tril(torch.ones(m, m, dtype=torch.float64, device=Pstar.device))), Pstar - c)
    d = d.reshape(len(d), -1)
    head = dec.free_head
    if isinstance(head, WhitenedIncrementHead):
        if head.use_speed:
            v = aux["P"][tm][:, 7] - aux["P"][tm][:, 6]
            d = d / head.scale((v.norm(dim=-1) / dec.cfg.dt).double())
        d = torch.linalg.solve(head.A.double(), d.T).T
    return d.cpu().numpy()


def realized_head_summary(model: nn.Module, train_ds, device: str, n_batches: int = 50, batch_size: int = 32) -> dict:
    """MC-W4: conditioning of the realized head targets on clean training windows (EMA model, eval mode)."""
    from torch.utils.data import DataLoader
    from eth_ucy_untruncated import SceneBatchSampler, collate_scenes
    model.eval()
    sampler = SceneBatchSampler(train_ds.scene_sizes, batch_size=batch_size, seed=12345, shuffle=True, bucket_jitter=2)
    sampler.set_epoch(1)
    Z = []
    for j, b in enumerate(DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_scenes)):
        if j >= n_batches:
            break
        tm = b["target_mask"].to(device)
        if not tm.any():
            continue
        Z.append(realized_head_targets(model, b["past"].to(device), b["future"].to(device), b["avail_mask"].to(device),
                                       b["agent_mask"].to(device), tm))
    Z = np.concatenate(Z)
    return {"n": int(len(Z)), "cond": WF.cond_of(Z), "rms": np.sqrt(np.diag(np.cov(Z, rowvar=False))).tolist()}

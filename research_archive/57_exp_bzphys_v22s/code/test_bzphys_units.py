"""CPU unit tests for EXP-BZ-PHYS with the real repository modules (no data, no GPU).

    python test_bzphys_units.py --code48 <research_archive/48_demo_fair_v22s/code> \
                                --code55 <research_archive/55_exp_bzsel_v22s/code>

T1 build all arms: parameter counts, K_learned, K_total
T2 physics modes are exact: zero = p_last, last = p_last + t (p7 - p6), mean4 = p_last + t (p7 - p3)/4   (MC-P1)
T3 no gradient reaches any parameter through the physics modes                                           (MC-P2)
T4 decoder_v2b_loss + masked I-B loss run; mask = windows whose ADE winner is learned                      (MC-P6)
T5 TrajectoryKinModelV5 == Phase 55 TrajectoryKinModel (same weights, same outputs) and same init weights (MC-R0)
T6 evaluation extras and run-level physics checks
T7 unified latency benchmark runs
T8 run-time MC-P1 check (phys_exact_maxabs) is <= 1e-5 m on physics arms and None elsewhere
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

RESULTS: dict[str, bool] = {}


def check(name: str, ok: bool, **info) -> None:
    RESULTS[name] = bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info if info else ''}")


def synth_batch(B: int = 2, N: int = 6, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn((B, N, 1, 2), generator=g) * 0.4                      # m/frame
    past = torch.cumsum(v.expand(B, N, 8, 2) + 0.02 * torch.randn((B, N, 8, 2), generator=g), dim=2)
    past[:, 0] = past[:, 0, -1:].expand(-1, 8, -1)                        # agent 0 stands still
    fut = past[:, :, -1:] + torch.cumsum(v.expand(B, N, 12, 2), dim=2)
    fut[:, 0] = past[:, 0, -1:].expand(-1, 12, -1)                        # ... and keeps standing (zero mode wins)
    agent_mask = torch.ones((B, N), dtype=torch.bool)
    avail = torch.ones((B, N, 8), dtype=torch.bool)
    target = torch.ones((B, N), dtype=torch.bool)
    return past, fut, avail, agent_mask, target


def param_hash(m: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code48", required=True)
    ap.add_argument("--code55", required=True)
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    for p in (str(here), a.code55, a.code48):
        if p not in sys.path:
            sys.path.insert(0, p)
    import bzphys_train_utils as U
    import bzsel_train_utils as S
    import bezier_decoder_v4 as V4
    import physics_modes as PM
    from losses_v2b import decoder_v2b_loss

    dev = "cpu"
    past, fut, avail, am, tm = synth_batch()

    # T1
    counts = {}
    for arm in U.ARMS:
        model, base_spec, spec = U.build_model(arm, dev, seed=47)
        counts[arm] = (int(sum(p.numel() for p in model.decoder.parameters())), U.n_learned(model),
                       int(model.decoder.num_modes) if hasattr(model.decoder, "num_modes") else
                       int(getattr(model.decoder, "dec_cfg", None).num_modes if hasattr(model.decoder, "dec_cfg") else 20))
    print("decoder params / K_learned / K_total:", counts)
    check("T1_phys_arms_K20", all(counts[a][2] == 20 for a in U.STAGE_P), K={a: counts[a][2] for a in U.STAGE_P})
    check("T1_param_delta_vs_control_small",
          abs(counts["C1inc_P2"][0] - counts["C1_inc"][0]) <= 200 and abs(counts["C1inc_P3"][0] - counts["C1_inc"][0]) <= 300,
          C1inc_P2=counts["C1inc_P2"][0] - counts["C1_inc"][0], C1inc_P3=counts["C1inc_P3"][0] - counts["C1_inc"][0])

    # T2 / T3 / T4 on every physics arm
    for arm in U.STAGE_P:
        model, base_spec, spec = U.build_model(arm, dev, seed=47)
        model.train()
        Yw, lg, aux = model(past, avail, am, p_cur=1.0, target_mask=tm)
        kl = U.n_learned(model)
        P = past
        p_last = P[:, :, -1]
        t = torch.arange(1, 13, dtype=P.dtype).view(1, 1, 12, 1)
        refs = {"zero": p_last.unsqueeze(2).expand(-1, -1, 12, -1),
                "last": p_last.unsqueeze(2) + t * (P[:, :, 7] - P[:, :, 6]).unsqueeze(2),
                "mean4": p_last.unsqueeze(2) + t * ((P[:, :, 7] - P[:, :, 3]) / 4).unsqueeze(2)}
        err = max(float((Yw[:, :, kl + j].detach() - refs[n]).abs().max()) for j, n in enumerate(spec["phys"]))
        check(f"T2_{arm}_physics_exact", err <= 1e-5, max_abs_m=err, K=int(Yw.shape[2]))
        pe = U.phys_exact_maxabs(model, aux, am)
        check(f"T8_{arm}_runtime_exact_check", pe is not None and pe <= 1e-5, max_abs_m=pe)
        params = [p for p in model.parameters() if p.requires_grad]
        grads = torch.autograd.grad(aux["Y_local"][:, :, kl:].sum() + Yw[:, :, kl:].sum(), params,
                                    allow_unused=True, retain_graph=True)
        leak = max((float(g.abs().max()) for g in grads if g is not None), default=0.0)
        check(f"T3_{arm}_no_grad_leak", leak == 0.0, max_grad=leak)
        loss, detail = decoder_v2b_loss(model, Yw, lg, aux, fut, tm, am, lam_anc=0.0, w_cls=0.2,
                                        w_ts=0.0, w_m=0.0, soft_weight=0.15)
        ok_loss = bool(torch.isfinite(loss))
        win = PM.learned_win_mask(aux["Y_local"], fut, aux["p_ref"], aux["R"], tm, kl)
        if spec["ib_kw"] is not None:
            l_ib, logs, frac = U.ib_loss(model, aux, fut, tm, spec)
            ok_ib = bool(torch.isfinite(l_ib)) and abs(frac - (1 - win.float().mean().item())) < 1e-9
            (loss + l_ib).backward()
        else:
            ok_ib, frac = True, float(1 - win.float().mean().item())
            loss.backward()
        check(f"T4_{arm}_loss_and_ib_mask", ok_loss and ok_ib and (~win[:, 0]).all().item(),
              frac_phys_win=round(frac, 3), standers_won_by_physics=bool((~win[:, 0]).all().item()))

    # T4b: learned_win_mask on a hand-made case with known winners (K = 2 learned + 1 physics)
    Yl = torch.zeros((1, 3, 3, 12, 2))
    Yl[0, 0, 0, :, 0] = 1.0           # agent 0: learned mode 0 sits at x = 1 (GT at x = 1)  -> learned wins
    Yl[0, 1, 2, :, 0] = 2.0           # agent 1: physics mode at x = 2 (GT at x = 2)          -> physics wins
    gt = torch.zeros((1, 3, 12, 2)); gt[0, 0, :, 0] = 1.0; gt[0, 1, :, 0] = 2.0; gt[0, 2, :, 0] = 5.0
    p_ref = torch.zeros((1, 3, 2)); Rm = torch.eye(2).expand(1, 3, 2, 2)
    tmask = torch.tensor([[True, True, False]])                         # agent 2 is not a target
    wm = PM.learned_win_mask(Yl, gt, p_ref, Rm, tmask, n_learned=2)
    check("T4b_learned_win_mask_known_winners", wm.tolist() == [[True, False, False]], mask=wm.tolist())

    # T5: V5 == Phase 55 TrajectoryKinModel, identical init
    m5, _, _ = U.build_model("C1_inc", dev, seed=47)
    U.seed_all(47)
    import copy
    from arms_demo_fair import ARM_SPECS_DEMO_FAIR
    from encoder_v22s import EncoderV22Spec
    enc = EncoderV22Spec(copy.deepcopy(ARM_SPECS_DEMO_FAIR["R_ART"]["enc_cfg"]))
    m55 = S.TrajectoryKinModel(enc, V4.make_decoder(S.ARMS["C1_inc"]["cfg"]))
    check("T5_same_init_weights_as_phase55", param_hash(m5) == param_hash(m55))
    m5.eval(); m55.eval()
    with torch.no_grad():
        y5 = m5(past, avail, am, p_cur=1.0, target_mask=tm)[0]
        y55 = m55(past, avail, am, p_cur=1.0, target_mask=tm)[0]
    check("T5_V5_equals_phase55_wrapper", float((y5 - y55).abs().max()) <= 1e-6, max_abs=float((y5 - y55).abs().max()))
    m6, _, sp6 = U.build_model("C3phi6_N3", dev, seed=47)
    U.seed_all(47)
    enc = EncoderV22Spec(copy.deepcopy(ARM_SPECS_DEMO_FAIR["R_ART"]["enc_cfg"]))
    m6_55 = S.TrajectoryKinModel(enc, V4.make_decoder(S.ARMS["C3phi6_N3"]["cfg"]))
    m6.eval(); m6_55.eval()
    with torch.no_grad():
        d6 = float((m6(past, avail, am, p_cur=1.0, target_mask=tm)[0] - m6_55(past, avail, am, p_cur=1.0, target_mask=tm)[0]).abs().max())
    check("T5_V5_phi6_equals_phase55_wrapper", d6 <= 1e-6 and param_hash(m6) == param_hash(m6_55), max_abs=d6)

    # T6: evaluation extras
    model, _, spec = U.build_model("C1inc_P2", dev, seed=47)
    model.eval()
    with torch.no_grad():
        Yw, lg, aux = model(past, avail, am, p_cur=1.0, target_mask=tm)
    paths = Yw[tm].numpy(); logits = lg[tm].numpy(); fu = fut[tm].numpy()
    ex = PM.phys_window_extras(paths, logits, fu, U.n_learned(model))
    ex["speed_group"] = np.zeros(len(paths), dtype=np.int8)
    pc = U.phys_checks(ex, U.n_learned(model), paths.shape[1])
    check("T6_extras", set(ex) >= {"winner_fde", "minFDE_learned", "top1_is_phys", "minFDE_phys"} and 0 <= pc["phys_win_rate_fde"] <= 1,
          phys_win_rate=round(pc["phys_win_rate_fde"], 3))
    m_np, _, _ = U.build_model("C1_inc", dev, seed=47)
    with torch.no_grad():
        _, _, aux_np = m_np(past, avail, am, p_cur=1.0, target_mask=tm)
    check("T8_no_physics_returns_None", U.phys_exact_maxabs(m_np, aux_np, am) is None)

    # T7: latency
    lats = {}
    for arm in ("A0", "C1_inc", "C1inc_P2", "A0_P2", "C3phi6_N3"):
        mdl, _, sp = U.build_model(arm, dev, seed=47)
        lats[arm] = round(U.measure_latency_v5(mdl, sp, dev, iters=20)["lat_v5_ms"], 3)
    check("T7_latency_runs", all(v > 0 for v in lats.values()), cpu_ms=lats)

    print("ALL_PASS" if all(RESULTS.values()) else "SOME_FAIL", f"{sum(RESULTS.values())}/{len(RESULTS)}")


if __name__ == "__main__":
    main()

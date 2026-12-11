"""Unit tests for the EXP-BZ-WHT core code (CPU, real repository modules, synthetic inputs).

    python test_whiten_units.py --code48 research_archive/48_demo_fair_v22s/code \
                                --code57 research_archive/57_exp_bzphys_v22s/code
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code48", required=True)
    ap.add_argument("--code57", required=True)
    a = ap.parse_args()
    sys.path[:0] = [str(Path(__file__).resolve().parent), a.code57, a.code48]

    import numpy as np
    import torch
    import bezier_decoder_v2 as V2
    import bzphys_train_utils as U57
    import whiten_fit as WF
    import whiten_modes as W58
    from losses_v2b import decoder_v2b_loss

    res: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, info: str = "") -> None:
        res.append((name, bool(ok), info))
        print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info else ""))

    rng = np.random.default_rng(0)

    # T1 basis identical to the repository basis
    B = WF.bernstein_B()
    check("T1 basis == bezier_decoder_v2.build_bases(5, 12)['B']",
          np.abs(B - V2.build_bases(5, 12)["B"].double().numpy()).max() < 1e-6)

    # T2 target increments
    dtrue = rng.normal(size=(50, 5, 2))
    Y = np.einsum("tc,mcd->mtd", B, np.cumsum(dtrue, 1))
    check("T2a exact Bezier future -> increments recovered",
          np.abs(WF.target_increments(Y, np.zeros((50, 2)), "none").reshape(50, 5, 2) - dtrue).max() < 1e-9)
    v = rng.normal(size=(50, 2)) * 0.4
    Ycv = np.arange(1, 13)[None, :, None] * v[:, None, :]
    check("T2b constant velocity -> five equal increments (12/5) v",
          np.abs(WF.target_increments(Ycv, v, "none").reshape(50, 5, 2) - 2.4 * v[:, None, :]).max() < 1e-9)
    check("T2c cv prior removes a constant-velocity future exactly", np.abs(WF.target_increments(Ycv, v, "cv")).max() < 1e-9)

    # T3 global whitening
    Q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    Csyn = Q @ np.diag(np.geomspace(1.0, 0.01, 10)) @ Q.T
    X = rng.multivariate_normal(np.zeros(10), Csyn, size=20000)
    sp = rng.uniform(0.0, 2.0, 20000)
    Wg = WF.fit_whitening(X, sp, "global")
    check("T3a global: head-target conditioning == 1", Wg["cond_head"] < 1.0001, f"cond_inc {Wg['cond_inc']:.1f}")
    check("T3b global: mean squared singular value of A == 1", abs(Wg["mean_sq_singular_A"] - 1.0) < 1e-9)

    # T4 speed law
    sp4 = rng.uniform(0.2, 1.8, 40000)
    Xs = rng.normal(size=(40000, 10))
    Xs[:, 1::2] *= sp4[:, None] ** 0.4
    Ws = WF.fit_whitening(Xs, sp4, "speed")
    check("T4a speed law recovered (beta_lat 0.4, beta_long 0)",
          abs(Ws["law"]["beta_lat"] - 0.4) < 0.05 and abs(Ws["law"]["beta_long"]) < 0.05,
          f"beta_lat {Ws['law']['beta_lat']:.3f}, beta_long {Ws['law']['beta_long']:.3f}")
    check("T4b speed: head-target conditioning == 1", Ws["cond_head"] < 1.0001)
    Wi = WF.fit_whitening(Xs, sp4, "speed_iso")
    check("T4c speed_iso: one exponent for both axes", Wi["law"]["beta_long"] == Wi["law"]["beta_lat"])

    # synthetic whitening files for one fold
    tmp = Path(tempfile.mkdtemp())
    for mode, prior in W58.WHITEN_FILES:
        W = WF.fit_whitening(X if mode == "global" else Xs, sp if mode == "global" else sp4, mode)
        W.update({"fold": "hotel", "prior": prior})
        W58.whiten_path(tmp, "hotel", mode, prior).write_text(json.dumps(W), encoding="utf-8")
    build = lambda arm: W58.build_model(arm, "cpu", 47, fold="hotel", whiten_dir=tmp)  # noqa: E731

    # T5 parameter counts equal to the controls; T6 RNG stream and initial function identical (global)
    Bn, N = 2, 4
    g = torch.Generator().manual_seed(1)
    past = (torch.randn(Bn, N, 8, 2, generator=g) * 0.3).cumsum(2)
    future = past[:, :, -1:, :] + (torch.randn(Bn, N, 12, 2, generator=g) * 0.3).cumsum(2)
    av = torch.ones(Bn, N, 8, dtype=torch.bool)
    am = torch.ones(Bn, N, dtype=torch.bool)
    tm = am.clone()
    for arm, ctrl in W58.CONTROL_OF.items():
        m, _, _ = build(arm)
        rs_arm = torch.get_rng_state().clone()
        mc, _, _ = build(ctrl)
        rs_ctl = torch.get_rng_state().clone()
        np_arm = sum(p.numel() for p in m.decoder.parameters())
        np_ctl = sum(p.numel() for p in mc.decoder.parameters())
        check(f"T5 {arm}: decoder parameters == {ctrl}", np_arm == np_ctl, f"{np_arm} vs {np_ctl}")
        check(f"T6a {arm}: global RNG state after build == {ctrl}", torch.equal(rs_arm, rs_ctl))
        m.eval(), mc.eval()
        with torch.no_grad():
            _, _, ax = m(past, av, am, past_prior=past, target_mask=tm)
            _, _, axc = mc(past, av, am, past_prior=past, target_mask=tm)
        diff = float((ax["Y_local"] - axc["Y_local"]).abs().max())
        if W58.ARMS[arm]["wmode"] == "global":
            check(f"T6b {arm}: initial outputs identical to {ctrl}", diff < 1e-5, f"max |dY| {diff:.2e}")
        else:
            check(f"T6b {arm}: initial outputs differ from {ctrl} (speed scaling active)", diff > 1e-4, f"max |dY| {diff:.2e}")

    # T7 speed head: increments = s(v) * control increments, s from the same law as whiten_fit
    ms, _, _ = build("C1_swht")
    mc, _, _ = build("C1_inc")
    hs, hc = ms.decoder.free_head, mc.decoder.free_head
    x = torch.randn(Bn, N, 20, 64, generator=g)
    spd = torch.rand(Bn, N, generator=g) * 2.5
    with torch.no_grad():
        dc = torch.nn.Linear.forward(hc, x)
        hs._speed = spd
        ds = hs.increments(x)
        hs._speed = None
    s_np = WF.speed_scale(spd.reshape(-1).numpy(), Ws["law"]).reshape(Bn, N, 1, 10)
    check("T7 speed head: d = s(v) * d_control at init", np.abs(ds.numpy() - s_np * dc.numpy()).max() < 1e-5)

    # T8 one training step on a whitened physics arm: v2b loss + masked I-B, finite non-zero gradients
    mf, base_spec, spec = build("F_swht")
    mf.train()
    Yw, lg, aux = mf(past, av, am, past_prior=past, target_mask=tm)
    loss, _ = decoder_v2b_loss(mf, Yw, lg, aux, future, tm, am, lam_anc=float(base_spec["lam_anc"]),
                               w_cls=float(base_spec["w_cls"]), w_ts=float(base_spec["w_ts"]),
                               w_m=float(base_spec["w_m"]), soft_weight=0.15)
    lib, _, _ = U57.ib_loss(mf, aux, future, tm, spec)
    (loss + lib).backward()
    gw = mf.decoder.base.free_head.lin.weight.grad
    check("T8 F_swht: backward through v2b + I-B, head gradient finite and non-zero",
          gw is not None and bool(torch.isfinite(gw).all()) and float(gw.abs().sum()) > 0)

    # T9 realized head targets: A z* reproduces d* computed independently in NumPy (C1_wht, prior none)
    mw, _, _ = build("C1_wht")
    mw.eval()
    z = W58.realized_head_targets(mw, past, future, av, am, tm)
    with torch.no_grad():
        _, _, ax = mw(past, av, am, past_prior=past, target_mask=tm)
    gt = torch.einsum("mji,mtj->mti", ax["R"][tm], future[tm] - ax["p_ref"][tm].unsqueeze(1)).numpy()
    d_np = WF.target_increments(gt, np.zeros((len(gt), 2)), "none")
    A = mw.decoder.free_head.A.double().numpy()
    check("T9 realized head targets: A z* == d*", np.abs(z @ A.T - d_np).max() < 1e-5)

    # T10 along/lateral extras on a hand-made case
    yl = np.zeros((1, 2, 12, 2))
    yl[0, 0, :, 0] = 1.0
    yl[0, 1, :, 1] = 0.3
    ll = W58.long_lat_extras(yl, np.zeros((1, 12, 2)))
    check("T10 long_lat_extras picks the winner and splits along/lateral",
          abs(ll["fde_err_lat"][0] - 0.3) < 1e-12 and ll["fde_err_long"][0] == 0.0 and abs(ll["ade_abs_lat"][0] - 0.3) < 1e-12)

    # T11 latency benchmark path runs unfolded for whitened arms
    lat = U57.measure_latency_v5(mf, spec, "cpu", B=4, N=4, iters=3)
    check("T11 measure_latency_v5 runs on a whitened arm", lat["lat_v5_ms"] > 0, f"{lat['lat_v5_ms']:.2f} ms (CPU)")

    n_fail = sum(not ok for _, ok, _ in res)
    print(f"\n{len(res) - n_fail}/{len(res)} PASS")
    return int(n_fail > 0)


if __name__ == "__main__":
    raise SystemExit(main())

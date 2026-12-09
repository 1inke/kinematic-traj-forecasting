"""Local preflight for EXP-BZ-OPT (MC-B, MC-D init, MC-E, MC-G folding, MC-I, C0==A1B, 1-ep CUDA smoke)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

if sys.platform == "win32":
    _lib_bin = Path(sys.executable).parent / "Library" / "bin"
    if _lib_bin.is_dir():
        os.add_dll_directory(str(_lib_bin))
        os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")

ROOT = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parent
CODE48 = ROOT / "github_exports" / "kinematic-traj-forecasting_20261115" / "research_archive" / "48_demo_fair_v22s" / "code"
sys.path.insert(0, str(CODE48))
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import bezier_decoder_v2 as BZ  # noqa: E402
import cp_codebook_decoder as CPCB  # noqa: E402
import train_eval_bzopt as TE  # noqa: E402

EXPECTED_PARAMS = {
    "C0_last": 10443,
    "C1_noprior": 10443,
    "C2_mean4": 10443,
    "C3_gate": 10793,
    "C4_last_center": 11093,
    "C5_gate_center": 11443,
    "S1_order4": 10313,
    "S2_order6": 10573,
    "S3_scale": 10508,
}


def np_ref_velocity_bank(P: np.ndarray, avail: np.ndarray, t_last: np.ndarray) -> np.ndarray:
    B, N, T, _ = P.shape
    out = np.zeros((B, N, 5, 2), dtype=np.float64)
    for b in range(B):
        for n in range(N):
            tl = int(t_last[b, n])
            idx = [t for t in range(max(0, tl - BZ.LS_WIN + 1), tl + 1) if avail[b, n, t]]
            n_av = len(idx)
            p_last = P[b, n, tl]
            for j, k in enumerate((1, 2, 4), start=1):
                k_eff = min(k, max(0, n_av - 1))
                if k_eff > 0:
                    out[b, n, j] = (p_last - P[b, n, tl - k_eff]) / float(k_eff)
            if n_av >= 2:
                tt = np.array(idx, dtype=np.float64)
                pp = P[b, n, idx].astype(np.float64)
                tb = tt.mean()
                pb = pp.mean(axis=0)
                den = ((tt - tb) ** 2).sum()
                if den > 1e-6:
                    out[b, n, 4] = ((tt - tb)[:, None] * (pp - pb)).sum(axis=0) / den
    return out


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    report: dict = {"device": dev, "checks": {}}

    # 1. MC-B: velocity_bank vs numpy reference
    rng = np.random.default_rng(123)
    P_np = rng.normal(size=(3, 5, 8, 2)).astype(np.float32)
    av_np = np.ones((3, 5, 8), dtype=bool)
    av_np[0, 0, :5] = False  # only 3 frames available
    av_np[0, 1, :7] = False  # only 1 frame available
    tl_np = np.full((3, 5), 7, dtype=np.int64)
    vb_th = BZ.velocity_bank(torch.tensor(P_np, device=dev), torch.tensor(av_np, device=dev), torch.tensor(tl_np, device=dev)).cpu().numpy()
    vb_ref = np_ref_velocity_bank(P_np, av_np, tl_np)
    vb_err = float(np.abs(vb_th - vb_ref).max())
    assert vb_err <= 1e-6, f"MC-B velocity_bank err={vb_err}"
    report["checks"]["MC_B_vbank_maxabs"] = vb_err

    # 2. MC-B: r=dmu=0 -> exact t * v_hat across all 9 arms
    E = torch.randn((2, 4, 64), device=dev)
    p_ref = torch.zeros((2, 4, 2), device=dev)
    R = torch.eye(2, device=dev).view(1, 1, 2, 2).expand(2, 4, 2, 2).contiguous()
    vb_t = torch.randn((2, 4, 5, 2), device=dev) * 0.3
    vb_t[..., 0, :] = 0.0
    max_cv_err = 0.0
    for arm, exp_p in EXPECTED_PARAMS.items():
        dec = BZ.make_decoder(arm).to(dev).eval()
        n_p = int(sum(p.numel() for p in dec.parameters()))
        assert n_p == exp_p, f"{arm}: {n_p} != {exp_p}"
        if arm == "S1_order4":
            assert tuple(dec.B.shape) == (12, 4)
        if arm == "S2_order6":
            assert tuple(dec.B.shape) == (12, 6)
        # MC-D init check
        if dec.cfg.prior == "gate":
            _, w = dec.v_hat(E, vb_t)
            w_last = float(w[..., 1].mean().item())
            assert abs(w_last - 0.649) <= 0.002, f"MC-D init w_last={w_last}"
            report["checks"][f"MC_D_init_{arm}"] = w_last
        # Zero free_head & center -> exact t * v_hat
        dec_z = BZ.make_decoder(arm).to(dev).eval()
        with torch.no_grad():
            dec_z.free_head.weight.zero_()
            dec_z.free_head.bias.zero_()
            _, _, Yl, ex = dec_z(E, (p_ref, R), vb_t)
            t_vec = torch.arange(1, 13, device=dev, dtype=torch.float32).view(1, 1, 1, 12, 1)
            Y_exp = t_vec * ex["v_hat_local"][:, :, None, None, :]
            err = float((Yl - Y_exp).abs().max().item())
            max_cv_err = max(max_cv_err, err)
            assert err <= 1e-5, f"MC-B exact CV fail on {arm}: {err}"
        # MC-E & MC-G
        with torch.no_grad():
            Yw_u, lg_u, _, ex = dec(E, (p_ref, R), vb_t)
            if dec.cfg.center_head:
                rm = float(ex["resid"].mean(dim=2).abs().max().item())
                assert rm <= 1e-5, f"MC-E fail on {arm}: {rm}"
            Yw_f, lg_f, _ = dec.folded()(E, (p_ref, R), vb_t)
            fe = float((Yw_u - Yw_f).abs().max().item())
            le = float((lg_u - lg_f).abs().max().item())
            assert fe <= 1e-4 and le <= 1e-5, f"MC-G fail on {arm}: {fe}, {le}"
            report["checks"][f"MC_G_{arm}_maxabs"] = fe
    report["checks"]["MC_B_exact_cv_maxabs"] = max_cv_err

    # 3. C0 == Phase 52 A1B weight isomorphism
    dec_c0 = BZ.make_decoder("C0_last").to(dev).eval()
    dec_a1b = CPCB.make_decoder("A1B_free_IB").to(dev).eval()
    with torch.no_grad():
        dec_c0.load_state_dict(dec_a1b.state_dict(), strict=True)
        y1, l1, _, _ = dec_c0(E, (p_ref, R), vb_t)
        y2, l2, _, _ = dec_a1b(E, (p_ref, R), vb_t[..., 1, :])
        iso_diff = float((y1 - y2).abs().max().item() + (l1 - l2).abs().max().item())
    assert iso_diff <= 1e-6, f"C0 vs A1B isomorphism diff={iso_diff}"
    report["checks"]["C0_vs_A1B_iso_diff"] = iso_diff

    # 4. Real ETH/UCY 1-epoch CUDA smoke test on 6 representative arms
    zpath = ROOT / "qoder_work" / "EXP_ENC_V21_ETHUCY_20261201" / "dataset" / "eth_ucy_raw_labels.zip"
    smoke = {}
    with tempfile.TemporaryDirectory(prefix="bzopt_smoke_") as tmp:
        data_dir = Path(tmp) / "raw_labels"
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(data_dir)
        for arm in ("C0_last", "C1_noprior", "C3_gate", "C5_gate_center", "S1_order4", "S3_scale"):
            res = TE.train_and_eval_bzopt(
                data_dir, Path(tmp) / arm, fold="eth", arm=arm, seed=42, epochs=1, batch_size=32, device=dev
            )
            bc = res["bz_checks"]
            assert bc["fold_equiv_maxabs"] <= 1e-4
            smoke[arm] = {
                "minFDE": round(res["test_summary"]["minFDE"], 4),
                "top1_over_cv": round(bc["top1_over_cv"], 4),
                "lat_u": round(bc["lat_unfolded_ms"], 3),
                "lat_f": round(bc["lat_folded_ms"], 3),
                "fold_equiv": bc["fold_equiv_maxabs"],
            }
            print(f"SMOKE_1EP_OK {arm:14s}: {smoke[arm]}")
    report["smoke_1ep_eth"] = smoke
    report["status"] = "ALL_PASS"

    out_p = ROOT / "qoder_work" / "EXP_BZOPT_20261209" / "outputs" / "PREFLIGHT.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("ALL_BZOPT_PREFLIGHT_PASS", out_p)


if __name__ == "__main__":
    main()

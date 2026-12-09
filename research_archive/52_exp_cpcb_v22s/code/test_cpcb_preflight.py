"""Local preflight & CUDA end-to-end smoke test for EXP-CPCB (all 11 arms, MC1-MC9)."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

if sys.platform == "win32":
    _lib_bin = Path(sys.executable).parent / "Library" / "bin"
    if _lib_bin.is_dir():
        os.add_dll_directory(str(_lib_bin))
        os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")

ROOT = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parent
CODE48 = ROOT / "github_exports" / "kinematic-traj-forecasting_20261115" / "research_archive" / "48_demo_fair_v22s" / "code"
DATA = ROOT / "qoder_work" / "EXP_ENC_V21_ETHUCY_20261201" / "dataset" / "raw_labels"
sys.path.insert(0, str(CODE48))
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import cp_codebook_decoder as CPCB  # noqa: E402
import cpcb_checks as CHK  # noqa: E402
import train_eval_cpcb as TE  # noqa: E402

EXPECTED_DEC_PARAMS = {
    "A0_R_ART": 11353,
    "A1_free": 10443,
    "A1B_free_IB": 10443,
    "A2_full": 13257,
    "A2S_shared_cb": 13057,
    "A3_sigma_global": 13129,
    "A4_no_pmean": 12607,
    "A5_sigma_iso": 13192,
    "A6_direct": 17247,
    "A7_no_cal": 13257,
    "A9_sigma_off": 13127,
}


def test_cv_exact_reproduction() -> None:
    for output in ("bezier", "direct"):
        cfg = CPCB.CPCBConfig(output=output)
        bases = CPCB.build_bases(cfg)
        v = torch.tensor([0.37, -0.21], dtype=torch.float32)
        P = bases["coef"][:, None] * v[None, :]
        Y = bases["B"] @ P
        V = bases["Dv"] @ P
        t_idx = torch.arange(1, cfg.pred_len + 1, dtype=torch.float32)
        Y_true = t_idx[:, None] * v[None, :]
        V_true = v[None, :].expand(cfg.pred_len, 2)
        pos_err = float((Y - Y_true).abs().max().item())
        vel_err = float((V - V_true).abs().max().item())
        assert pos_err < 1e-5 and vel_err < 1e-5, f"CV error too large ({output}): pos={pos_err}, vel={vel_err}"
        print(f"CV_EXACT_PASS ({output}): pos_err={pos_err:.2e}, vel_err={vel_err:.2e}")


def test_all_11_arms_cuda_fwd_bwd() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B, N, T_obs, T_pred = 2, 4, 8, 12
    past = torch.randn((B, N, T_obs, 2), device=dev)
    fut = torch.randn((B, N, T_pred, 2), device=dev)
    avail = torch.ones((B, N, T_obs), dtype=torch.bool, device=dev)
    agent = torch.ones((B, N), dtype=torch.bool, device=dev)
    tmask = torch.ones((B, N), dtype=torch.bool, device=dev)

    for arm, exp_p in EXPECTED_DEC_PARAMS.items():
        model, spec = TE.build_cpcb_model_and_spec(arm, device=dev, seed=42)
        dec_p = int(sum(p.numel() for p in model.decoder.parameters()))
        assert dec_p == exp_p, f"{arm} dec_params={dec_p} != expected {exp_p}"
        if isinstance(model, TE.TrajectoryCPCBModel):
            mc1 = CHK.mc_codebook(model.decoder)
            if "cb_max_abs_mean" in mc1:
                assert mc1["cb_max_abs_mean"] < 1e-5, f"{arm} MC1 mean fail: {mc1}"
            if "cb_end_rms_max_dev" in mc1:
                assert mc1["cb_end_rms_max_dev"] < 1e-4, f"{arm} MC1 rms fail: {mc1}"
        Yw, lg, aux = model(past, avail, agent, p_cur=0.9, target_mask=tmask)
        assert torch.isfinite(Yw).all() and torch.isfinite(lg).all(), f"{arm} non-finite forward"
        loss, _ = TE.decoder_v2b_loss(model, Yw, lg, aux, fut, tmask, agent)
        if isinstance(model, TE.TrajectoryCPCBModel):
            l_ib, _ = CPCB.ib_losses(model.decoder, aux["dec_extra"], aux, fut, tmask, **CPCB.ARMS[arm].get("ib", {}))
            loss = loss + l_ib
        assert torch.isfinite(loss), f"{arm} non-finite loss"
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"{arm} non-finite grad in {name}"
        print(f"ARM_CUDA_OK {arm:16s} dec_params={dec_p:5d} loss={float(loss.detach()):.4f}")


def test_real_eth_1epoch_smoke() -> None:
    import zipfile
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    zpath = ROOT / "qoder_work" / "EXP_ENC_V21_ETHUCY_20261201" / "dataset" / "eth_ucy_raw_labels.zip"
    assert zpath.is_file(), f"Missing {zpath}"
    with tempfile.TemporaryDirectory(prefix="cpcb_smoke_") as tmp:
        data_dir = Path(tmp) / "raw_labels"
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(data_dir)
        for arm in ("A0_R_ART", "A1B_free_IB", "A2_full", "A4_no_pmean", "A6_direct", "A9_sigma_off"):
            res = TE.train_and_eval_cpcb(
                data_dir, Path(tmp) / arm, fold="eth", arm=arm, seed=42, epochs=1, batch_size=32, device=dev
            )
            mc = res["mc_checks"]
            if "mc4_abs_diff_pp" in mc:
                assert mc["mc4_abs_diff_pp"] < 0.1, f"{arm} MC4 fail: {mc}"
            if "cb_max_abs_mean" in mc:
                assert mc["cb_max_abs_mean"] < 1e-5, f"{arm} MC1 mean fail: {mc}"
            if "cb_end_rms_max_dev" in mc:
                assert mc["cb_end_rms_max_dev"] < 1e-4, f"{arm} MC1 rms fail: {mc}"
            print(
                f"SMOKE_1EP_OK {arm:14s} minFDE={res['test_summary']['minFDE']:.4f} "
                f"lat={res['decoder_latency_ms_b16_n8']:.3f}ms mc9={bool(res['mc9_grad_norms'])} "
                f"mc4_diff={mc.get('mc4_abs_diff_pp', -1):.4f}pp"
            )


if __name__ == "__main__":
    test_cv_exact_reproduction()
    test_all_11_arms_cuda_fwd_bwd()
    test_real_eth_1epoch_smoke()
    print("ALL_CPCB_PREFLIGHT_PASS")

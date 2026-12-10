"""Local CUDA preflight for EXP-BZ-SEL (Phase 55).

Verifies:
  1. MC-V4:
     - v4 default (C3phi, C1_inc) == v3 exact (0.0)
     - velocity_bank_fast == V2.velocity_bank (<= 1e-6)
     - rel_second_diff == rehearse_lib.a2_rel numpy ref (<= 1e-6)
     - kin_features(phi5) == V2.gate_features (0.0)
     - folded equiv on C3phi6 and C3phi6_inc (<= 1e-5 m)
     - ARTWithPrior (last / phi6) with zeroed ART output == t * v_hat exact (0.0)
     - phi6 gate: 35 params, init w_last == 0.649 +- 0.001, raises ValueError when kin_extra is None
  2. MC-N / route_noise unit-level:
     - path="prior" keeps past_enc hash == past_aug, modifies ~50% of past_prior scenes
  3. All 15 arms CUDA fwd/bwd finite + param counts
  4. 1-epoch real eth CUDA smoke test on 7 representative arms:
     (A0, A0_last, A0_phi6_N2, C3phi6_N2, C3phi6_N2p, C3phi6_inc_N2, C1_inc, C1_init2)
     verifying:
     - MC-E: clean eval_first10_sha256 AND noisy 1cm/2cm first10_sha256 identical across all arms
     - MC-N: C3phi6_N2p enc_is_clean_all == True
     - MC-I: C1_init2 / C1_inc init_out_rms within +-25%
     - fold_equiv_maxabs <= 1e-4, lat_folded_fastvb_ms populated

Writes outputs/PREFLIGHT.json.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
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
DEMO_FAIR_CODE = ROOT / "github_exports" / "kinematic-traj-forecasting_20261115" / "research_archive" / "48_demo_fair_v22s" / "code"
DATA_ZIP = ROOT / "qoder_work" / "EXP_ENC_V21_ETHUCY_20261201" / "dataset" / "eth_ucy_raw_labels.zip"
OUT_JSON = SRC.parent / "outputs" / "PREFLIGHT.json"

for p in (str(SRC), str(DEMO_FAIR_CODE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from art_decoder import ARTNonARDecoder  # noqa: E402
import bezier_decoder_v2 as V2  # noqa: E402
import bezier_decoder_v3 as V3  # noqa: E402
import bezier_decoder_v4 as V4  # noqa: E402
import bzsel_train_utils as S  # noqa: E402
import cp_codebook_decoder as CPCB  # noqa: E402
from losses_v2b import decoder_v2b_loss  # noqa: E402
import rehearse_lib as RL  # noqa: E402
import train_eval_bzsel as TE  # noqa: E402


def check_mc_v4(device: str) -> dict:
    torch.manual_seed(0)
    B, N, D = 4, 6, 64
    E = torch.randn(B, N, D, device=device)
    p_ref = torch.randn(B, N, 2, device=device)
    th = torch.rand(B, N, device=device) * (2.0 * math.pi)
    R = torch.stack(
        (torch.stack((torch.cos(th), -torch.sin(th)), -1),
         torch.stack((torch.sin(th), torch.cos(th)), -1)),
        -2,
    )
    P = torch.randn(B, N, 8, 2, device=device)
    av = torch.ones(B, N, 8, dtype=torch.bool, device=device)
    t_last = torch.full((B, N), 7, dtype=torch.long, device=device)

    # 1) velocity_bank_fast vs V2.velocity_bank
    vb2 = V2.velocity_bank(P, av, t_last)
    vbf = V4.velocity_bank_fast(P)
    vb_diff = float((vb2 - vbf).abs().max().item())
    assert vb_diff <= 1e-6, f"vb_fast mismatch: {vb_diff}"

    # 2) rel_second_diff vs rehearse_lib.a2_rel
    kx = V4.rel_second_diff(P, av)
    W_np = np.concatenate([P.cpu().numpy().reshape(-1, 8, 2), np.zeros((B * N, 12, 2), dtype=np.float32)], axis=1)
    kx_ref = RL.a2_rel(W_np).reshape(B, N, 1)
    kx_diff = float(np.abs(kx.cpu().numpy() - kx_ref).max())
    assert kx_diff <= 1e-6, f"rel_second_diff mismatch: {kx_diff}"

    # 3) v4 default == v3 exact (C3phi & C1_inc)
    v4_vs_v3 = {}
    for name, ov in (("C3phi", dict(prior="gate", gate_input="phi")), ("C1_inc", dict(prior="none", cp_param="inc"))):
        torch.manual_seed(17)
        d3 = V3.make_decoder(ov).to(device).eval()
        torch.manual_seed(17)
        d4 = V4.make_decoder(ov).to(device).eval()
        with torch.no_grad():
            y3, l3, _, _ = d3(E, (p_ref, R), vb2)
            y4, l4, _, _ = d4(E, (p_ref, R), vb2)
        diff = float(max((y3 - y4).abs().max().item(), (l3 - l4).abs().max().item()))
        assert diff == 0.0, f"v4!=v3 on {name}: {diff}"
        v4_vs_v3[name] = diff

    # 4) phi5 features == V2.gate_features
    d2_tmp = V2.BezierFreeDecoderV2(V2.BZConfig(prior="gate")).to(device).eval()
    vb_loc = torch.einsum("bnji,bnvj->bnvi", R, vb2)
    f2 = d2_tmp.gate_features(vb_loc)
    f4 = V4.kin_features(vb_loc, None)
    phi5_diff = float((f2 - f4).abs().max().item())
    assert phi5_diff == 0.0, f"phi5 diff: {phi5_diff}"

    # 5) phi6 gate: 35 params, init w_last == 0.649 +- 0.001, error when kin_extra is None
    d_p6 = V4.make_decoder(S.arm_spec("C3phi6")["cfg"]).to(device).eval()
    p6_params = int(sum(p.numel() for p in d_p6.gate_head.parameters()))
    assert p6_params == 35, f"Expected 35 phi6 gate params, got {p6_params}"
    with torch.no_grad():
        _, _, _, ex6 = d_p6(E, (p_ref, R), vb2, kx)
    w_last_init = float(ex6["gate_w"][..., V2.VEL_NAMES.index("last")].mean().item())
    assert abs(w_last_init - 0.649) <= 0.001, f"phi6 w_last_init={w_last_init}"
    raised_none = False
    try:
        with torch.no_grad():
            d_p6(E, (p_ref, R), vb2, None)
    except ValueError:
        raised_none = True
    assert raised_none, "phi6 did not raise ValueError when kin_extra is None!"

    # 6) Folded equiv on C3phi6 and C3phi6_inc
    fold_errs = {}
    for arm in ("C3phi6", "C3phi6_inc_N2"):
        dec = V4.make_decoder(S.arm_spec(arm)["cfg"]).to(device).eval()
        fdec = dec.folded().to(device).eval()
        with torch.no_grad():
            yu, lu, _, _ = dec(E, (p_ref, R), vb2, kx)
            yf, lf, _ = fdec(E, (p_ref, R), vb2, kx)
        err = float(max((yu - yf).abs().max().item(), (lu - lf).abs().max().item()))
        assert err <= 1e-5, f"{arm} fold equiv={err}"
        fold_errs[arm] = err

    # 7) ARTWithPrior zeroed ART == t * v_hat exact
    ap_errs = {}
    for prior in ("last", "phi6"):
        art = ARTNonARDecoder().to(device).eval()
        with torch.no_grad():
            art.disp_head.weight.zero_()
            art.disp_head.bias.zero_()
        ap = V4.ARTWithPrior(art, prior=prior).to(device).eval()
        with torch.no_grad():
            _, _, yloc, ex = ap(E, (p_ref, R), vb2, kx if prior == "phi6" else None)
            expected = ap.tvec * ex["v_hat_local"][:, :, None, None, :]
        err = float((yloc - expected).abs().max().item())
        assert err == 0.0, f"ARTWithPrior({prior}) zero-ART mismatch: {err}"
        ap_errs[prior] = err

    return {
        "pass": True,
        "vb_fast_maxabs": vb_diff,
        "rel_second_diff_maxabs": kx_diff,
        "v4_vs_v3": v4_vs_v3,
        "phi5_maxabs": phi5_diff,
        "phi6_gate_params": p6_params,
        "phi6_w_last_init": w_last_init,
        "phi6_raises_on_none": raised_none,
        "fold_equiv_maxabs": fold_errs,
        "art_with_prior_zero_maxabs": ap_errs,
    }


def check_route_noise_unit(device: str) -> dict:
    B, N, T = 256, 8, 8
    gen = torch.Generator(device=device).manual_seed(42)
    past = torch.randn((B, N, T, 2), generator=gen, device=device)
    av = torch.ones((B, N, T), dtype=torch.bool, device=device)
    am = torch.ones((B, N), dtype=torch.bool, device=device)

    spec_p = S.arm_spec("C3phi6_N2p")
    ngen = torch.Generator(device=device).manual_seed(123)
    p_enc, p_pr, sel = S.route_noise(past, av, am, spec_p, ngen)
    enc_same = S.tensor_hash(p_enc) == S.tensor_hash(past)
    frac = float(sel.float().mean().item())
    pr_unsel = float((p_pr[~sel] - past[~sel]).abs().max().item())
    pr_sel_rms = float((p_pr[sel] - past[sel]).pow(2).mean().sqrt().item())
    assert enc_same, "path='prior' modified encoder input!"
    assert 0.40 <= frac <= 0.60, f"frac={frac}"
    assert pr_unsel == 0.0 and abs(pr_sel_rms - spec_p["sigma"]) / spec_p["sigma"] <= 0.05
    return {"pass": True, "enc_is_clean": enc_same, "frac": frac, "prior_sel_rms": pr_sel_rms}


def check_all_15_arms_cuda(device: str) -> dict:
    B, N = 4, 6
    torch.manual_seed(7)
    past = torch.randn((B, N, 8, 2), device=device)
    future = torch.randn((B, N, 12, 2), device=device)
    avail_mask = torch.ones((B, N, 8), dtype=torch.bool, device=device)
    agent_mask = torch.ones((B, N), dtype=torch.bool, device=device)
    target_mask = torch.ones((B, N), dtype=torch.bool, device=device)

    arms_info = {}
    for arm in S.ARMS:
        model, base_spec, spec = TE.build_bzsel_model(arm, device=device, seed=42)
        model.train()
        if isinstance(model, S.TrajectoryKinModel):
            Y_world, logits, aux = model(past, avail_mask, agent_mask, past_prior=past, p_cur=0.9, target_mask=target_mask)
        else:
            Y_world, logits, aux = model(past, avail_mask, agent_mask, p_cur=0.9, target_mask=target_mask)
        loss, _ = decoder_v2b_loss(
            model, Y_world, logits, aux, future, target_mask, agent_mask,
            lam_anc=float(base_spec["lam_anc"]), w_cls=float(base_spec["w_cls"]),
            w_ts=float(base_spec["w_ts"]), w_m=float(base_spec["w_m"]), soft_weight=0.15,
        )
        if spec["ib_kw"] is not None:
            loss_ib, _ = CPCB.ib_losses(model.decoder, aux["dec_extra"], aux, future, target_mask, **spec["ib_kw"])
            loss = loss + loss_ib
        assert torch.isfinite(loss), f"Non-finite loss for {arm}"
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad {arm}.{name}"
        arms_info[arm] = {
            "dec": spec["dec"],
            "enc_params": int(sum(p.numel() for p in model.encoder.parameters())),
            "dec_params": int(sum(p.numel() for p in model.decoder.parameters())),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "sigma": spec["sigma"],
            "path": spec["path"],
        }
    return {"pass": True, "n_arms": len(arms_info), "arms": arms_info}


def check_1epoch_smoke(device: str, data_root: Path) -> dict:
    smoke_arms = ["A0", "A0_last", "A0_phi6_N2", "C3phi6_N2", "C3phi6_N2p", "C3phi6_inc_N2", "C1_inc", "C1_init2"]
    tmp = Path(tempfile.mkdtemp(prefix="bzsel_smoke_"))
    results = {}
    try:
        for arm in smoke_arms:
            out_dir = tmp / arm
            res = TE.train_and_eval_bzsel(
                data_root, out_dir, fold="eth", arm=arm, seed=42, epochs=1, batch_size=32, device=device
            )
            chk = res["bz_checks"]
            if "fold_equiv_maxabs" in chk:
                assert chk["fold_equiv_maxabs"] <= 1e-4, f"{arm} fold_equiv={chk['fold_equiv_maxabs']}"
            if arm == "C3phi6_N2p":
                assert chk["mc_n"]["enc_is_clean_all"] is True, "C3phi6_N2p enc_is_clean_all != True"
            results[arm] = {
                "minFDE": res["test_summary"]["minFDE"],
                "rob_1cm": res["robust_eval"]["0.010"]["minFDE"],
                "rob_2cm": res["robust_eval"]["0.020"]["minFDE"],
                "eval_sha": chk["eval_first10_sha256"],
                "rob_1cm_sha": res["robust_eval"]["0.010"]["first10_sha256"],
                "rob_2cm_sha": res["robust_eval"]["0.020"]["first10_sha256"],
                "init_out_rms": chk.get("init_out_rms"),
                "fold_equiv_maxabs": chk.get("fold_equiv_maxabs"),
                "lat_unfolded_ms": chk.get("lat_unfolded_ms"),
                "lat_folded_ms": chk.get("lat_folded_ms"),
                "lat_folded_fastvb_ms": chk.get("lat_folded_fastvb_ms"),
                "mc_n": chk.get("mc_n"),
                "elapsed_sec": res["elapsed_sec"],
            }
        # MC-E: clean and noisy 1cm/2cm input SHA-256 must be unique across all arms
        clean_shas = {v["eval_sha"] for v in results.values()}
        r1_shas = {v["rob_1cm_sha"] for v in results.values()}
        r2_shas = {v["rob_2cm_sha"] for v in results.values()}
        assert len(clean_shas) == 1 and len(r1_shas) == 1 and len(r2_shas) == 1, "MC-E SHA mismatch!"
        # MC-I: 5-seed median init_out_rms of C1_init2 vs C1_inc (protocol §6: +-20% on batch median)
        rng_mci = torch.Generator(device=device).manual_seed(0)
        p_mci = torch.randn((32, 6, 8, 2), generator=rng_mci, device=device)
        av_mci = torch.ones((32, 6, 8), dtype=torch.bool, device=device)
        am_mci = torch.ones((32, 6), dtype=torch.bool, device=device)
        r_inc_5, r_i2_5 = [], []
        for s_mci in S.SEEDS:
            m1, _, _ = TE.build_bzsel_model("C1_inc", device, s_mci)
            m2, _, _ = TE.build_bzsel_model("C1_init2", device, s_mci)
            with torch.no_grad():
                r_inc_5.append(float(m1(p_mci, av_mci, am_mci, past_prior=p_mci)[2]["Y_local"].pow(2).mean().sqrt().item()))
                r_i2_5.append(float(m2(p_mci, av_mci, am_mci, past_prior=p_mci)[2]["Y_local"].pow(2).mean().sqrt().item()))
        rms_ratio = float(np.median(r_i2_5) / np.median(r_inc_5))
        assert 0.80 <= rms_ratio <= 1.20, f"MC-I 5-seed median init_out_rms ratio out of range: {rms_ratio}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {
        "pass": True,
        "clean_sha_unique": len(clean_shas),
        "rob_1cm_sha_unique": len(r1_shas),
        "rob_2cm_sha_unique": len(r2_shas),
        "c1_init2_over_inc_rms_ratio": rms_ratio,
        "arms": results,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for preflight!"
    device = "cuda"
    print(f"Running EXP-BZ-SEL preflight on {torch.cuda.get_device_name(0)}...", flush=True)
    with tempfile.TemporaryDirectory(prefix="bzsel_data_") as dtmp:
        data_root = Path(dtmp)
        with zipfile.ZipFile(DATA_ZIP) as zf:
            zf.extractall(data_root)
        report = {
            "device": torch.cuda.get_device_name(0),
            "mc_v4": check_mc_v4(device),
            "route_noise_unit": check_route_noise_unit(device),
            "all_15_arms": check_all_15_arms_cuda(device),
            "smoke_1ep_eth": check_1epoch_smoke(device, data_root),
        }
    report["all_pass"] = all(report[k]["pass"] for k in ("mc_v4", "route_noise_unit", "all_15_arms", "smoke_1ep_eth"))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"PREFLIGHT PASS! Saved {OUT_JSON}", flush=True)
    print(f"  MC-V4: vb_fast={report['mc_v4']['vb_fast_maxabs']:.2e}, kx={report['mc_v4']['rel_second_diff_maxabs']:.2e}, phi6_params={report['mc_v4']['phi6_gate_params']}, w_last={report['mc_v4']['phi6_w_last_init']:.4f}")
    print(f"  15 arms CUDA fwd/bwd PASS; 8-arm 1ep eth smoke PASS (MC-E unique=1/1/1, C1_init2/C1_inc RMS={report['smoke_1ep_eth']['c1_init2_over_inc_rms_ratio']:.3f})")


if __name__ == "__main__":
    main()

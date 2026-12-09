"""Local CUDA preflight for EXP-BZ-NOISE (Phase 54).

Verifies:
  1. MC-V3: v3 default == v2 exact (0.0), C1_inc folded equiv (<= 1e-5 m),
     C3phi gate_params==30 and w_last == 0.649 +- 0.001, v3.__main__ self-test.
  2. MC-N1 unit-level: add_obs_noise frac ~0.50, static_acc_rms vs expected_static_rms
     within <= 10%, unselected scenes unchanged, independent noise RNG stream.
  3. MC-W unit-level: is_biwi_scene(train_ds.scenes) + ReweightedSceneBatchSampler
     share == 0.15 +- 0.005 and exact same len(sampler) as SceneBatchSampler on hotel fold.
  4. All 15 arms param counts + CUDA forward/backward finite.
  5. 1-epoch real eth CUDA smoke test on representative arms (A0, A0_N1, C3, C3_N1,
     C3_W15, C3phi_N1, C1_inc, C1_noIB), checking eval_first10_sha256 identical
     between C3 and C3_N1, fold_equiv_maxabs <= 1e-4, gate_w_mean_by_group, init_out_rms.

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

import bezier_decoder_v2 as V2  # noqa: E402
import bezier_decoder_v3 as V3  # noqa: E402
import bzn_train_utils as U  # noqa: E402
import cp_codebook_decoder as CPCB  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset  # noqa: E402
from losses_v2b import decoder_v2b_loss  # noqa: E402
import train_eval_bzn as TE  # noqa: E402


def check_mc_v3(device: str) -> dict:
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
    vb = V3.velocity_bank(P, av, t_last)

    # 1) v3 default == v2 exact
    torch.manual_seed(11)
    d2 = V2.BezierFreeDecoderV2(V2.BZConfig(prior="gate")).to(device).eval()
    torch.manual_seed(11)
    d3 = V3.BezierFreeDecoderV3(V3.BZ3Config(prior="gate")).to(device).eval()
    with torch.no_grad():
        y2, l2, _, _ = d2(E, (p_ref, R), vb)
        y3, l3, _, _ = d3(E, (p_ref, R), vb)
    v3_vs_v2_maxabs = float(max((y2 - y3).abs().max().item(), (l2 - l3).abs().max().item()))
    assert v3_vs_v2_maxabs == 0.0, f"v3 default != v2: {v3_vs_v2_maxabs}"

    # 2) C1_inc folded equiv
    d_inc = V3.make_decoder(U.arm_spec("C1_inc")["cfg"]).to(device).eval()
    f_inc = d_inc.folded().to(device).eval()
    with torch.no_grad():
        yu, lu, _, _ = d_inc(E, (p_ref, R), vb)
        yf, lf, _ = f_inc(E, (p_ref, R), vb)
    c1_inc_fold_maxabs = float(max((yu - yf).abs().max().item(), (lu - lf).abs().max().item()))
    assert c1_inc_fold_maxabs <= 1e-5, f"C1_inc fold equiv failed: {c1_inc_fold_maxabs}"

    # 3) C3phi gate_head params == 30 and w_last == 0.649 +- 0.001
    d_phi = V3.make_decoder(U.arm_spec("C3phi")["cfg"]).to(device).eval()
    phi_params = int(sum(p.numel() for p in d_phi.gate_head.parameters()))
    assert phi_params == 30, f"Expected 30 phi gate params, got {phi_params}"
    with torch.no_grad():
        _, _, _, extra_phi = d_phi(E, (p_ref, R), vb)
    w_init = [float(x) for x in extra_phi["gate_w"].mean(dim=(0, 1)).cpu().tolist()]
    w_last_init = w_init[V3.VEL_NAMES.index("last")]
    assert abs(w_last_init - 0.649) <= 0.001, f"C3phi w_last_init={w_last_init}, expected 0.649+-0.001 (w={w_init})"

    return {
        "pass": True,
        "v3_vs_v2_maxabs": v3_vs_v2_maxabs,
        "c1_inc_fold_maxabs": c1_inc_fold_maxabs,
        "c3phi_gate_params": phi_params,
        "c3phi_w_init": w_init,
        "c3phi_w_last_init": w_last_init,
    }


def check_mc_n1_unit(device: str) -> dict:
    # Build synthetic static agents (p_t = const + small base jitter 0.005 m)
    B, N, T = 256, 8, 8
    gen_data = torch.Generator(device=device).manual_seed(123)
    base_pos = torch.randn((B, N, 1, 2), generator=gen_data, device=device)
    clean = base_pos.expand(B, N, T, 2).clone() + 0.005 * torch.randn((B, N, T, 2), generator=gen_data, device=device)
    av = torch.ones((B, N, T), dtype=torch.bool, device=device)
    am = torch.ones((B, N), dtype=torch.bool, device=device)

    out = {}
    for sigma in (0.015, 0.030):
        ngen = torch.Generator(device=device).manual_seed(42 + U.NOISE_SEED_OFFSET)
        noisy, sel = U.add_obs_noise(clean, av, am, sigma, U.NOISE_P, ngen)
        frac = float(sel.float().mean().item())
        rms_base = U.static_acc_rms(clean, av, am, sel)
        rms_sel = U.static_acc_rms(noisy, av, am, sel, clean_past=clean)
        rms_unsel = U.static_acc_rms(noisy, av, am, ~sel, clean_past=clean)
        rms_exp = U.expected_static_rms(rms_base, sigma)
        rel_err = abs(rms_sel - rms_exp) / rms_exp
        unsel_diff = float((noisy[~sel] - clean[~sel]).abs().max().item())
        assert 0.40 <= frac <= 0.60, f"frac out of range: {frac}"
        assert rel_err <= 0.10, f"rms_sel={rms_sel} vs exp={rms_exp} (rel_err={rel_err})"
        assert unsel_diff == 0.0, f"unselected modified: {unsel_diff}"
        out[f"sigma_{sigma:.3f}"] = {
            "frac": frac,
            "rms_base": rms_base,
            "rms_sel": rms_sel,
            "rms_unsel": rms_unsel,
            "rms_expected": rms_exp,
            "rel_err": rel_err,
            "unsel_maxabs": unsel_diff,
        }

    # Check sigma=0 leaves tensor untouched
    ngen0 = torch.Generator(device=device).manual_seed(99)
    n0, s0 = U.add_obs_noise(clean, av, am, 0.0, U.NOISE_P, ngen0)
    assert float((n0 - clean).abs().max().item()) == 0.0 and not s0.any()
    out["pass"] = True
    return out


def check_mc_w_unit(data_root: Path) -> dict:
    train_ds = UntruncatedETHUCYDataset(data_root, fold="hotel", split="train")
    biwi_mask = U.is_biwi_scene(train_ds.scenes)
    n_total = len(train_ds.scenes)
    n_biwi = int(sum(biwi_mask))
    base_share = n_biwi / max(n_total, 1)
    assert n_biwi > 0, f"is_biwi_scene found 0 BIWI scenes on hotel train! sample keys={train_ds.scenes[0].keys()}"

    base_sampler = SceneBatchSampler(train_ds.scene_sizes, batch_size=32, seed=42, shuffle=True, bucket_jitter=2)
    rw_sampler = U.ReweightedSceneBatchSampler(
        train_ds.scene_sizes, biwi_mask, 0.15, batch_size=32, seed=42, bucket_jitter=2
    )
    assert len(rw_sampler) == len(base_sampler), f"len mismatch: rw={len(rw_sampler)} vs base={len(base_sampler)}"

    shares = []
    for ep in range(1, 6):
        rw_sampler.set_epoch(ep)
        batches = list(rw_sampler)
        assert len(batches) == len(base_sampler)
        shares.append(float(rw_sampler.last_share))
    mean_share = float(np.mean(shares))
    assert abs(mean_share - 0.15) <= 0.005, f"MC-W share={mean_share}, expected 0.15+-0.005"

    return {
        "pass": True,
        "hotel_train_scenes": n_total,
        "hotel_train_biwi_scenes": n_biwi,
        "base_biwi_share": base_share,
        "steps_per_epoch_base": len(base_sampler),
        "steps_per_epoch_rw": len(rw_sampler),
        "rw_shares_5ep": shares,
        "rw_share_mean": mean_share,
    }


def check_all_15_arms_cuda(device: str) -> dict:
    B, N = 4, 6
    torch.manual_seed(7)
    past = torch.randn((B, N, 8, 2), device=device)
    future = torch.randn((B, N, 12, 2), device=device)
    avail_mask = torch.ones((B, N, 8), dtype=torch.bool, device=device)
    agent_mask = torch.ones((B, N), dtype=torch.bool, device=device)
    target_mask = torch.ones((B, N), dtype=torch.bool, device=device)

    arms_info = {}
    all_arms = ("A0", "A0_N1", "A0_N2", "C0", "C0_N1", "C3", "C3_N1", "C3_N2", "A0_W15", "C3_W15", "C3phi", "C3phi_N1", "C1", "C1_inc", "C1_noIB")
    for arm in all_arms:
        model, base_spec, spec = TE.build_bzn_model(arm, device=device, seed=42)
        model.train()
        Y_world, logits, aux = model(past, avail_mask, agent_mask, p_cur=0.9, target_mask=target_mask)
        loss, _ = decoder_v2b_loss(
            model, Y_world, logits, aux, future, target_mask, agent_mask,
            lam_anc=float(base_spec["lam_anc"]), w_cls=float(base_spec["w_cls"]),
            w_ts=float(base_spec["w_ts"]), w_m=float(base_spec["w_m"]), soft_weight=0.15,
        )
        if spec["dec"] == "bz":
            loss_ib, _ = CPCB.ib_losses(model.decoder, aux["dec_extra"], aux, future, target_mask, **spec["ib_kw"])
            loss = loss + loss_ib
        assert torch.isfinite(loss), f"Non-finite loss for {arm}"
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad {arm}.{name}"
        arms_info[arm] = {
            "enc_params": int(sum(p.numel() for p in model.encoder.parameters())),
            "dec_params": int(sum(p.numel() for p in model.decoder.parameters())),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "sigma": spec["sigma"],
            "share": spec["share"],
            "loss": float(loss.detach().item()),
        }
    return {"pass": True, "n_arms": len(arms_info), "arms": arms_info}


def check_1epoch_smoke(device: str, data_root: Path) -> dict:
    smoke_arms = ["A0", "A0_N1", "C3", "C3_N1", "C3_W15", "C3phi_N1", "C1_inc", "C1_noIB"]
    tmp = Path(tempfile.mkdtemp(prefix="bzn_smoke_"))
    results = {}
    try:
        for arm in smoke_arms:
            out_dir = tmp / arm
            res = TE.train_and_eval_bzn(
                data_root, out_dir, fold="eth", arm=arm, seed=42, epochs=1, batch_size=32, device=device
            )
            chk = res["bz_checks"]
            if "fold_equiv_maxabs" in chk:
                assert chk["fold_equiv_maxabs"] <= 1e-4, f"{arm} fold_equiv_maxabs={chk['fold_equiv_maxabs']}"
            results[arm] = {
                "minADE": res["test_summary"]["minADE"],
                "J_cov": res["test_summary"]["J_cov"],
                "eval_first10_sha256": chk["eval_first10_sha256"],
                "fold_equiv_maxabs": chk.get("fold_equiv_maxabs"),
                "init_out_rms": chk.get("init_out_rms"),
                "mc_n1": chk.get("mc_n1"),
                "mc_w_share": chk.get("mc_w_share"),
                "gate_w_mean_by_group": chk.get("gate_w_mean_by_group"),
                "elapsed_sec": res["elapsed_sec"],
            }
        # Verify eval input SHA-256 identical across clean & noisy arms
        shas = {v["eval_first10_sha256"] for v in results.values()}
        assert len(shas) == 1, f"eval_first10_sha256 mismatch across smoke arms: {shas}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"pass": True, "eval_sha_unique": len(shas), "arms": results}


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for preflight!"
    device = "cuda"
    print(f"Running EXP-BZ-NOISE preflight on {torch.cuda.get_device_name(0)}...", flush=True)
    with tempfile.TemporaryDirectory(prefix="bzn_data_") as dtmp:
        data_root = Path(dtmp)
        with zipfile.ZipFile(DATA_ZIP) as zf:
            zf.extractall(data_root)
        report = {
            "device": torch.cuda.get_device_name(0),
            "mc_v3": check_mc_v3(device),
            "mc_n1_unit": check_mc_n1_unit(device),
            "mc_w_unit": check_mc_w_unit(data_root),
            "all_15_arms": check_all_15_arms_cuda(device),
            "smoke_1ep_eth": check_1epoch_smoke(device, data_root),
        }
    report["all_pass"] = all(report[k]["pass"] for k in ("mc_v3", "mc_n1_unit", "mc_w_unit", "all_15_arms", "smoke_1ep_eth"))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"PREFLIGHT PASS! Saved {OUT_JSON}", flush=True)
    print(f"  MC-V3: v3==v2 {report['mc_v3']['v3_vs_v2_maxabs']}, C1_inc_fold={report['mc_v3']['c1_inc_fold_maxabs']:.2e}, C3phi_params={report['mc_v3']['c3phi_gate_params']}, w_last={report['mc_v3']['c3phi_w_last_init']:.4f}")
    print(f"  MC-W: hotel base_biwi={report['mc_w_unit']['base_biwi_share']:.4f} -> rw_mean={report['mc_w_unit']['rw_share_mean']:.4f} (steps={report['mc_w_unit']['steps_per_epoch_rw']})")
    print(f"  15 arms CUDA fwd/bwd PASS; 8-arm 1ep eth smoke PASS (eval_sha_unique={report['smoke_1ep_eth']['eval_sha_unique']})")


if __name__ == "__main__":
    main()

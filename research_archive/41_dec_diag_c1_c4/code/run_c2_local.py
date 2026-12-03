"""Local zero-training C2 audit on all 45 Phase 40 D1/D2/D3 checkpoints (residual magnitude & zero-res ablation)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
V2B_OUT = Path("phase40_outputs")
CKPT_DIR = ROOT / "phase40_assets" / "ckpts"
DATA_ROOT = Path("datasets/eth_ucy/labels")
SRC = ROOT / "source"
sys.path.insert(0, str(SRC))

from encoder_v22s import EncoderV22Spec, EncoderV22SpecConfig  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402
from metrics_v21 import compute_window_metrics, paired_gain_stats  # noqa: E402
from timeline_decoder_diag import TimelineDecoderDiagConfig, TrajectoryDiagModel  # noqa: E402

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
ARMS = ("D1_v2b_M1", "D2_v2b_M1", "D3_v2b_M1")
SEEDS = (42, 43, 44)


def load_phase40_result(fold: str, arm: str, seed: int) -> dict:
    sub = V2B_OUT / "univ_v2b_abl" / "dec_v2b_univ_results" if fold == "univ" else V2B_OUT / "other4_v2b_core" / "dec_v2b_other4_results"
    p = sub / "runs" / f"{fold}_{arm}_s{seed}" / "RESULT.json"
    return json.loads(p.read_bytes())


@torch.no_grad()
def eval_checkpoint_modes(
    model: TrajectoryDiagModel,
    ds: UntruncatedETHUCYDataset,
    device: str,
    batch_size: int = 32,
) -> dict:
    model.eval()
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)
    p_cur = model.encoder.cfg.p_target

    paths_full, logits_full = [], []
    paths_zres, logits_zres_orig, logits_zres_zgrid = [], [], []
    all_past, all_future, all_n_sc = [], [], []
    all_tracks, all_recs, all_wkeys = [], [], []

    raw_ratios, traj_ratios, end_ratios = [], [], []
    raw_res_sq = 0.0
    raw_m_sq = 0.0
    raw_elem_cnt = 0
    best_end_deltas = []

    for batch in loader:
        past = batch["past"].to(device)
        agent_mask = batch["agent_mask"].to(device)
        avail_mask = batch["avail_mask"].to(device)
        target_mask = batch["target_mask"].to(device)
        tmask_cpu = batch["target_mask"]
        if not tmask_cpu.any():
            continue

        Yw_f, lg_f, aux_f = model(
            past, avail_mask, agent_mask, p_cur=p_cur, target_mask=target_mask,
            zero_res=False, zero_grid_for_conf=False, return_diag=True,
        )
        Yw_z, lg_zg, _ = model(
            past, avail_mask, agent_mask, p_cur=p_cur, target_mask=target_mask,
            zero_res=True, zero_grid_for_conf=True, return_diag=False,
        )

        dt = aux_f["dec_tgt"]
        yl_full = dt["Y_local"]          # [M, K, T, 2]
        yl_m = dt["Y_m_local"]           # [M, K, T, 2]
        raw_m = dt["raw_m"]              # [M, K, T, 2]
        raw_res = dt["raw_res"]          # [M, K, T, 2]

        r_norm = torch.linalg.vector_norm(raw_res, dim=-1)
        m_norm = torch.linalg.vector_norm(raw_m, dim=-1)
        raw_ratios.append((r_norm / (m_norm + 1.0e-8)).cpu().numpy())
        raw_res_sq += float((raw_res * raw_res).sum().item())
        raw_m_sq += float((raw_m * raw_m).sum().item())
        raw_elem_cnt += int(raw_res.numel())

        t_diff = torch.linalg.vector_norm(yl_full - yl_m, dim=-1)
        t_base = torch.linalg.vector_norm(yl_m, dim=-1)
        traj_ratios.append((t_diff / (t_base + 1.0e-8)).cpu().numpy())
        end_ratios.append((t_diff[:, :, -1] / (t_base[:, :, -1] + 1.0e-8)).cpu().numpy())

        gt_t = batch["future"][tmask_cpu].to(device)
        err_full = torch.linalg.vector_norm(Yw_f[target_mask] - gt_t.unsqueeze(1), dim=-1).mean(dim=-1)
        best_k = err_full.argmin(dim=-1)
        rows_idx = torch.arange(best_k.shape[0], device=device)
        best_d = torch.linalg.vector_norm(yl_full[rows_idx, best_k, -1] - yl_m[rows_idx, best_k, -1], dim=-1)
        best_end_deltas.append(best_d.cpu().numpy())

        paths_full.append(Yw_f[target_mask].cpu().numpy())
        logits_full.append(lg_f[target_mask].cpu().numpy())
        paths_zres.append(Yw_z[target_mask].cpu().numpy())
        logits_zres_orig.append(lg_f[target_mask].cpu().numpy())
        logits_zres_zgrid.append(lg_zg[target_mask].cpu().numpy())

        all_past.append(batch["past"][tmask_cpu].numpy())
        all_future.append(batch["future"][tmask_cpu].numpy())
        b_idx, n_idx = torch.where(tmask_cpu)
        peds = batch["ped_ids"][b_idx, n_idx].numpy()
        all_n_sc.append(batch["n_agents"][b_idx].numpy())
        recs, t0s = batch["recording"], batch["frame_t0"]
        for bi, ped in zip(b_idx.tolist(), peds.tolist()):
            rec, t0 = recs[bi], t0s[bi]
            all_tracks.append(f"{rec}|{ped}")
            all_recs.append(rec)
            all_wkeys.append(f"{rec}|{t0}|{ped}")

    past_np = np.concatenate(all_past, axis=0)
    fut_np = np.concatenate(all_future, axis=0)
    nsc_np = np.concatenate(all_n_sc, axis=0)
    tr_np = np.array(all_tracks)
    rc_np = np.array(all_recs)
    wk_np = np.array(all_wkeys)

    m_full = compute_window_metrics(np.concatenate(paths_full, 0), np.concatenate(logits_full, 0), past_np, fut_np, nsc_np, tr_np, rc_np, wk_np)
    m_zres_orig = compute_window_metrics(np.concatenate(paths_zres, 0), np.concatenate(logits_zres_orig, 0), past_np, fut_np, nsc_np, tr_np, rc_np, wk_np)
    m_zres_zgrid = compute_window_metrics(np.concatenate(paths_zres, 0), np.concatenate(logits_zres_zgrid, 0), past_np, fut_np, nsc_np, tr_np, rc_np, wk_np)

    raw_all = np.concatenate([x.reshape(-1) for x in raw_ratios])
    traj_all = np.concatenate([x.reshape(-1) for x in traj_ratios])
    end_all = np.concatenate([x.reshape(-1) for x in end_ratios])
    best_end_all = np.concatenate(best_end_deltas)

    def _sum_metrics(m: dict[str, np.ndarray]) -> dict[str, float]:
        return {
            "minADE": float(m["minADE"].mean()),
            "minFDE": float(m["minFDE"].mean()),
            "Top1_ADE": float(m["Top1_ADE"].mean()),
            "Top1_FDE": float(m["Top1_FDE"].mean()),
            "J_cov": float(m["J_cov"].mean()),
            "jerk_p95": float(m["jerk_p95"].mean()),
        }

    return {
        "m_full": m_full,
        "m_zres_orig": m_zres_orig,
        "m_zres_zgrid": m_zres_zgrid,
        "summary_full": _sum_metrics(m_full),
        "summary_zres_orig_conf": _sum_metrics(m_zres_orig),
        "summary_zres_zero_grid_conf": _sum_metrics(m_zres_zgrid),
        "ratios": {
            "raw_ratio_mean": float(raw_all.mean()),
            "raw_ratio_median": float(np.median(raw_all)),
            "raw_ratio_p90": float(np.quantile(raw_all, 0.90)),
            "raw_rms_ratio": float(np.sqrt(raw_res_sq / max(raw_m_sq, 1e-12))),
            "traj_ratio_mean": float(traj_all.mean()),
            "endpoint_ratio_mean": float(end_all.mean()),
            "endpoint_ratio_median": float(np.median(end_all)),
            "best_mode_endpoint_delta_m": float(best_end_all.mean()),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"C2_LOCAL_AUDIT device={device}", flush=True)

    per_fold: dict[str, dict] = {}
    all_runs_meta: dict[str, dict] = {}
    max_ade_diff = 0.0
    max_fde_diff = 0.0

    for fold in FOLDS:
        test_ds = UntruncatedETHUCYDataset(DATA_ROOT, fold=fold, split="test")
        per_fold[fold] = {}
        for arm in ARMS:
            full_arrs, zorig_arrs, zzgrid_arrs = [], [], []
            run_recs = []
            for seed in SEEDS:
                res_p40 = load_phase40_result(fold, arm, seed)
                enc_cfg = EncoderV22SpecConfig(**res_p40["enc_cfg"])
                dec_cfg = TimelineDecoderDiagConfig(**res_p40["dec_cfg"])
                model = TrajectoryDiagModel(EncoderV22Spec(enc_cfg), dec_cfg).to(device)
                ckpt_p = CKPT_DIR / f"{fold}_{arm}_s{seed}.pt"
                assert ckpt_p.is_file(), f"Missing checkpoint {ckpt_p}"
                ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["ema"], strict=True)

                ev = eval_checkpoint_modes(model, test_ds, device=device, batch_size=32)
                ade_diff = abs(ev["summary_full"]["minADE"] - float(res_p40["test_summary"]["minADE"]))
                fde_diff = abs(ev["summary_full"]["minFDE"] - float(res_p40["test_summary"]["minFDE"]))
                max_ade_diff = max(max_ade_diff, ade_diff)
                max_fde_diff = max(max_fde_diff, fde_diff)
                assert ade_diff < 1e-5 and fde_diff < 1e-5, (
                    f"Fidelity mismatch on {fold}/{arm}/s{seed}: ade_diff={ade_diff}, fde_diff={fde_diff}"
                )

                full_arrs.append(ev["m_full"])
                zorig_arrs.append(ev["m_zres_orig"])
                zzgrid_arrs.append(ev["m_zres_zgrid"])
                rec = {
                    "fidelity_ade_diff": ade_diff,
                    "fidelity_fde_diff": fde_diff,
                    "full": ev["summary_full"],
                    "zero_res_orig_conf": ev["summary_zres_orig_conf"],
                    "zero_res_zero_grid_conf": ev["summary_zres_zero_grid_conf"],
                    "ratios": ev["ratios"],
                }
                run_recs.append(rec)
                all_runs_meta[f"{fold}_{arm}_s{seed}"] = rec

            ref_tracks = full_arrs[0]["tracks"]
            ref_recs = full_arrs[0]["recordings"]
            ref_hard = full_arrs[0]["hard"]
            boot_full_vs_zorig = {
                "minADE": paired_gain_stats([d["minADE"] for d in full_arrs], [d["minADE"] for d in zorig_arrs], ref_tracks, ref_recs),
                "minFDE": paired_gain_stats([d["minFDE"] for d in full_arrs], [d["minFDE"] for d in zorig_arrs], ref_tracks, ref_recs),
                "J_cov_pp": paired_gain_stats([d["J_cov"] for d in full_arrs], [d["J_cov"] for d in zorig_arrs], ref_tracks, ref_recs, higher_is_better=True),
                "hard_minFDE": paired_gain_stats([d["minFDE"] for d in full_arrs], [d["minFDE"] for d in zorig_arrs], ref_tracks, ref_recs, mask=ref_hard),
            }
            boot_full_vs_zzgrid_top1 = paired_gain_stats(
                [d["Top1_FDE"] for d in full_arrs], [d["Top1_FDE"] for d in zzgrid_arrs], ref_tracks, ref_recs
            )

            ratio_keys = list(run_recs[0]["ratios"].keys())
            mean_ratios = {k: float(np.mean([r["ratios"][k] for r in run_recs])) for k in ratio_keys}
            mean_full = {k: float(np.mean([r["full"][k] for r in run_recs])) for k in run_recs[0]["full"]}
            mean_zorig = {k: float(np.mean([r["zero_res_orig_conf"][k] for r in run_recs])) for k in run_recs[0]["zero_res_orig_conf"]}
            mean_zzgrid = {k: float(np.mean([r["zero_res_zero_grid_conf"][k] for r in run_recs])) for k in run_recs[0]["zero_res_zero_grid_conf"]}

            per_fold[fold][arm] = {
                "full_mean": mean_full,
                "zero_res_orig_conf_mean": mean_zorig,
                "zero_res_zero_grid_conf_mean": mean_zzgrid,
                "ratios_mean": mean_ratios,
                "bootstrap_full_vs_zero_res": boot_full_vs_zorig,
                "bootstrap_full_vs_zero_res_zero_grid_Top1_FDE": boot_full_vs_zzgrid_top1,
            }
            print(
                f"  {fold:6s} {arm:10s} | raw_rms={mean_ratios['raw_rms_ratio']:.3f} end_r={mean_ratios['endpoint_ratio_mean']:.3f} dEnd={mean_ratios['best_mode_endpoint_delta_m']:.3f}m | "
                f"minADE {mean_full['minADE']:.4f}->{mean_zorig['minADE']:.4f} ({boot_full_vs_zorig['minADE']['gain_pct']:+.2f}%) | "
                f"minFDE {mean_full['minFDE']:.4f}->{mean_zorig['minFDE']:.4f} ({boot_full_vs_zorig['minFDE']['gain_pct']:+.2f}%) | "
                f"Top1 {mean_full['Top1_FDE']:.4f}->{mean_zzgrid['Top1_FDE']:.4f} ({boot_full_vs_zzgrid_top1['gain_pct']:+.2f}%)",
                flush=True,
            )

    macro = {}
    for arm in ARMS:
        macro[arm] = {
            "full_minADE": float(np.mean([per_fold[f][arm]["full_mean"]["minADE"] for f in FOLDS])),
            "zres_minADE": float(np.mean([per_fold[f][arm]["zero_res_orig_conf_mean"]["minADE"] for f in FOLDS])),
            "full_minFDE": float(np.mean([per_fold[f][arm]["full_mean"]["minFDE"] for f in FOLDS])),
            "zres_minFDE": float(np.mean([per_fold[f][arm]["zero_res_orig_conf_mean"]["minFDE"] for f in FOLDS])),
            "full_J_cov": float(np.mean([per_fold[f][arm]["full_mean"]["J_cov"] for f in FOLDS])),
            "zres_J_cov": float(np.mean([per_fold[f][arm]["zero_res_orig_conf_mean"]["J_cov"] for f in FOLDS])),
            "full_jerk_p95": float(np.mean([per_fold[f][arm]["full_mean"]["jerk_p95"] for f in FOLDS])),
            "zres_jerk_p95": float(np.mean([per_fold[f][arm]["zero_res_orig_conf_mean"]["jerk_p95"] for f in FOLDS])),
            "raw_rms_ratio": float(np.mean([per_fold[f][arm]["ratios_mean"]["raw_rms_ratio"] for f in FOLDS])),
            "raw_ratio_mean": float(np.mean([per_fold[f][arm]["ratios_mean"]["raw_ratio_mean"] for f in FOLDS])),
            "endpoint_ratio_mean": float(np.mean([per_fold[f][arm]["ratios_mean"]["endpoint_ratio_mean"] for f in FOLDS])),
            "best_mode_endpoint_delta_m": float(np.mean([per_fold[f][arm]["ratios_mean"]["best_mode_endpoint_delta_m"] for f in FOLDS])),
        }

    report = {
        "status": "COMPLETE",
        "device": device,
        "checkpoints_evaluated": 45,
        "max_fidelity_ade_diff": max_ade_diff,
        "max_fidelity_fde_diff": max_fde_diff,
        "elapsed_sec": float(time.perf_counter() - t0),
        "fivefold_macro": macro,
        "per_fold": per_fold,
        "runs": all_runs_meta,
    }
    out_p = ROOT / "outputs" / "C2_RESIDUAL_BYPASS_REPORT.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nC2_AUDIT_COMPLETE max_ade_diff={max_ade_diff:.2e} max_fde_diff={max_fde_diff:.2e} elapsed={report['elapsed_sec']:.1f}s")
    print(json.dumps({"fivefold_macro": macro}, indent=2))


if __name__ == "__main__":
    main()

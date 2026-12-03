"""Dual-T4 parallel batch scheduler for E-R1..E-R5 Reference-Admitted Top-p Encoder studies."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from arms_ref_topp import OTHER4_CORE_ARMS, SENS_ARMS, UNIV_CORE_ARMS
from eth_ucy_untruncated import UntruncatedETHUCYDataset
from eval_ref_suite import run_er2_distractor_suite, run_er3_counterfactual_suite
from metrics_v21 import paired_gain_stats

SEEDS = (42, 43, 44)


def run_single_cli(args, gpu: str, fold: str, arm: str, seed: int, run_dir: Path) -> None:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    script = Path(__file__).with_name("train_eval_ref_topp.py")
    cmd = [
        sys.executable, "-u", str(script),
        "--data", str(args.data),
        "--out", str(run_dir),
        "--fold", fold,
        "--arm", arm,
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
    ]
    subprocess.run(cmd, env=env, check=True)


def summarize_fold(fold: str, arms: tuple[str, ...], runs_dir: Path, seeds: tuple[int, ...]) -> dict:
    arrays: dict[str, list[dict[str, np.ndarray]]] = {}
    results: dict[str, list[dict]] = {}
    ref_keys = ref_tracks = ref_recs = ref_fast = ref_hard = ref_crowded = None

    for arm in arms:
        arrays[arm] = []
        results[arm] = []
        for seed in seeds:
            rdir = runs_dir / f"{fold}_{arm}_s{seed}"
            res_p = rdir / "RESULT.json"
            if not res_p.is_file():
                return {"fold": fold, "status": "INCOMPLETE", "missing": str(rdir)}
            res = json.loads(res_p.read_bytes())
            mpath = rdir / "METRICS.npz"
            assert res["status"] == "PASS" and sha256(mpath.read_bytes()).hexdigest() == res["metrics_sha256"], rdir
            with np.load(mpath, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            if ref_keys is None:
                ref_keys = d["window_keys"]
                ref_tracks = d["tracks"]
                ref_recs = d["recordings"]
                ref_fast = d["fast"]
                ref_hard = d["hard"]
                ref_crowded = d["crowded"]
            else:
                np.testing.assert_array_equal(ref_keys, d["window_keys"])
            results[arm].append(res)
            arrays[arm].append(d)

    arm_means = {}
    for arm in arms:
        r5s = [r["test_summary"]["dense_audit_recall_top5"] for r in results[arm] if r["test_summary"]["dense_audit_recall_top5"] is not None]
        ep40_gs = [r["history"][-1]["grad_norm_selected"] for r in results[arm] if r.get("history")]
        ep40_gp = [r["history"][-1]["grad_norm_pruned"] for r in results[arm] if r.get("history")]
        ep40_gr = [r["history"][-1]["grad_norm_ref"] for r in results[arm] if r.get("history")]
        train_ks = [r["history"][-1]["mean_k_star"] for r in results[arm] if r.get("history")]
        test_ks = [r["test_summary"]["mean_k_star"] for r in results[arm]]
        row = {
            "parameters": results[arm][0]["parameters"],
            "trainable_parameters": results[arm][0]["trainable_parameters"],
            "dense_audit_recall_top5": float(np.mean(r5s)) if r5s else None,
            "train_ep40_k_star": float(np.mean(train_ks)) if train_ks else None,
            "mean_k_star": float(np.mean(test_ks)),
            "k_star_drift_test_minus_train": float(np.mean(test_ks) - np.mean(train_ks)) if train_ks else None,
            "zero_nb_rate": float(np.mean([r["test_summary"]["zero_nb_rate"] for r in results[arm]])),
            "nonsolo_zero_nb_rate": float(np.mean([r["test_summary"]["nonsolo_zero_nb_rate"] for r in results[arm]])),
            "mean_pi_self": float(np.mean([r["test_summary"]["mean_pi_self"] for r in results[arm]])),
            "attn_entropy": float(np.mean([r["test_summary"]["attn_entropy"] for r in results[arm]])),
            "s_ref_abs_mean": float(np.mean([r["test_summary"]["s_ref_abs_mean"] for r in results[arm]])),
            "s_nb_abs_mean": float(np.mean([r["test_summary"]["s_nb_abs_mean"] for r in results[arm]])),
            "stop_reason_shares": {
                k: float(np.mean([r["test_summary"]["stop_reason_shares"][k] for r in results[arm]]))
                for k in ("exhausted", "ref_cutoff", "top_p", "k_max")
            },
            "ep40_grad_selected": float(np.mean(ep40_gs)) if ep40_gs else 0.0,
            "ep40_grad_pruned": float(np.mean(ep40_gp)) if ep40_gp else 0.0,
            "ep40_grad_ref": float(np.mean(ep40_gr)) if ep40_gr else 0.0,
        }
        for k in ("minADE", "minFDE", "Top1_ADE", "Top1_FDE", "J_cov", "J_cont", "eff_good_clusters", "brier_minFDE", "acc_p95", "jerk_p95"):
            vals = [float(d[k].mean()) for d in arrays[arm]]
            row[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "by_seed": vals}
        arm_means[arm] = row

    comparisons = {}
    pairs = [
        ("R_vs_M1", "R_mirror_prior", "M1_free_ste"),
        ("R_vs_M0", "R_mirror_prior", "M0_tsa_L1_p09"),
        ("R_vs_full", "R_mirror_prior", "full_tsa_L1"),
        ("M1_vs_full", "M1_free_ste", "full_tsa_L1"),
        ("Amir_ste_vs_M1", "A_mirror_ste", "M1_free_ste"),
        ("Afree_prior_vs_M1", "A_free_prior", "M1_free_ste"),
        ("R_vs_Amir_ste", "R_mirror_prior", "A_mirror_ste"),
        ("R_vs_Afree_prior", "R_mirror_prior", "A_free_prior"),
    ]
    for cname, arm_a, arm_b in pairs:
        if arm_a in arrays and arm_b in arrays:
            comparisons[cname] = {
                "minFDE": paired_gain_stats([d["minFDE"] for d in arrays[arm_a]], [d["minFDE"] for d in arrays[arm_b]], ref_tracks, ref_recs),
                "minADE": paired_gain_stats([d["minADE"] for d in arrays[arm_a]], [d["minADE"] for d in arrays[arm_b]], ref_tracks, ref_recs),
                "Top1_FDE": paired_gain_stats([d["Top1_FDE"] for d in arrays[arm_a]], [d["Top1_FDE"] for d in arrays[arm_b]], ref_tracks, ref_recs),
                "J_cov_pp": paired_gain_stats([d["J_cov"] for d in arrays[arm_a]], [d["J_cov"] for d in arrays[arm_b]], ref_tracks, ref_recs, higher_is_better=True),
                "hard_minFDE": paired_gain_stats([d["minFDE"] for d in arrays[arm_a]], [d["minFDE"] for d in arrays[arm_b]], ref_tracks, ref_recs, mask=ref_hard),
                "fast_minFDE": paired_gain_stats([d["minFDE"] for d in arrays[arm_a]], [d["minFDE"] for d in arrays[arm_b]], ref_tracks, ref_recs, mask=ref_fast),
            }

    return {
        "fold": fold,
        "status": "COMPLETE",
        "windows": int(len(ref_keys)),
        "tracks": int(len(np.unique(ref_tracks))),
        "crowded_windows": int(ref_crowded.sum()),
        "arm_means": arm_means,
        "comparisons": comparisons,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", required=True, choices=("univ_ref_abl", "other4_ref_core"))
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--workers-per-gpu", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hours", type=float, default=2.8)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs_dir = out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    deadline = t_start + args.hours * 3600.0

    n_avail = torch.cuda.device_count()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if n_avail > 0:
        gpus = [g for g in gpus if int(g) < n_avail] or ["0"]
    else:
        gpus = ["cpu"]

    jobs: list[tuple[str, str, int]] = []
    if args.suite == "univ_ref_abl":
        for arm in UNIV_CORE_ARMS:
            for seed in SEEDS:
                jobs.append(("univ", arm, seed))
        for arm in SENS_ARMS:
            jobs.append(("univ", arm, 42))
        fold_arms = {"univ": UNIV_CORE_ARMS}
        sens_targets = [("univ", SENS_ARMS)]
    else:
        folds = ("eth", "hotel", "zara01", "zara02")
        for fold in folds:
            for arm in OTHER4_CORE_ARMS:
                for seed in SEEDS:
                    jobs.append((fold, arm, seed))
        for arm in SENS_ARMS:
            jobs.append(("zara01", arm, 42))
        fold_arms = {fold: OTHER4_CORE_ARMS for fold in folds}
        sens_targets = [("zara01", SENS_ARMS)]

    slots = [g for g in gpus for _ in range(max(1, args.workers_per_gpu))]
    pending = deque(
        (fold, arm, seed)
        for (fold, arm, seed) in jobs
        if not (runs_dir / f"{fold}_{arm}_s{seed}" / "RESULT.json").is_file()
    )
    print(f"REF_TOPP_START suite={args.suite} total_jobs={len(jobs)} pending={len(pending)} slots={slots}", flush=True)

    active: dict = {}
    with ThreadPoolExecutor(max_workers=len(slots)) as ex:
        free_slots = deque(slots)
        while pending or active:
            while pending and free_slots and time.monotonic() < deadline:
                fold, arm, seed = pending.popleft()
                gpu = free_slots.popleft()
                rdir = runs_dir / f"{fold}_{arm}_s{seed}"
                fut = ex.submit(run_single_cli, args, gpu, fold, arm, seed, rdir)
                active[fut] = (gpu, fold, arm, seed)

            if not active:
                break
            done_futs = [f for f in active if f.done()]
            if not done_futs:
                time.sleep(2.0)
                continue
            for f in done_futs:
                gpu, fold, arm, seed = active.pop(f)
                free_slots.append(gpu)
                f.result()
                print(f"DONE {fold}/{arm}_s{seed} on gpu={gpu} (rem_pending={len(pending)})", flush=True)

            if time.monotonic() >= deadline and pending:
                print(f"SOFT_DEADLINE_REACHED pending={len(pending)}", flush=True)
                break

    timed_out = len(pending) > 0
    summaries = {f: summarize_fold(f, a, runs_dir, SEEDS) for f, a in fold_arms.items()}

    sens_summary = {}
    for sfold, sarms in sens_targets:
        sens_summary[sfold] = {}
        for arm in sarms:
            rp = runs_dir / f"{sfold}_{arm}_s42" / "RESULT.json"
            if rp.is_file():
                j = json.loads(rp.read_bytes())
                sens_summary[sfold][arm] = {
                    "minADE": j["test_summary"]["minADE"],
                    "minFDE": j["test_summary"]["minFDE"],
                    "J_cov": j["test_summary"]["J_cov"],
                    "Top1_FDE": j["test_summary"]["Top1_FDE"],
                    "mean_k_star": j["test_summary"]["mean_k_star"],
                    "nonsolo_zero_nb_rate": j["test_summary"]["nonsolo_zero_nb_rate"],
                    "stop_reason_shares": j["test_summary"]["stop_reason_shares"],
                }

    # Run E-R2 (Distractor), E-R3 (Counterfactual Judge), E-R4 (Density & Drift) on completed folds
    eval_dev = f"cuda:{gpus[0]}" if gpus[0] != "cpu" else "cpu"
    er2_all, er3_all, er4_all = {}, {}, {}
    if not timed_out:
        for fold, core_arms in fold_arms.items():
            ds_test = UntruncatedETHUCYDataset(args.data, fold=fold, split="test")
            r2_arms = ("M0_tsa_L1_p09", "M1_free_ste", "R_mirror_prior")
            if fold == "univ":
                r2_arms = ("M0_tsa_L1_p09", "M1_free_ste", "A_mirror_ste", "A_free_prior", "R_mirror_prior")
            er2_all[fold] = run_er2_distractor_suite(
                ds_test, fold, runs_dir, r2_arms, SEEDS, device=eval_dev, max_scenes=500, k_list=(1, 3, 5)
            )
            r3_arms = ("M1_free_ste", "R_mirror_prior")
            if fold == "univ":
                r3_arms = ("M1_free_ste", "A_mirror_ste", "A_free_prior", "R_mirror_prior")
            er3_all[fold] = run_er3_counterfactual_suite(
                ds_test, fold, runs_dir, r3_arms, ("full_tsa_L1", "M0_tsa_L1_p09"), SEEDS, device=eval_dev, max_targets=2000
            )
            er4_all[fold] = {}
            for arm in core_arms:
                res_l = [json.loads((runs_dir / f"{fold}_{arm}_s{s}" / "RESULT.json").read_bytes()) for s in SEEDS]
                bins = {}
                for bname in ("<=3", "4-8", "9-16", ">16"):
                    w0 = res_l[0]["test_summary"]["er4_density_bins"][bname]["windows"]
                    if w0 == 0:
                        bins[bname] = {"windows": 0}
                    else:
                        bkeys = ("mean_k_star", "empty_admit_rate", "minADE", "minFDE", "J_cov", "stop_exhausted_share", "stop_ref_cutoff_share", "stop_topp_share", "stop_kmax_share")
                        bins[bname] = {"windows": w0, **{bk: float(np.mean([r["test_summary"]["er4_density_bins"][bname][bk] for r in res_l])) for bk in bkeys}}
                train_ks = [r["history"][-1]["mean_k_star"] for r in res_l if r.get("history")]
                test_ks = [r["test_summary"]["mean_k_star"] for r in res_l]
                er4_all[fold][arm] = {
                    "train_ep40_k_star": float(np.mean(train_ks)),
                    "test_k_star": float(np.mean(test_ks)),
                    "drift_test_minus_train": float(np.mean(test_ks) - np.mean(train_ks)),
                    "bins": bins,
                }
        (out / "E_R2_DISTRACTOR.json").write_text(json.dumps(er2_all, indent=2) + "\n", encoding="utf-8", newline="\n")
        (out / "E_R3_COUNTERFACTUAL.json").write_text(json.dumps(er3_all, indent=2) + "\n", encoding="utf-8", newline="\n")
        (out / "E_R4_DENSITY_DRIFT.json").write_text(json.dumps(er4_all, indent=2) + "\n", encoding="utf-8", newline="\n")
        print("E_R2_R3_R4_COMPLETE", flush=True)

    status = {
        "suite": args.suite,
        "status": "PARTIAL" if timed_out else "COMPLETE",
        "elapsed_sec": float(time.monotonic() - t_start),
        "remaining_pending": len(pending),
        "fold_summaries": summaries,
        "sensitivity_s42": sens_summary,
    }
    (out / "STUDY_SUMMARY.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "STATUS.json").write_text(
        json.dumps({"status": status["status"], "suite": args.suite, "elapsed_sec": status["elapsed_sec"]}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"REF_TOPP_COMPLETE suite={args.suite} status={status['status']} elapsed={status['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

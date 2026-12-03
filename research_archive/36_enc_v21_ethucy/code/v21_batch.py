"""Dual-T4 parallel batch scheduler and formal bootstrap summarizer for Encoder v2.1 studies."""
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

from arms_v21 import OTHER4_CORE_ARMS, UNIV_GATE_ABL_ARMS
from metrics_v21 import paired_gain_stats
from stage0_recall_probe import run_recall_probe
from v21_eff_bench import run_eff_benchmark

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
    script = Path(__file__).with_name("train_eval_v21.py")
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
    base_arm = "full_elite_L1"
    for arm in arms:
        row = {
            "parameters": results[arm][0]["parameters"],
            "trainable_parameters": results[arm][0]["trainable_parameters"],
            "dense_audit_recall_top5": float(np.mean([
                r["test_summary"]["dense_audit_recall_top5"]
                for r in results[arm]
                if r["test_summary"]["dense_audit_recall_top5"] is not None
            ])) if results[arm][0]["test_summary"]["dense_audit_recall_top5"] is not None else None,
            "mean_k_star": float(np.mean([r["test_summary"]["mean_k_star"] for r in results[arm]])),
            "zero_nb_rate": float(np.mean([r["test_summary"]["zero_nb_rate"] for r in results[arm]])),
            "mean_pi_self": float(np.mean([r["test_summary"]["mean_pi_self"] for r in results[arm]])),
        }
        for k in ("minADE", "minFDE", "Top1_ADE", "Top1_FDE", "J_cov", "J_cont", "eff_good_clusters", "brier_minFDE", "acc_p95", "jerk_p95"):
            vals = [float(d[k].mean()) for d in arrays[arm]]
            row[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "by_seed": vals}
        # Net rescue on J_cov vs full_elite_L1
        if base_arm in arrays:
            res_l, lost_l = [], []
            for da, db in zip(arrays[arm], arrays[base_arm]):
                ga = da["J_cov"] > 0.5
                gb = db["J_cov"] > 0.5
                res_l.append(float((~gb & ga).mean()))
                lost_l.append(float((gb & ~ga).mean()))
            row["net_rescue_jcov_vs_full"] = {
                "rescue_mean": float(np.mean(res_l)),
                "lost_mean": float(np.mean(lost_l)),
                "net_pp": float(100.0 * (np.mean(res_l) - np.mean(lost_l))),
            }
        arm_means[arm] = row

    comparisons = {}
    pairs = [
        ("M1_p09_vs_full", "M1_elite_L1_p09", "full_elite_L1"),
        ("M1_p09_vs_M0_p09", "M1_elite_L1_p09", "M0_elite_L1_p09"),
        ("M1_p10_vs_full", "M1_elite_L1_p10", "full_elite_L1"),
        ("M1_p075_vs_full", "M1_elite_L1_p075", "full_elite_L1"),
        ("M1_p09_vs_noste", "M1_elite_L1_p09", "M1_noste_p09"),
        ("M1_p09_vs_M2", "M1_elite_L1_p09", "M2_hc_L1"),
        ("M1_ctarg_vs_elite", "M1_ctarg_L1_p09", "M1_elite_L1_p09"),
        ("M1_L2_vs_L1", "M1_elite_L2_p09", "M1_elite_L1_p09"),
        ("M1_de8_vs_de16", "M1_elite_L1_de8_p09", "M1_elite_L1_p09"),
        ("M1_anchor_vs_knn", "M1_elite_L1_p09", "M1_knn_L1_p09"),
        ("M1_decay_vs_maxt", "M1_elite_L1_p09", "M1_maxt_L1_p09"),
        ("M1_rec_vs_norec", "M1_elite_L1_p09", "M1_norec_L1_p09"),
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
    p.add_argument("--suite", required=True, choices=("univ_gate_abl", "other4_gate"))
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

    # Stage 0 Recall Probe on univ
    if args.suite == "univ_gate_abl":
        s0 = run_recall_probe(args.data, fold="univ", split="test")
        (out / "STAGE0_RECALL.json").write_text(json.dumps(s0, indent=2) + "\n", encoding="utf-8", newline="\n")
        print("STAGE0_RECALL_COMPLETE", json.dumps(s0["methods"]), flush=True)
        jobs = [("univ", arm, seed) for arm in UNIV_GATE_ABL_ARMS for seed in SEEDS]
        fold_arms = {"univ": UNIV_GATE_ABL_ARMS}
    else:
        folds = ("eth", "hotel", "zara01", "zara02")
        jobs = [(fold, arm, seed) for fold in folds for arm in OTHER4_CORE_ARMS for seed in SEEDS]
        fold_arms = {fold: OTHER4_CORE_ARMS for fold in folds}

    # Build worker slots (workers-per-gpu on each visible GPU)
    slots = [g for g in gpus for _ in range(max(1, args.workers_per_gpu))]
    pending = deque(
        (fold, arm, seed)
        for (fold, arm, seed) in jobs
        if not (runs_dir / f"{fold}_{arm}_s{seed}" / "RESULT.json").is_file()
    )
    print(f"SCHEDULER_START suite={args.suite} total_jobs={len(jobs)} pending={len(pending)} slots={slots}", flush=True)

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

    if args.suite == "univ_gate_abl" and not timed_out:
        eff_dev = f"cuda:{gpus[0]}" if gpus[0] != "cpu" else "cpu"
        eff_rep = run_eff_benchmark(out / "V21_EFFICIENCY.json", device=eff_dev)
        print("V21_EFF_COMPLETE", json.dumps(eff_rep["crossovers"]), flush=True)

    status = {
        "suite": args.suite,
        "status": "PARTIAL" if timed_out else "COMPLETE",
        "elapsed_sec": float(time.monotonic() - t_start),
        "remaining_pending": len(pending),
        "fold_summaries": summaries,
    }
    (out / "STUDY_SUMMARY.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "STATUS.json").write_text(
        json.dumps({"status": status["status"], "suite": args.suite, "elapsed_sec": status["elapsed_sec"]}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"SUITE_STATUS {args.suite} {status['status']} elapsed={status['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Dual-T4 parallel batch scheduler for C1 + C3 + C4 (24 runs) and formal bootstrap summarizer."""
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

from arms_diag import DIAG_JOBS, SEEDS
from metrics_v21 import paired_gain_stats


def run_single_cli(args, gpu: str, job: dict, run_dir: Path) -> None:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    script = Path(__file__).with_name("train_eval_diag.py")
    cmd = [
        sys.executable, "-u", str(script),
        "--data", str(args.data),
        "--out", str(run_dir),
        "--fold", job["fold"],
        "--arm", job["arm"],
        "--seed", str(job["seed"]),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--target-budget", str(job["target_budget"] or 0),
        "--subsample-seed", str(job["subsample_seed"]),
    ]
    subprocess.run(cmd, env=env, check=True)


def _load_arm_runs(runs_dir: Path, run_prefix: str, seeds: tuple[int, ...]) -> tuple[list[dict], list[dict[str, np.ndarray]]] | None:
    res_l, arr_l = [], []
    for seed in seeds:
        rdir = runs_dir / f"{run_prefix}_s{seed}"
        rp = rdir / "RESULT.json"
        if not rp.is_file():
            return None
        res = json.loads(rp.read_bytes())
        mp = rdir / "METRICS.npz"
        assert res["status"] == "PASS" and sha256(mp.read_bytes()).hexdigest() == res["metrics_sha256"], rdir
        with np.load(mp, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        res_l.append(res)
        arr_l.append(d)
    return res_l, arr_l


def _summarize_arm(res_l: list[dict], arr_l: list[dict[str, np.ndarray]]) -> dict:
    r5s = [r["test_summary"]["dense_audit_recall_top5"] for r in res_l if r["test_summary"]["dense_audit_recall_top5"] is not None]
    max_gps = [max((e.get("grad_norm_pruned", 0.0) for e in r.get("history", [])), default=0.0) for r in res_l]
    row = {
        "fold": res_l[0]["fold"],
        "arm": res_l[0]["arm"],
        "target_budget": res_l[0].get("target_budget"),
        "train_targets": res_l[0]["train_targets"],
        "windows": res_l[0]["test_summary"]["windows"],
        "tracks": res_l[0]["test_summary"]["tracks"],
        "encoder_parameters": res_l[0]["encoder_parameters"],
        "decoder_parameters": res_l[0]["decoder_parameters"],
        "parameters": res_l[0]["parameters"],
        "dense_audit_recall_top5": float(np.mean(r5s)) if r5s else None,
        "mean_k_star": float(np.mean([r["test_summary"]["mean_k_star"] for r in res_l])),
        "zero_nb_rate": float(np.mean([r["test_summary"]["zero_nb_rate"] for r in res_l])),
        "nonsolo_zero_nb_rate": float(np.mean([r["test_summary"]["nonsolo_zero_nb_rate"] for r in res_l])),
        "mean_pi_self": float(np.mean([r["test_summary"]["mean_pi_self"] for r in res_l])),
        "max_grad_pruned": float(max(max_gps)) if max_gps else 0.0,
    }
    for k in ("minADE", "minFDE", "Top1_ADE", "Top1_FDE", "J_cov", "J_cont", "eff_good_clusters", "brier_minFDE", "acc_p95", "jerk_p95"):
        vals = [float(d[k].mean()) for d in arr_l]
        row[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "by_seed": vals}
    return row


def _paired_block(arr_a: list[dict[str, np.ndarray]], arr_b: list[dict[str, np.ndarray]]) -> dict:
    ref_keys = arr_a[0]["window_keys"]
    for d in arr_a + arr_b:
        np.testing.assert_array_equal(ref_keys, d["window_keys"])
    ref_tracks = arr_a[0]["tracks"]
    ref_recs = arr_a[0]["recordings"]
    ref_hard = arr_a[0]["hard"]
    ref_fast = arr_a[0]["fast"]
    return {
        "minADE": paired_gain_stats([d["minADE"] for d in arr_a], [d["minADE"] for d in arr_b], ref_tracks, ref_recs),
        "minFDE": paired_gain_stats([d["minFDE"] for d in arr_a], [d["minFDE"] for d in arr_b], ref_tracks, ref_recs),
        "Top1_FDE": paired_gain_stats([d["Top1_FDE"] for d in arr_a], [d["Top1_FDE"] for d in arr_b], ref_tracks, ref_recs),
        "J_cov_pp": paired_gain_stats([d["J_cov"] for d in arr_a], [d["J_cov"] for d in arr_b], ref_tracks, ref_recs, higher_is_better=True),
        "hard_minFDE": paired_gain_stats([d["minFDE"] for d in arr_a], [d["minFDE"] for d in arr_b], ref_tracks, ref_recs, mask=ref_hard),
        "fast_minFDE": paired_gain_stats([d["minFDE"] for d in arr_a], [d["minFDE"] for d in arr_b], ref_tracks, ref_recs, mask=ref_fast),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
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

    slots = [g for g in gpus for _ in range(max(1, args.workers_per_gpu))]
    pending = deque(
        job for job in DIAG_JOBS
        if not (runs_dir / job["run_id"] / "RESULT.json").is_file()
    )
    print(f"DIAG_SCHEDULER_START total_jobs={len(DIAG_JOBS)} pending={len(pending)} slots={slots}", flush=True)

    active: dict = {}
    with ThreadPoolExecutor(max_workers=len(slots)) as ex:
        free_slots = deque(slots)
        while pending or active:
            while pending and free_slots and time.monotonic() < deadline:
                job = pending.popleft()
                gpu = free_slots.popleft()
                rdir = runs_dir / job["run_id"]
                fut = ex.submit(run_single_cli, args, gpu, job, rdir)
                active[fut] = (gpu, job)

            if not active:
                break
            done_futs = [f for f in active if f.done()]
            if not done_futs:
                time.sleep(2.0)
                continue
            for f in done_futs:
                gpu, job = active.pop(f)
                free_slots.append(gpu)
                f.result()
                print(f"DONE {job['run_id']} on gpu={gpu} (rem_pending={len(pending)})", flush=True)

            if time.monotonic() >= deadline and pending:
                print(f"SOFT_DEADLINE_REACHED pending={len(pending)}", flush=True)
                break

    timed_out = len(pending) > 0

    c1_summary = {}
    for fold in ("eth", "hotel", "zara01", "zara02"):
        loaded = _load_arm_runs(runs_dir, f"{fold}_ART_M1_v2b", SEEDS)
        c1_summary[fold] = _summarize_arm(*loaded) if loaded else {"status": "INCOMPLETE"}

    c3_arms = {}
    c3_loaded = {}
    for arm in ("D0_E_only_M1", "ART_h_pool_M1"):
        loaded = _load_arm_runs(runs_dir, f"univ_{arm}", SEEDS)
        if loaded:
            c3_loaded[arm] = loaded
            c3_arms[arm] = _summarize_arm(*loaded)
        else:
            c3_arms[arm] = {"status": "INCOMPLETE"}
    c3_comp = {}
    if len(c3_loaded) == 2:
        c3_comp["ART_h_pool_vs_D0_E_only"] = _paired_block(c3_loaded["ART_h_pool_M1"][1], c3_loaded["D0_E_only_M1"][1])

    c4_arms = {}
    c4_loaded = {}
    for arm in ("ART_M1_v2b", "D0_v2b_M1"):
        loaded = _load_arm_runs(runs_dir, f"zara02_sub9900_{arm}", SEEDS)
        if loaded:
            c4_loaded[arm] = loaded
            c4_arms[arm] = _summarize_arm(*loaded)
        else:
            c4_arms[arm] = {"status": "INCOMPLETE"}
    c4_comp = {}
    if len(c4_loaded) == 2:
        c4_comp["sub9900_D0_vs_ART"] = _paired_block(c4_loaded["D0_v2b_M1"][1], c4_loaded["ART_M1_v2b"][1])

    summary = {
        "suite": "dec_diag_c1_c3_c4",
        "status": "PARTIAL" if timed_out else "COMPLETE",
        "elapsed_sec": float(time.monotonic() - t_start),
        "remaining_pending": len(pending),
        "C1_sparse_folds_ART_M1_v2b": c1_summary,
        "C3_univ_arms": c3_arms,
        "C3_internal_comparison": c3_comp,
        "C4_zara02_sub9900_arms": c4_arms,
        "C4_internal_comparison": c4_comp,
    }
    (out / "STUDY_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "STATUS.json").write_text(
        json.dumps({"status": summary["status"], "suite": summary["suite"], "elapsed_sec": summary["elapsed_sec"]}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"DIAG_BATCH_COMPLETE status={summary['status']} elapsed={summary['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

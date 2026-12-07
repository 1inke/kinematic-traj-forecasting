"""Dual-GPU parallel scheduler for EXP-N2-GATE (Stage 1 grid search & Stage 2 main runs)."""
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
import threading
import time

if sys.platform == "win32":
    _lib_bin = Path(sys.executable).parent / "Library" / "bin"
    if _lib_bin.is_dir():
        os.add_dll_directory(str(_lib_bin))
        os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")

import torch  # noqa: E402
import numpy as np  # noqa: E402

from arms_n2 import MAIN_ARMS, STAGE1_LAM_GRID  # noqa: E402

ALL_FOLDS = ("univ", "zara01", "eth", "hotel", "zara02")
ALL_SEEDS = (42, 43, 44)


def run_single_cli(
    args,
    gpu: str,
    fold: str,
    arm: str,
    seed: int,
    run_dir: Path,
) -> None:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    script = Path(__file__).with_name("train_eval_n2.py")
    cmd = [
        sys.executable, "-u", str(script),
        "--data", str(args.data),
        "--out", str(run_dir),
        "--stage", str(args.stage),
        "--fold", fold,
        "--arm", arm,
        "--seed", str(seed),
        "--lam-star", str(args.lam_star),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
    ]
    if args.stage == "stage2" and fold == "univ":
        cmd.append("--keep-ckpt")
    else:
        cmd.append("--no-keep-ckpt")
    subprocess.run(cmd, env=env, check=True)


def run_queue(args, jobs: list[tuple[str, str, int]], runs_dir: Path) -> tuple[list[dict], list[dict]]:
    t0 = time.perf_counter()
    deadline = t0 + args.hours * 3600.0
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    workers = [g for g in gpus for _ in range(args.workers_per_gpu)]

    pending: deque[tuple[str, str, int]] = deque()
    results: list[dict] = []
    for fold, arm, seed in jobs:
        rdir = runs_dir / f"{fold}_{arm}_s{seed}"
        res_p = rdir / "RESULT.json"
        if res_p.is_file():
            res = json.loads(res_p.read_bytes())
            if res.get("status") == "PASS":
                results.append(res)
                continue
        pending.append((fold, arm, seed))

    print(f"N2_QUEUE stage={args.stage} total={len(jobs)} cached={len(results)} pending={len(pending)} workers={len(workers)}", flush=True)

    fail_lock = threading.Lock()
    failures: list[dict] = []

    def _worker(wid: int, gpu: str) -> list[dict]:
        done: list[dict] = []
        while pending:
            if time.perf_counter() >= deadline:
                print(f"[w{wid}/g{gpu}] Time budget reached, stopping gracefully.", flush=True)
                break
            try:
                fold, arm, seed = pending.popleft()
            except IndexError:
                break
            rdir = runs_dir / f"{fold}_{arm}_s{seed}"
            t_j = time.perf_counter()
            ok = False
            last_err = ""
            for attempt in (1, 2):
                try:
                    run_single_cli(args, gpu, fold, arm, seed, rdir)
                    ok = True
                    break
                except Exception as exc:
                    last_err = repr(exc)
                    print(f"[w{wid}/g{gpu}] RETRY {fold} {arm} s{seed} attempt={attempt} err={last_err}", flush=True)
                    time.sleep(5.0)
            if ok:
                res = json.loads((rdir / "RESULT.json").read_bytes())
                done.append(res)
                print(f"[w{wid}/g{gpu}] DONE {fold} {arm} s{seed} ({time.perf_counter() - t_j:.1f}s)", flush=True)
            else:
                with fail_lock:
                    failures.append({"fold": fold, "arm": arm, "seed": seed, "error": last_err})
                print(f"[w{wid}/g{gpu}] FAILED {fold} {arm} s{seed}: {last_err}", flush=True)
        return done

    if pending:
        with ThreadPoolExecutor(max_workers=len(workers)) as ex:
            futs = [ex.submit(_worker, i, g) for i, g in enumerate(workers)]
            for fut in futs:
                results.extend(fut.result())

    return results, failures


def select_stage1_lambda(runs_dir: Path, folds: tuple[str, ...]) -> dict:
    grid_rows = []
    for arm, lam_val in STAGE1_LAM_GRID.items():
        per_fold = {}
        ok = True
        for fold in folds:
            res_p = runs_dir / f"{fold}_{arm}_s42" / "RESULT.json"
            if not res_p.is_file():
                ok = False
                continue
            res = json.loads(res_p.read_bytes())
            vs = res["val_summary"]
            vm = res.get("val_mech_summary") or {}
            per_fold[fold] = {
                "minFDE": float(vs["minFDE"]),
                "minADE": float(vs["minADE"]),
                "J_cov": float(vs["J_cov"]),
                "mean_k_star": float(vs["mean_k_star"]),
                "nonsolo_zero_nb_rate": float(vs["nonsolo_zero_nb_rate"]),
                "K_nonstat_val": vm.get("K_nonstat"),
                "Z_nonstat_val": vm.get("Z_nonstat"),
            }
        row = {
            "arm": arm,
            "lam": float(lam_val),
            "complete": ok and len(per_fold) == len(folds),
            "per_fold": per_fold,
        }
        if per_fold:
            row["macro_val_minFDE"] = float(np.mean([per_fold[f]["minFDE"] for f in per_fold]))
            row["macro_val_minADE"] = float(np.mean([per_fold[f]["minADE"] for f in per_fold]))
            row["macro_val_J_cov"] = float(np.mean([per_fold[f]["J_cov"] for f in per_fold]))
            row["macro_val_mean_k_star"] = float(np.mean([per_fold[f]["mean_k_star"] for f in per_fold]))
            row["macro_val_nonsolo_zero_nb_rate"] = float(np.mean([per_fold[f]["nonsolo_zero_nb_rate"] for f in per_fold]))
        grid_rows.append(row)

    complete_rows = [r for r in grid_rows if r["complete"]]
    selection = {
        "rule": "5-fold macro val minFDE <= 1.005 * best_macro_minFDE AND macro val nonsolo_zero_nb_rate <= 0.10; pick max lambda (fallback 0.003 + price_constrained=True if no lambda > 0 qualifies)",
        "complete_grid_count": len(complete_rows),
        "selected_lam_star": None,
        "selected_arm": None,
        "price_constrained": None,
        "best_macro_val_minFDE": None,
        "threshold_1p005": None,
        "eligible_arms": [],
    }
    if len(complete_rows) == len(STAGE1_LAM_GRID):
        best_fde = min(r["macro_val_minFDE"] for r in complete_rows)
        thresh = 1.005 * best_fde
        eligible = [
            r for r in complete_rows
            if r["macro_val_minFDE"] <= thresh and r["macro_val_nonsolo_zero_nb_rate"] <= 0.10
        ]
        eligible_pos = [r for r in eligible if r["lam"] > 0.0]
        selection["best_macro_val_minFDE"] = float(best_fde)
        selection["threshold_1p005"] = float(thresh)
        selection["eligible_arms"] = [r["arm"] for r in eligible]
        if eligible_pos:
            chosen = max(eligible_pos, key=lambda r: r["lam"])
            selection["selected_lam_star"] = float(chosen["lam"])
            selection["selected_arm"] = chosen["arm"]
            selection["price_constrained"] = False
        else:
            selection["selected_lam_star"] = 0.003
            selection["selected_arm"] = "N2_lam_0p003_fallback"
            selection["price_constrained"] = True

    return {"grid": grid_rows, "selection": selection}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stage", required=True, choices=("stage1", "stage2"))
    p.add_argument("--folds", default=",".join(ALL_FOLDS))
    p.add_argument("--arms", default="")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--lam-star", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--workers-per-gpu", type=int, default=2)
    p.add_argument("--hours", type=float, default=3.2)
    args = p.parse_args()

    out_root = Path(args.out)
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    folds = tuple(x.strip() for x in args.folds.split(",") if x.strip())

    if args.stage == "stage1":
        arms = tuple(STAGE1_LAM_GRID.keys())
        seeds = (42,)
    else:
        arms = tuple(x.strip() for x in args.arms.split(",") if x.strip()) if args.arms else MAIN_ARMS
        seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())

    # Order jobs with heavier folds first so dual-GPU tail doesn't stall on univ.
    fold_order = [f for f in ("univ", "zara01", "zara02", "hotel", "eth") if f in folds]
    jobs = [(f, a, s) for f in fold_order for a in arms for s in seeds]

    t0 = time.perf_counter()
    done, failures = run_queue(args, jobs, runs_dir)

    manifest = {
        "stage": args.stage,
        "folds": list(folds),
        "arms": list(arms),
        "seeds": list(seeds),
        "lam_star": float(args.lam_star),
        "total_jobs": len(jobs),
        "completed_jobs": len(done),
        "failed_count": len(failures),
        "failed_jobs": failures,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    (out_root / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.stage == "stage1":
        agg = select_stage1_lambda(runs_dir, folds)
        (out_root / "LAMBDA_GRID_VAL.json").write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
        print(f"STAGE1_SELECTION: {json.dumps(agg['selection'])}", flush=True)


if __name__ == "__main__":
    main()

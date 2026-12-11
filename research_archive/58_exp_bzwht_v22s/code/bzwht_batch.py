"""Concurrent batch runner for EXP-BZ-WHT (Phase 58) with resume support."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time

FOLDS_ALL = ("hotel", "eth", "zara01", "zara02", "univ")


def run_one(
    slot_q: queue.Queue,
    job: tuple[str, str, int],
    *,
    data_root: Path,
    whiten_dir: Path,
    runs_dir: Path,
    code48: Path,
    code57: Path,
    src_dir: Path,
    epochs: int,
    batch_size: int,
    stagger_sec: float,
    backend: str,
) -> tuple[str, bool, str]:
    fold, arm, seed = job
    tag = f"{fold}_{arm}_s{seed}"
    out_dir = runs_dir / tag
    if (out_dir / "RESULT.json").is_file() and (out_dir / "METRICS.npz").is_file():
        return tag, True, "cached"

    slot_id, gpu_id = slot_q.get()
    try:
        if stagger_sec > 0:
            time.sleep(stagger_sec * (slot_id % 4))
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu_id),
            PYTHONPATH=os.pathsep.join([str(src_dir), str(code57), str(code48)]),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        cmd = [
            sys.executable, "-u", str(src_dir / "train_eval_bzwht.py"),
            "--data", str(data_root),
            "--out", str(out_dir),
            "--whiten_dir", str(whiten_dir),
            "--fold", fold,
            "--arm", arm,
            "--seed", str(seed),
            "--epochs", str(epochs),
            "--batch-size", str(batch_size),
            "--device", "cuda",
            "--backend", backend,
        ]
        last_err = ""
        for attempt in (1, 2):
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if res.returncode == 0 and (out_dir / "RESULT.json").is_file() and (out_dir / "METRICS.npz").is_file():
                line = [ln for ln in (res.stdout or "").splitlines() if "BZWHT_RUN_DONE" in ln]
                msg = line[-1] if line else "ok"
                return tag, True, f"[slot={slot_id} gpu={gpu_id} att={attempt}] {msg}"
            last_err = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-600:]
            time.sleep(2.0)
        return tag, False, f"[slot={slot_id} gpu={gpu_id}] FAILED: {last_err}"
    finally:
        slot_q.put((slot_id, gpu_id))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--whiten_dir", "--whiten-dir", dest="whiten_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--code48", required=True)
    p.add_argument("--code57", required=True)
    p.add_argument("--arms", required=True)
    p.add_argument("--folds", default=",".join(FOLDS_ALL))
    p.add_argument("--seeds", default="47,48,49,50,51")
    p.add_argument("--gpus", default="0")
    p.add_argument("--workers-per-gpu", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--stagger-sec", type=float, default=1.0)
    p.add_argument("--backend", default="local_rtx5070")
    p.add_argument("--manifest-name", default="RUN_MANIFEST.json")
    args = p.parse_args()

    t0 = time.perf_counter()
    data_root = Path(args.data)
    whiten_dir = Path(args.whiten_dir)
    out_root = Path(args.out)
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    code48 = Path(args.code48)
    code57 = Path(args.code57)
    src_dir = Path(__file__).resolve().parent

    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    folds = [x.strip() for x in args.folds.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    gpus = [x.strip() for x in args.gpus.split(",") if x.strip()]

    jobs = [(fold, arm, seed) for fold in folds for arm in arms for seed in seeds]
    cached = sum(1 for f, a, s in jobs if (runs_dir / f"{f}_{a}_s{s}" / "RESULT.json").is_file() and (runs_dir / f"{f}_{a}_s{s}" / "METRICS.npz").is_file())
    print(f"[EXP-BZ-WHT] total={len(jobs)} cached={cached} pending={len(jobs)-cached} gpus={gpus} wpg={args.workers_per_gpu} backend={args.backend} arms={arms}", flush=True)

    slot_q: queue.Queue = queue.Queue()
    slot_id = 0
    for _ in range(args.workers_per_gpu):
        for g in gpus:
            slot_q.put((slot_id, g))
            slot_id += 1
    max_workers = max(1, slot_id)

    completed = 0
    failed_jobs: list[dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(
                run_one, slot_q, job,
                data_root=data_root, whiten_dir=whiten_dir, runs_dir=runs_dir,
                code48=code48, code57=code57, src_dir=src_dir,
                epochs=args.epochs, batch_size=args.batch_size,
                stagger_sec=args.stagger_sec, backend=args.backend,
            )
            for job in jobs
        ]
        for fut in as_completed(futs):
            tag, ok, msg = fut.result()
            completed += 1
            if not ok:
                failed_jobs.append({"tag": tag, "error": msg})
            print(f"[{completed:3d}/{len(jobs)}] {tag}: {msg}", flush=True)

    manifest = {
        "study": "EXP-BZ-WHT-V22S",
        "backend": args.backend,
        "arms": arms,
        "folds": folds,
        "seeds": seeds,
        "total_jobs": len(jobs),
        "completed_jobs": len(jobs) - len(failed_jobs),
        "failed_jobs": failed_jobs,
        "gpus": gpus,
        "workers_per_gpu": args.workers_per_gpu,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    (out_root / args.manifest_name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[EXP-BZ-WHT] DONE {manifest['completed_jobs']}/{manifest['total_jobs']} failed={len(failed_jobs)} in {manifest['elapsed_sec']:.1f}s", flush=True)
    if failed_jobs:
        sys.exit(1)


if __name__ == "__main__":
    main()

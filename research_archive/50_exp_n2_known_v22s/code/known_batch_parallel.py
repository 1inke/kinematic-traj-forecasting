"""Single-GPU multi-worker parallel runner for EXP-N2-KNOWN (36 jobs: 6 arms x 2 folds x 3 seeds)."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import known_lib as K  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--p47-code", type=Path, required=True)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--workers-per-gpu", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--hours", type=float, default=6.0)
    args = ap.parse_args()

    runs = args.runs.resolve()
    runs.mkdir(parents=True, exist_ok=True)
    p47_code = args.p47_code.resolve()

    all_jobs = [(f, arm, s) for f in K.FOLDS for arm in K.ARMS for s in K.SEEDS]
    pending: deque[tuple[str, str, int]] = deque()
    completed = 0
    for f, arm, s in all_jobs:
        rdir = runs / f"{f}_{arm}_s{s}"
        if (rdir / "RESULT.json").is_file() and (rdir / "INJ.npz").is_file():
            completed += 1
        else:
            pending.append((f, arm, s))

    print(f"[N2-KNOWN] total={len(all_jobs)} cached={completed} pending={len(pending)} workers_per_gpu={args.workers_per_gpu}", flush=True)
    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()] or ["0"]
    slots = [(slot_idx, g) for g in gpu_list for slot_idx in range(args.workers_per_gpu)]

    t0 = time.perf_counter()
    deadline = t0 + args.hours * 3600.0
    lock = threading.Lock()
    failed_jobs: list[dict] = []

    def worker(slot_info: tuple[int, str]) -> None:
        nonlocal completed
        slot_idx, gpu = slot_info
        if slot_idx > 0:
            time.sleep(slot_idx * 3.0)
        while time.perf_counter() < deadline:
            with lock:
                if not pending:
                    return
                f, arm, s = pending.popleft()
            tag = f"{f}_{arm}_s{s}"
            rdir = runs / tag
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                P47_CODE=str(p47_code),
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                PYTHONDONTWRITEBYTECODE="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            )
            cmd = [
                sys.executable, "-u", str(HERE / "train_eval_known.py"),
                "--data", str(args.data),
                "--out", str(rdir),
                "--fold", f,
                "--arm", arm,
                "--seed", str(s),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
            ]
            log_file = runs / f"{tag}.log"
            last_rc = -1
            last_err = None
            for attempt in range(2):
                try:
                    with log_file.open("a", encoding="utf-8") as fh:
                        fh.write(f"\n--- attempt {attempt + 1} gpu={gpu} slot={slot_idx} ---\n")
                        fh.flush()
                        proc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
                        last_rc = proc.returncode
                    if last_rc == 0 and (rdir / "RESULT.json").is_file() and (rdir / "INJ.npz").is_file():
                        last_err = None
                        break
                    last_err = f"returncode={last_rc}"
                except Exception as exc:
                    last_err = repr(exc)
                time.sleep(3.0)
            with lock:
                if last_err is None:
                    completed += 1
                    print(f"[slot={slot_idx} gpu={gpu}] {completed}/{len(all_jobs)} OK: {tag}", flush=True)
                else:
                    failed_jobs.append({"job": tag, "error": last_err})
                    print(f"[slot={slot_idx} gpu={gpu}] ERROR: {tag} -> {last_err}", flush=True)

    if pending:
        with ThreadPoolExecutor(max_workers=len(slots)) as ex:
            list(ex.map(worker, slots))

    if completed == len(all_jobs):
        env_a = dict(os.environ, P47_CODE=str(p47_code), PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [sys.executable, "-u", str(HERE / "analyze_known.py"), "--runs", str(runs), "--out", str(runs.parent / "KNOWN_SUMMARY.json")],
            env=env_a,
            check=True,
        )

    manifest = {
        "total_jobs": len(all_jobs),
        "completed_jobs": completed,
        "failed_jobs": failed_jobs,
        "workers_per_gpu": args.workers_per_gpu,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    (runs.parent / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"N2_KNOWN_BATCH_DONE: {manifest}", flush=True)


if __name__ == "__main__":
    main()

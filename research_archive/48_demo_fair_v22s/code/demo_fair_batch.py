"""Dual-T4 parallel batch scheduler for EXP-DEMO-FAIR."""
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

if sys.platform == "win32":
    _lib_bin = Path(sys.executable).parent / "Library" / "bin"
    if _lib_bin.is_dir():
        os.add_dll_directory(str(_lib_bin))
        os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")

import torch  # noqa: E402

from arms_demo_fair import ALL8_ARMS, MAIN7_ARMS  # noqa: E402

ALL_SEEDS = (42, 43, 44)


def run_single_cli(args, gpu: str, fold: str, arm: str, seed: int, run_dir: Path) -> None:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    script = Path(__file__).with_name("train_eval_demo_fair.py")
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
    if fold == "univ" and arm in ("R_ART", "S_D0", "S_D1"):
        cmd.append("--keep-ckpt")
    subprocess.run(cmd, env=env, check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--folds", required=True)
    p.add_argument("--arms", default="auto")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--workers-per-gpu", type=int, default=1)
    p.add_argument("--hours", type=float, default=11.0)
    args = p.parse_args()

    out_root = Path(args.out)
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    folds = tuple(x.strip() for x in args.folds.split(",") if x.strip())
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())

    jobs: list[tuple[str, str, int]] = []
    for f in folds:
        if args.arms == "auto":
            f_arms = ALL8_ARMS if f in ("univ", "zara02") else MAIN7_ARMS
        else:
            f_arms = tuple(x.strip() for x in args.arms.split(",") if x.strip())
        for a in f_arms:
            for s in seeds:
                jobs.append((f, a, s))

    n_avail = torch.cuda.device_count()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if n_avail > 0:
        gpus = [g for g in gpus if int(g) < n_avail] or ["0"]
    else:
        gpus = ["cpu"]
    workers = [g for g in gpus for _ in range(max(1, args.workers_per_gpu))]

    pending: deque[tuple[str, str, int]] = deque()
    cached = 0
    for f, a, s in jobs:
        rp = runs_dir / f"{f}_{a}_s{s}" / "RESULT.json"
        if rp.is_file():
            d = json.loads(rp.read_bytes())
            if d.get("status") == "PASS":
                cached += 1
                continue
        pending.append((f, a, s))

    print(
        f"DEMO_FAIR_QUEUE folds={folds} total={len(jobs)} cached={cached} pending={len(pending)} workers={workers}",
        flush=True,
    )

    t0 = time.perf_counter()
    deadline = t0 + args.hours * 3600.0
    fail_lock = threading.Lock()
    failures: list[dict] = []

    def _worker(wid: int, gpu: str) -> int:
        cnt = 0
        while pending:
            if time.perf_counter() >= deadline:
                print(f"[w{wid}/g{gpu}] Time budget reached.", flush=True)
                break
            try:
                f, a, s = pending.popleft()
            except IndexError:
                break
            tj = time.perf_counter()
            ok = False
            last_err = ""
            for attempt in (1, 2):
                try:
                    run_single_cli(args, gpu, f, a, s, runs_dir / f"{f}_{a}_s{s}")
                    ok = True
                    break
                except Exception as exc:
                    last_err = repr(exc)
                    print(f"[w{wid}/g{gpu}] RETRY {f} {a} s{s} attempt={attempt} err={last_err}", flush=True)
                    time.sleep(5.0)
            if ok:
                cnt += 1
                print(f"[w{wid}/g{gpu}] DONE {f} {a} s{s} ({time.perf_counter() - tj:.1f}s)", flush=True)
            else:
                with fail_lock:
                    failures.append({"fold": f, "arm": a, "seed": s, "error": last_err})
                print(f"[w{wid}/g{gpu}] FAILED {f} {a} s{s}: {last_err}", flush=True)
        return cnt

    ran = 0
    if pending:
        with ThreadPoolExecutor(max_workers=len(workers)) as ex:
            futs = [ex.submit(_worker, i, g) for i, g in enumerate(workers)]
            for fut in futs:
                ran += fut.result()

    manifest = {
        "folds": list(folds),
        "total_jobs": len(jobs),
        "cached": cached,
        "ran": ran,
        "failed_count": len(failures),
        "failed_jobs": failures,
        "remaining_pending": len(pending),
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    (out_root / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"DEMO_FAIR_DONE manifest={json.dumps(manifest)}", flush=True)


if __name__ == "__main__":
    main()

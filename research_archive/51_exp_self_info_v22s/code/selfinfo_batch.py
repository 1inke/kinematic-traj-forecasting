"""Multi-GPU batch runner for EXP-SELF-INFO (T1 training + embedding dumps, then T1 and T2 analyses).

python -u selfinfo_batch.py --repo <repo>/research_archive --data-root <ETH/UCY untruncated root> --out <out>
       [--stages A,B] [--gpus 0,1] [--skip-t2]
Stage A (30 runs): T1_SELF_K2, T1_SELF_K8 x 5 folds x 3 seeds -> answers T1 and T2a/T2b.
Stage B (45 runs): T1_SELF_K4, T1_BASE_K2, T1_BASE_K8 x 5 folds x 3 seeds -> curve, neighbours, MC-T1b vs Phase 48.
Jobs are skipped when their RESULT.json and DUMP.json exist, so the runner can be restarted after an interruption.
"""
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

import selfinfo_lib as S


def child_env(gpu: str, repo: Path, src: Path) -> dict[str, str]:
    pp = os.pathsep.join([str(repo / "48_demo_fair_v22s" / "code"), str(repo / "49_exp_where_v22s" / "code"), str(src)])
    if os.environ.get("PYTHONPATH"):
        pp += os.pathsep + os.environ["PYTHONPATH"]
    env = dict(os.environ, PYTHONPATH=pp, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if gpu != "cpu":
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", default="A,B")
    ap.add_argument("--arms", default="", help="comma-separated arm override, e.g. T1_BASE_K2,T1_BASE_K8")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--skip-t2", action="store_true", help="run the CPU probe analysis later / elsewhere")
    ap.add_argument("--skip-t1-analysis", action="store_true", help="skip analyze_selfinfo_t1.py (for partial splits)")
    args = ap.parse_args()
    import torch

    repo, src, out = args.repo.resolve(), Path(__file__).resolve().parent, args.out.resolve()
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    n_gpu = torch.cuda.device_count()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    gpus = [g for g in gpus if n_gpu and int(g) < n_gpu] or (["0"] if n_gpu else ["cpu"])
    stages = [s.strip().upper() for s in args.stages.split(",") if s.strip()]
    if args.arms.strip():
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    else:
        arms = (list(S.T1_STAGE_A) if "A" in stages else []) + (list(S.T1_STAGE_B) if "B" in stages else [])

    jobs = [{"fold": f, "arm": a, "seed": s, "out": runs / f"{f}_{a}_s{s}"} for a in arms for f in S.FOLDS for s in S.SEEDS]
    pending = deque(j for j in jobs if not ((j["out"] / "RESULT.json").is_file() and (j["out"] / "DUMP.json").is_file()))
    done = len(jobs) - len(pending)
    t0 = time.perf_counter()
    deadline = t0 + args.hours * 3600.0
    lock = threading.Lock()
    failed: list[dict] = []

    def worker(slot_info: tuple[int, str]) -> None:
        nonlocal done
        slot_idx, gpu = slot_info
        if slot_idx > 0:
            time.sleep(slot_idx * 2.5)
        while time.perf_counter() < deadline:
            with lock:
                if not pending:
                    return
                job = pending.popleft()
            tag = f"{job['fold']}_{job['arm']}_s{job['seed']}"
            cmd = [sys.executable, "-u", str(src / "train_eval_selfinfo.py"), "--data", str(args.data_root),
                   "--out", str(job["out"]), "--fold", job["fold"], "--arm", job["arm"], "--seed", str(job["seed"]),
                   "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                   "--device", "cpu" if gpu == "cpu" else "cuda"]
            err = None
            for attempt in range(2):
                try:
                    subprocess.run(cmd, cwd=str(src), env=child_env(gpu, repo, src), check=True)
                    err = None
                    break
                except Exception as exc:  # retried once (transient CUDA / IO errors)
                    err = exc
                    print(f"[slot={slot_idx} gpu={gpu}] WARN attempt {attempt + 1} failed for {tag}: {exc!r}", flush=True)
                    time.sleep(2.0)
            with lock:
                if err is None:
                    done += 1
                    print(f"[slot={slot_idx} gpu={gpu}] {done}/{len(jobs)} done: {tag}", flush=True)
                else:
                    failed.append({"job": tag, "error": repr(err)})

    if pending:
        slots = [(idx, g) for g in gpus for idx in range(args.workers_per_gpu)]
        with ThreadPoolExecutor(max_workers=len(slots)) as ex:
            list(ex.map(worker, slots))

    env0 = child_env(gpus[0], repo, src)
    t1_out = out / "SELFINFO_T1_SUMMARY.json"
    if not args.skip_t1_analysis:
        subprocess.run([sys.executable, "-u", str(src / "analyze_selfinfo_t1.py"), "--runs", str(runs), "--repo", str(repo),
                        "--out", str(t1_out)], cwd=str(src), env=env0, check=True)
    if not args.skip_t2:
        subprocess.run([sys.executable, "-u", str(src / "probe_selfinfo_t2.py"), "--runs", str(runs),
                        "--out", str(out / "SELFINFO_T2_SUMMARY.json"), "--t1", str(t1_out)],
                       cwd=str(src), env=env0, check=True)
    manifest = {"stages": stages, "arms": arms, "total_jobs": len(jobs), "completed_jobs": done, "failed_jobs": failed,
                "gpus": gpus, "workers_per_gpu": args.workers_per_gpu, "elapsed_sec": float(time.perf_counter() - t0)}
    (out / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"SELFINFO_BATCH_DONE: {manifest}", flush=True)


if __name__ == "__main__":
    main()

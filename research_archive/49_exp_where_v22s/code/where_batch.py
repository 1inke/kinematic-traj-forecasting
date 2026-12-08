"""Dual-T4 parallel batch runner for EXP-WHERE (P0 MC0/E5/E4/E2a + strata + E1[24] + E2b[9] + E3[36])."""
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

SEEDS = (42, 43, 44)
E1_FOLDS = ("univ", "zara01")
E1_ARMS = ("E1_SELF", "E1_BASE", "E1_CV", "E1_GT")
E2B_ARMS = ("R_ART", "S_D0", "S_D1")
E3_FOLDS = ("eth", "zara01")
E3_ARMS = ("E3_L_anc", "E3_F1_sl1", "E3_F2_ade", "E3_F3_anneal", "E3_F4_cls", "E3_L_v2b")


def _child_env(gpu: str, code48: Path, src_dir: Path) -> dict[str, str]:
    pp = f"{code48}{os.pathsep}{src_dir}"
    if os.environ.get("PYTHONPATH"):
        pp = pp + os.pathsep + os.environ["PYTHONPATH"]
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPATH=pp,
    )


def run_p0_and_strata(args, src_dir: Path, out_root: Path, gpus: list[str]) -> None:
    zero_dir = out_root / "where_zero"
    code48 = args.repo / "48_demo_fair_v22s" / "code"
    env0 = _child_env(gpus[0], code48, src_dir)

    if not (zero_dir / "WHERE_ZERO_LOG.json").is_file():
        print("[EXP-WHERE] Running P0 zero-training (MC0 + E5 + E4 + E2a)...", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", str(src_dir / "run_where_zero.py"),
                "--repo", str(args.repo),
                "--data-root", str(args.data_root),
                "--ckpt47", str(args.ckpt47),
                "--ckpt48", str(args.ckpt48),
                "--out", str(zero_dir),
                "--device", "cuda" if gpus[0] != "cpu" else "cpu",
            ],
            env=env0,
            check=True,
        )
    if not (zero_dir / "WHERE_ZERO_SUMMARY.json").is_file():
        subprocess.run(
            [sys.executable, "-u", str(src_dir / "analyze_where_zero.py"), str(zero_dir)],
            env=env0,
            check=True,
        )

    zlog = json.loads((zero_dir / "WHERE_ZERO_LOG.json").read_text(encoding="utf-8"))
    mc0 = zlog.get("MC0", {})
    mc0_fails = [k for k, v in mc0.items() if isinstance(v, dict) and "pass" in v and not v["pass"]]
    print(f"[EXP-WHERE] MC0 check completed: total={len(mc0)} fails={mc0_fails}", flush=True)
    if mc0_fails:
        raise RuntimeError(f"MC0 failed on: {mc0_fails}")

    for fold in ("zara01", "zara02", "eth"):
        sdir = out_root / f"strata_{fold}"
        if (sdir / "E5_WINDOWS.npz").is_file():
            continue
        print(f"[EXP-WHERE] Computing strata for {fold}...", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", str(src_dir / "run_where_zero.py"),
                "--repo", str(args.repo),
                "--data-root", str(args.data_root),
                "--fold", fold,
                "--ckpt47", "none",
                "--ckpt48", "none",
                "--out", str(sdir),
                "--parts", "e5",
                "--device", "cuda" if gpus[0] != "cpu" else "cpu",
            ],
            env=env0,
            check=True,
        )


def build_train_jobs(out_root: Path) -> list[dict]:
    jobs: list[dict] = []
    # E1: 24 runs
    for fold in E1_FOLDS:
        for arm in E1_ARMS:
            for s in SEEDS:
                rdir = out_root / "runs" / "E1" / f"{fold}_{arm}_s{s}"
                jobs.append({"group": "E1", "fold": fold, "arm": arm, "seed": s, "out": rdir, "subsample": 0})
    # E2b: 9 runs
    for arm in E2B_ARMS:
        for s in SEEDS:
            rdir = out_root / "runs" / "E2b" / f"zara02sub_{arm}_s{s}"
            jobs.append({"group": "E2b", "fold": "zara02", "arm": arm, "seed": s, "out": rdir, "subsample": 9874})
    # E3: 36 runs
    for fold in E3_FOLDS:
        for arm in E3_ARMS:
            for s in SEEDS:
                rdir = out_root / "runs" / "E3" / f"{fold}_{arm}_s{s}"
                jobs.append({"group": "E3", "fold": fold, "arm": arm, "seed": s, "out": rdir, "subsample": 0})
    return jobs


def run_single_train(args, job: dict, gpu: str, src_dir: Path) -> None:
    code48 = args.repo / "48_demo_fair_v22s" / "code"
    env = _child_env(gpu, code48, src_dir)
    cmd = [
        sys.executable, "-u", str(src_dir / "train_eval_where.py"),
        "--data", str(args.data_root),
        "--out", str(job["out"]),
        "--fold", job["fold"],
        "--arm", job["arm"],
        "--seed", str(job["seed"]),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
    ]
    if job["subsample"] > 0:
        cmd.extend(["--subsample-targets", str(job["subsample"]), "--subsample-seed", "0"])
    subprocess.run(cmd, cwd=str(src_dir), env=env, check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--ckpt47", required=True)
    p.add_argument("--ckpt48", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--workers-per-gpu", type=int, default=1)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hours", type=float, default=11.0)
    args = p.parse_args()

    args.repo = args.repo.resolve()
    src_dir = Path(__file__).resolve().parent
    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    n_avail = torch.cuda.device_count()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if n_avail > 0:
        gpus = [g for g in gpus if int(g) < n_avail] or ["0"]
    else:
        gpus = ["cpu"]

    t0 = time.perf_counter()
    run_p0_and_strata(args, src_dir, out_root, gpus)

    jobs = build_train_jobs(out_root)
    pending: deque[dict] = deque()
    completed = 0
    for j in jobs:
        if (j["out"] / "RESULT.json").is_file():
            completed += 1
        else:
            pending.append(j)

    deadline = t0 + args.hours * 3600.0
    lock = threading.Lock()
    failed_jobs: list[dict] = []

    def worker(gpu: str) -> None:
        nonlocal completed
        while time.perf_counter() < deadline:
            with lock:
                if not pending:
                    return
                job = pending.popleft()
            tag = f"{job['group']}/{job['fold']}_{job['arm']}_s{job['seed']}"
            last_err = None
            ok = False
            for attempt in range(2):
                try:
                    run_single_train(args, job, gpu, src_dir)
                    ok = True
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"[gpu={gpu}] WARN attempt {attempt + 1} failed for {tag}: {exc!r}", flush=True)
                    time.sleep(2.0)
            with lock:
                if ok:
                    completed += 1
                    print(f"[gpu={gpu}] {completed}/{len(jobs)} done: {tag}", flush=True)
                else:
                    failed_jobs.append({"job": tag, "error": repr(last_err)})
                    print(f"[gpu={gpu}] ERROR permanently failed {tag}: {last_err!r}", flush=True)

    if pending:
        slots = [g for g in gpus for _ in range(args.workers_per_gpu)]
        with ThreadPoolExecutor(max_workers=len(slots)) as ex:
            list(ex.map(worker, slots))

    # Run training analysis
    code48 = args.repo / "48_demo_fair_v22s" / "code"
    env0 = _child_env(gpus[0], code48, src_dir)
    if completed == len(jobs):
        print("[EXP-WHERE] Running analyze_where_train.py...", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", str(src_dir / "analyze_where_train.py"),
                "--repo", str(args.repo),
                "--runs", str(out_root / "runs"),
                "--out", str(out_root / "WHERE_TRAIN_SUMMARY.json"),
                "--strata", f"univ={out_root / 'where_zero' / 'E5_WINDOWS.npz'}",
                "--strata", f"zara01={out_root / 'strata_zara01' / 'E5_WINDOWS.npz'}",
                "--strata", f"zara02={out_root / 'strata_zara02' / 'E5_WINDOWS.npz'}",
                "--strata", f"eth={out_root / 'strata_eth' / 'E5_WINDOWS.npz'}",
            ],
            env=env0,
            check=True,
        )

    manifest = {
        "total_train_jobs": len(jobs),
        "completed_train_jobs": completed,
        "failed_jobs": failed_jobs,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    (out_root / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"WHERE_BATCH_DONE: {manifest}", flush=True)


if __name__ == "__main__":
    main()

"""Run all 36 EXP-N2-KNOWN jobs (6 arms x 2 folds x 3 seeds), then the analysis. Finished runs are skipped.

Usage: python -I run_known_batch.py --data <labels_root> --runs <runs_dir> [--gpus 0,1] [--epochs 40]
With --gpus 0,1 two jobs run at a time, one per GPU.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import queue
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import known_lib as K  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--keep-ckpt-univ", action="store_true", help="keep EMA checkpoints of univ runs")
    a = ap.parse_args()
    runs = Path(a.runs)
    jobs = [(f, arm, s) for f in K.FOLDS for arm in K.ARMS for s in K.SEEDS
            if not (runs / f"{f}_{arm}_s{s}" / "RESULT.json").is_file()]
    print(f"{len(jobs)} jobs to run")
    gpus: queue.Queue = queue.Queue()
    for g in a.gpus.split(","):
        gpus.put(g)

    def work(job):
        f, arm, s = job
        g = gpus.get()
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
            cmd = [sys.executable, "-I", str(HERE / "train_eval_known.py"), "--data", a.data, "--out",
                   str(runs / f"{f}_{arm}_s{s}"), "--fold", f, "--arm", arm, "--seed", str(s), "--epochs", str(a.epochs)]
            if a.keep_ckpt_univ and f == "univ":
                cmd.append("--keep-ckpt")
            log = runs / f"{f}_{arm}_s{s}.log"
            runs.mkdir(parents=True, exist_ok=True)
            with open(log, "w") as fh:
                rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
            print(f"{'OK ' if rc == 0 else 'ERR'} {f} {arm} s{s} (gpu {g})", flush=True)
            return rc
        finally:
            gpus.put(g)

    with ThreadPoolExecutor(max_workers=len(a.gpus.split(","))) as ex:
        rcs = list(ex.map(work, jobs))
    if any(rcs):
        print("some jobs failed; see the .log files")
    subprocess.run([sys.executable, "-I", str(HERE / "analyze_known.py"), "--runs", str(runs), "--out",
                    str(runs / "KNOWN_SUMMARY.json")], check=False)


if __name__ == "__main__":
    main()

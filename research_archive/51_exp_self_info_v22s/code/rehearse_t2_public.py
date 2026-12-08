"""Rehearsal of the raw-feature half of T2 on the public SGAN ETH/UCY split (no model needed).

The SGAN test files yield exactly the pipeline's test windows (counts checked against Phase 48 test_targets), so the
raw contrasts R8/R4 vs R2 computed here are those the formal T2 run will recompute. Thresholds were fixed in
selfinfo_lib before this script was first run.

Usage: python rehearse_t2_public.py <sgan_datasets_root> <out.json>
"""
from __future__ import annotations

from collections import defaultdict
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import selfinfo_lib as S  # noqa: E402
from probe_selfinfo_t2 import analyze_fold, base_arrays, decide  # noqa: E402

SGAN_DIR = {"eth": "eth", "hotel": "hotel", "univ": "univ", "zara01": "zara1", "zara02": "zara2"}
PIPELINE_TEST_TARGETS = {"eth": 364, "hotel": 1197, "univ": 24334, "zara01": 2356, "zara02": 5910}


def windows_from_files(files: list[Path]) -> dict:
    past, fut, keys, tracks = [], [], [], []
    for f in files:
        a = np.loadtxt(f)
        frames = np.unique(a[:, 0])
        fidx = {fr: i for i, fr in enumerate(frames)}
        step = np.median(np.diff(frames))
        by = defaultdict(dict)
        for fr, pid, x, y in a:
            by[int(pid)][fidx[fr]] = (x, y)
        for pid, d in by.items():
            present = set(d)
            for i in sorted(d):
                idx = range(i, i + S.FULL_OBS + S.PRED)
                if not all(j in present for j in idx):
                    continue
                fr = frames[list(idx)]
                if not np.allclose(np.diff(fr), step):  # same contiguity rule as the raw-frame loader
                    continue
                xy = np.array([d[j] for j in idx], dtype=np.float64)
                past.append(xy[: S.FULL_OBS])
                fut.append(xy[S.FULL_OBS:])
                keys.append(f"{f.stem}|{fr[S.FULL_OBS - 1]:.0f}|{pid}")
                tracks.append(f"{f.stem}|{pid}")
    order = np.argsort(np.array(keys))
    return {"past": np.array(past)[order], "future": np.array(fut)[order], "keys": np.array(keys)[order],
            "tracks": np.array(tracks)[order]}


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    torch.set_num_threads(4)
    res = {"folds": {}, "window_counts": {}}
    for fold, sd in SGAN_DIR.items():
        t0 = time.perf_counter()
        test = windows_from_files(sorted((root / sd / "test").glob("*.txt")))
        val = windows_from_files(sorted((root / sd / "val").glob("*.txt")))
        res["window_counts"][fold] = {"test": int(len(test["keys"])), "pipeline_test_targets": PIPELINE_TEST_TARGETS[fold],
                                      "match": int(len(test["keys"])) == PIPELINE_TEST_TARGETS[fold], "val": int(len(val["keys"]))}
        print(f"[{fold}] test {len(test['keys'])} (pipeline {PIPELINE_TEST_TARGETS[fold]}), val {len(val['keys'])}", flush=True)
        res["folds"][fold] = analyze_fold(base_arrays(test), {}, base_arrays(val), None, quick=False)
        res["folds"][fold]["seconds"] = float(time.perf_counter() - t0)
    res["decisions"] = decide(res["folds"])
    out.write_text(json.dumps(res, indent=2, default=float) + "\n")
    print(json.dumps(res["decisions"], indent=1, default=float))


if __name__ == "__main__":
    main()

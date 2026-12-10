"""Smoke test for o9pre_ceiling.py on synthetic Phase-55-shaped runs (no data, no model).

    python test_o9pre_smoke.py --code56 <research_archive/56_exp_bzdiag_v22s/code>

Checks: (i) the ceiling never exceeds the base (min can only lower the error); (ii) a planted case where
every window stands still gives a large zero-mode gain; (iii) the decision field is one of GO/REDUCED/STOP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code56", required=True)
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), a.code56]
    import diag_bzsel_groups as DG
    import test_diag_smoke as TS
    import o9pre_ceiling as O

    rng = np.random.default_rng(1)
    tmp = Path(tempfile.mkdtemp(prefix="o9pre_smoke_"))
    runs, tables = tmp / "runs", {}
    for fold in DG.FOLDS:
        P, Y, keys, tracks, recs = TS.synth_fold(fold, rng)
        if fold == "zara02":                                  # planted: everybody stands still in zara02
            P[:] = P[:, -1:]; Y[:] = P[:, -1:][:, :1].repeat(12, 1)
        tables[fold] = {k: (P[i], Y[i]) for i, k in enumerate(keys)}
        f = DG.window_features(tables[fold], keys)
        M = len(keys)
        for arm in DG.ARMS:
            for seed in DG.SEEDS:
                e = 0.25 + 0.15 * np.minimum(f["e_cv"], 3.0) * (1 + 0.02 * rng.standard_normal(M))
                outd = {"window_keys": keys, "tracks": tracks, "recordings": recs, "speed_group": f["group_re"],
                        "hard": np.zeros(M, bool), "fast": np.zeros(M, bool), "crowded": np.zeros(M, bool),
                        "minFDE": e, "minADE": 0.5 * e, "early_ADE": 0.2 * e, "mid_ADE": 0.45 * e, "late_ADE": 0.8 * e,
                        "J_cov": np.zeros(M), "endpoint_spread_m": np.ones(M), "jerk_p95": np.ones(M)}
                d = runs / f"{fold}_{arm}_s{seed}"
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / "METRICS.npz", **outd)
                (d / "RESULT.json").write_text(json.dumps({"status": "PASS", "test_summary": {"minFDE": float(e.mean())}}))
    res = O.run(runs, tmp, tmp / "out", tmp, Path(a.code56), reconstruct_fn=lambda fo: tables[fo])
    never_worse = all(res["per_fold"][f][b][s]["ceil_minFDE"] <= res["per_fold"][f][b]["base_minFDE"] + 1e-12
                      for f in O.FOLDS for b in O.BASES for s in O.SETS)
    zero_gain = res["per_fold"]["zara02"]["C1_inc"]["zero"]["gain_pct"]
    checks = {"ceiling_never_worse": never_worse, "planted_standers_zero_gain_gt_50pct": zero_gain > 50,
              "decision_valid": res["decision"] in ("GO", "REDUCED", "STOP")}
    for k, v in checks.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    print("ALL_PASS" if all(checks.values()) else "SOME_FAIL", f"zara02 zero-mode gain {zero_gain:.1f}%")


if __name__ == "__main__":
    main()

"""Smoke test of train_eval_where.py (E1 / E2b / E3 arms) on synthetic label files, CPU, 2 epochs.

Usage: python -I test_where_train_smoke.py <repo>/research_archive <tmp_dir>
Checks wiring only (numbers are meaningless): every arm trains and evaluates, E1 arms have equal parameter counts,
E1_CV/E1_GT write the feature-zero ablation, E3_L_v2b reproduces R_ART, --subsample-targets shrinks the training set.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ARCH = Path(sys.argv[1]).resolve()
TMP = Path(sys.argv[2]).resolve()
HERE = Path(__file__).resolve().parent
CODE48 = ARCH / "48_demo_fair_v22s" / "code"


def write_rec(path: Path, n_ped: int, n_frames: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    start, vel = rng.uniform(0, 15, (n_ped, 2)), rng.uniform(-0.5, 0.5, (n_ped, 2))
    rows = []
    for t in range(n_frames):
        for pid in range(n_ped):
            xy = start[pid] + vel[pid] * t + rng.normal(0, 0.02, 2)
            r = ["0"] * 16
            r[0], r[1], r[13], r[15] = str(t), str(pid), f"{xy[0]:.4f}", f"{xy[1]:.4f}"
            rows.append(" ".join(r))
    path.write_text("\n".join(rows) + "\n")


fold = TMP / "labels" / "univ"
fold.mkdir(parents=True, exist_ok=True)
write_rec(fold / "students001.txt", 20, 40, 0)          # test recording of the univ fold
write_rec(fold / "crowds_zara01_train.txt", 25, 60, 1)  # train
write_rec(fold / "crowds_zara01_val.txt", 20, 40, 2)    # val

env = dict(os.environ, PYTHONPATH=f"{CODE48}{os.pathsep}{HERE}")
arms = ["E1_SELF", "E1_BASE", "E1_CV", "E1_GT", "E3_L_anc", "E3_F1_sl1", "E3_L_v2b", "R_ART"]
res = {}
for arm in arms:
    out = TMP / "runs" / f"univ_{arm}_s42"
    subprocess.run([sys.executable, str(HERE / "train_eval_where.py"), "--data", str(TMP / "labels"), "--out", str(out),
                    "--fold", "univ", "--arm", arm, "--seed", "42", "--epochs", "2", "--batch-size", "8", "--device", "cpu"],
                   check=True, env=env, cwd=str(TMP))
    res[arm] = json.loads((out / "RESULT.json").read_text())
out = TMP / "runs" / "univ_R_ART_sub_s42"
subprocess.run([sys.executable, str(HERE / "train_eval_where.py"), "--data", str(TMP / "labels"), "--out", str(out),
                "--fold", "univ", "--arm", "R_ART", "--seed", "42", "--epochs", "2", "--batch-size", "8", "--device", "cpu",
                "--subsample-targets", "200"], check=True, env=env, cwd=str(TMP))
sub = json.loads((out / "RESULT.json").read_text())

e1p = {a: res[a]["parameters"] for a in arms[:4]}
d_v2b = abs(res["E3_L_v2b"]["test_summary"]["minFDE"] - res["R_ART"]["test_summary"]["minFDE"])
checks = {
    "all_arms_pass": all(r["status"] == "PASS" for r in res.values()),
    "e1_equal_params_120724": set(e1p.values()) == {120724},
    "e1_feat_zero_written_for_cv_gt": all(res[a]["e1_feat_zero_summary"] is not None for a in ("E1_CV", "E1_GT"))
    and all(res[a]["e1_feat_zero_summary"] is None for a in ("E1_SELF", "E1_BASE")),
    "e1_self_zero_neighbours": res["E1_SELF"]["test_summary"]["zero_nb_rate"] == 1.0,
    "e3_params_equal_r_art": res["E3_L_anc"]["parameters"] == res["R_ART"]["parameters"] == 110100,
    "e3_l_v2b_reproduces_r_art": d_v2b < 1e-3 * res["R_ART"]["test_summary"]["minFDE"],
    "e3_l_anc_differs_from_r_art": res["E3_L_anc"]["test_summary"]["minFDE"] != res["R_ART"]["test_summary"]["minFDE"],
    "subsample_shrinks_train": sub["train_targets"] < res["R_ART"]["train_targets"] and sub["subsample"]["total_targets"] >= 200,
}
info = {"e1_params": e1p, "E3_L_v2b_minus_R_ART_minFDE": d_v2b, "train_targets_full": res["R_ART"]["train_targets"],
        "train_targets_sub": sub["train_targets"], "test_targets": res["R_ART"]["test_targets"],
        "minFDE": {a: r["test_summary"]["minFDE"] for a, r in res.items()},
        "E1_GT_feat_zero_minFDE": res["E1_GT"]["e1_feat_zero_summary"]["minFDE"]}
print(json.dumps({"checks": checks, "info": info}, indent=1))
(HERE / "WHERE_TRAIN_SMOKE.json").write_text(json.dumps({"checks": checks, "info": info}, indent=2) + "\n")
print("TRAIN_SMOKE_PASS" if all(checks.values()) else "TRAIN_SMOKE_FAIL")

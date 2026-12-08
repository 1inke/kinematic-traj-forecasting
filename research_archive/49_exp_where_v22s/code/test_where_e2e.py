"""End-to-end dry run of run_where_zero.py + analyze_where_zero.py on synthetic label files and random-init checkpoints.

Usage: python -I test_where_e2e.py <repo>/research_archive <tmp_dir>
Checks only that the glue runs and outputs have the expected structure (numbers are meaningless).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ARCH = Path(sys.argv[1]).resolve()
TMP = Path(sys.argv[2]).resolve()
HERE = Path(__file__).resolve().parent
for p in (HERE, ARCH / "47_n2_paid_gate_v22s" / "code", ARCH / "48_demo_fair_v22s" / "code"):
    sys.path.insert(0, str(p))
import torch  # noqa: E402

# synthetic labels (16 columns; col0 frame, col1 ped, col13 x, col15 y)
rng = np.random.default_rng(0)
lab = TMP / "labels" / "univ"
lab.mkdir(parents=True, exist_ok=True)
rows = []
start, vel = rng.uniform(0, 15, (35, 2)), rng.uniform(-0.5, 0.5, (35, 2))
for t in range(40):
    for pid in range(35):
        xy = start[pid] + vel[pid] * t + rng.normal(0, 0.02, 2)
        r = ["0"] * 16
        r[0], r[1], r[13], r[15] = str(t), str(pid), f"{xy[0]:.4f}", f"{xy[1]:.4f}"
        rows.append(" ".join(r))
(lab / "students001.txt").write_text("\n".join(rows) + "\n")

from train_eval_n2 import build_model_and_spec as b47  # noqa: E402
from train_eval_demo_fair import build_model_and_spec as b48  # noqa: E402
for arm in ("B0_A0", "B1_full", "N2_0", "N2_star"):
    for s in (42, 43, 44):
        m, _ = b47(arm, "cpu", s, lam_star=0.003)
        p = TMP / "ck47" / f"univ_{arm}_s{s}" / "ckpt_latest.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"ema": m.state_dict()}, p)
for arm in ("R_ART", "S_D0", "S_D1"):
    for s in (42, 43, 44):
        m, _ = b48(arm, "cpu", s)
        p = TMP / "ck48" / f"univ_{arm}_s{s}" / "ckpt_latest.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"ema": m.state_dict()}, p)

out = TMP / "WHERE_ZERO"
cmd = [sys.executable, "-I", str(HERE / "run_where_zero.py"), "--repo", str(ARCH), "--data-root", str(TMP / "labels"),
       "--ckpt47", str(TMP / "ck47" / "univ_{arm}_s{seed}" / "ckpt_latest.pt"),
       "--ckpt48", str(TMP / "ck48" / "univ_{arm}_s{seed}" / "ckpt_latest.pt"),
       "--out", str(out), "--device", "cpu", "--max-scenes", "3"]
subprocess.run(cmd, check=True)
subprocess.run([sys.executable, "-I", str(HERE / "analyze_where_zero.py"), str(out)], check=True)
summ = json.loads((out / "WHERE_ZERO_SUMMARY.json").read_text())
log = json.loads((out / "WHERE_ZERO_LOG.json").read_text())
checks = {
    "models_loaded_27": len(log["models"]) == 4 * 3 + 2 * 3 + 3 * 3,
    "e4_runs_6": len(summ["E4"]["per_run"]) == 6,
    "e4_stability_pairs": len(summ["E4"]["label_stability_dminFDE"]) == 6,
    "e5_strata_present": "threat" in summ["E5"]["strata_table"],
    "e2a_two_arms": set(summ["E2a"]) == {"S_D0", "S_D1"},
}
print(json.dumps(checks, indent=1))
(HERE / "WHERE_E2E_TEST.json").write_text(json.dumps({"checks": checks, "models": log["models"], "n_scenes": log["n_scenes"],
                                                      "n_targets": log["n_targets"]}, indent=2) + "\n")
print("E2E_PASS" if all(checks.values()) else "E2E_FAIL")

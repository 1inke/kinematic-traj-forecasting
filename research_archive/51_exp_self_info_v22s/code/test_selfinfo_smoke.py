"""End-to-end smoke test on synthetic label files (CPU, 2 epochs): training runner, embedding dump, T1 and T2 analyses.

Usage: python -I test_selfinfo_smoke.py <repo>/research_archive <tmp_dir>
Checks wiring only; the numbers are meaningless.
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
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ARCH / "48_demo_fair_v22s" / "code"),
                                                  str(ARCH / "49_exp_where_v22s" / "code"), str(HERE)]),
           OMP_NUM_THREADS="2")


def write_rec(path: Path, n_ped: int, n_frames: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    start, vel = rng.uniform(0, 15, (n_ped, 2)), rng.uniform(-0.4, 0.4, (n_ped, 2))
    acc = rng.normal(0, 0.01, (n_ped, 2))
    rows = []
    for t in range(n_frames):
        for pid in range(n_ped):
            xy = start[pid] + vel[pid] * t + 0.5 * acc[pid] * t * t + rng.normal(0, 0.02, 2)
            r = ["0"] * 16
            r[0], r[1], r[13], r[15] = str(t), str(pid), f"{xy[0]:.4f}", f"{xy[1]:.4f}"
            rows.append(" ".join(r))
    path.write_text("\n".join(rows) + "\n")


TEST_STEM = {"hotel": "biwi_hotel", "univ": "students001", "zara01": "crowds_zara01", "zara02": "crowds_zara02"}
for i, (fold, stem) in enumerate(TEST_STEM.items()):
    d = TMP / "labels" / fold
    d.mkdir(parents=True, exist_ok=True)
    write_rec(d / f"{stem}.txt", 12, 36, 10 * i)
    write_rec(d / "other_scene_train.txt", 14, 50, 10 * i + 1)
    write_rec(d / "other_scene_val.txt", 12, 36, 10 * i + 2)

runs = TMP / "runs"
jobs = [(f, a, s) for f in TEST_STEM for a in ("T1_SELF_K2", "T1_SELF_K8") for s in (42, 43, 44)]
jobs += [("univ", a, s) for a in ("T1_BASE_K2", "T1_BASE_K8") for s in (42, 43, 44)] + [("univ", "T1_SELF_K4", 42)]
for f, a, s in jobs:
    out = runs / f"{f}_{a}_s{s}"
    subprocess.run([sys.executable, str(HERE / "train_eval_selfinfo.py"), "--data", str(TMP / "labels"), "--out", str(out),
                    "--fold", f, "--arm", a, "--seed", str(s), "--epochs", "2", "--batch-size", "8", "--device", "cpu"],
                   check=True, env=ENV, cwd=str(TMP))
subprocess.run([sys.executable, str(HERE / "analyze_selfinfo_t1.py"), "--runs", str(runs), "--out", str(TMP / "T1.json")],
               check=True, env=ENV, cwd=str(TMP))
subprocess.run([sys.executable, str(HERE / "probe_selfinfo_t2.py"), "--runs", str(runs), "--out", str(TMP / "T2.json"),
                "--t1", str(TMP / "T1.json"), "--folds", "univ,hotel", "--quick"], check=True, env=ENV, cwd=str(TMP))

t1 = json.loads((TMP / "T1.json").read_text())
t2 = json.loads((TMP / "T2.json").read_text())
res = {f"{f}_{a}_s{s}": json.loads((runs / f"{f}_{a}_s{s}" / "RESULT.json").read_text()) for f, a, s in jobs}
dumps = {f"{f}_{a}_s{s}": json.loads((runs / f"{f}_{a}_s{s}" / "DUMP.json").read_text()) for f, a, s in jobs}
mc = t1["manipulation_checks"]
prim = t1["contrasts"]["T1_SELF_K8_over_T1_SELF_K2|minFDE"]
checks = {
    "all_runs_pass": all(r["status"] == "PASS" for r in res.values()),
    "no_checkpoint_left": not any((runs / k / "ckpt_latest.pt").exists() for k in res),
    "emb_files_written": all((runs / k / "EMB_test.npz").is_file() and (runs / k / "EMB_val.npz").is_file() for k in res),
    "mc_t1a_all_pass": all(v for v in mc["T1a_truncation_invariance"].values()) and len(mc["T1a_truncation_invariance"]) == len(jobs),
    "mc_t1c_same_windows": all(v["pass"] for v in mc["T1c_same_windows"].values() if v["test_targets"]),
    "mc_t1d_parameters": mc["T1d_pass"],
    "obs_len_recorded": all(r["enc_cfg"]["obs_len"] == int(k.split("_K")[1].split("_")[0]) for k, r in res.items()),
    "self_arms_admit_nobody": all(r["test_summary"]["zero_nb_rate"] == 1.0 for k, r in res.items() if "SELF" in k),
    "base_k2_stats_count_k_frames": all(0.0 <= r["test_summary"]["zero_nb_rate"] <= 1.0 for k, r in res.items() if "BASE_K2" in k),
    "macro4_computed": prim["macro_primary4"] is not None and prim["macro_primary4"]["n_seed_pairs"] == 9,
    "t1_decision_present": t1["T1_decision"]["decision"] in ("INFORMATIVE", "NULL", "PARTIAL", "HARMFUL"),
    "t2_frame_check_pass": all(v["pass"] for v in t2["mc_t2a_frame"].values()),
    "t2_contrasts_present": "E_SELF8+R8_over_E_SELF8" in t2["folds"]["univ"]["P_A"]["end|mlp"]["contrasts"]
    and "E_BASE8+R8_over_E_BASE8" in t2["folds"]["univ"]["P_A"]["end|mlp"]["contrasts"]
    and "E_SELF2_over_R2" in t2["folds"]["univ"]["P_A"]["end|mlp"]["contrasts"],
    "t2_protocol_b_present": "E_SELF8+R8_over_E_SELF8" in t2["folds"]["univ"]["P_B"]["end|mlp"]["contrasts"],
    "combined_reading_present": "combined" in t2,
}
info = {"params": {a: res[f"univ_{a}_s42"]["parameters"] for a in ("T1_SELF_K2", "T1_SELF_K4", "T1_SELF_K8", "T1_BASE_K2", "T1_BASE_K8")},
        "test_targets": {f: res[f"{f}_T1_SELF_K8_s42"]["test_targets"] for f in TEST_STEM},
        "base_k2_zero_nb_rate": res["univ_T1_BASE_K2_s42"]["test_summary"]["zero_nb_rate"],
        "t1_decision": t1["T1_decision"]["decision"], "t2_decisions": t2["decisions"]}
print(json.dumps({"checks": checks, "info": info}, indent=1, default=float))
(HERE / "SELFINFO_SMOKE.json").write_text(json.dumps({"checks": checks, "info": info}, indent=2, default=float) + "\n")
print("SMOKE_PASS" if all(checks.values()) else "SMOKE_FAIL")
sys.exit(0 if all(checks.values()) else 1)

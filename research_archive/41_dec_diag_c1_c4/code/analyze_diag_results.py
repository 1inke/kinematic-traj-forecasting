"""Analyze completed C1, C3, C4 Kaggle results alongside Phase 40 npz baselines and C2 local audit."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_colab_out = ROOT / "outputs" / "colab_diag" / "dec_diag_results"
K_OUT = _colab_out if _colab_out.is_dir() else (ROOT / "outputs" / "kaggle_diag" / "dec_diag_results")
P40_NPZ = ROOT / "phase40_assets" / "npz"
SRC = ROOT / "source"
sys.path.insert(0, str(SRC))

from metrics_v21 import paired_gain_stats  # noqa: E402

SEEDS = (42, 43, 44)


def load_npz_dir(base_dir: Path, run_prefix: str) -> tuple[list[dict], list[dict[str, np.ndarray]]]:
    res_l, arr_l = [], []
    for s in SEEDS:
        rdir = base_dir / "runs" / f"{run_prefix}_s{s}"
        res = json.loads((rdir / "RESULT.json").read_bytes())
        mp = rdir / "METRICS.npz"
        assert res["status"] == "PASS" and sha256(mp.read_bytes()).hexdigest() == res["metrics_sha256"], rdir
        with np.load(mp, allow_pickle=False) as z:
            arr_l.append({k: z[k] for k in z.files})
        res_l.append(res)
    return res_l, arr_l


def load_p40_npz(run_prefix: str) -> list[dict[str, np.ndarray]]:
    arr_l = []
    for s in SEEDS:
        mp = P40_NPZ / f"{run_prefix}_s{s}.npz"
        assert mp.is_file(), f"Missing Phase 40 npz {mp}"
        with np.load(mp, allow_pickle=False) as z:
            arr_l.append({k: z[k] for k in z.files})
    return arr_l


def paired_compare(arr_a: list[dict[str, np.ndarray]], arr_b: list[dict[str, np.ndarray]]) -> dict:
    ref_keys = arr_a[0]["window_keys"]
    for d in arr_a + arr_b:
        np.testing.assert_array_equal(ref_keys, d["window_keys"])
    rt, rr, rh, rf = arr_a[0]["tracks"], arr_a[0]["recordings"], arr_a[0]["hard"], arr_a[0]["fast"]
    return {
        "minADE": paired_gain_stats([d["minADE"] for d in arr_a], [d["minADE"] for d in arr_b], rt, rr),
        "minFDE": paired_gain_stats([d["minFDE"] for d in arr_a], [d["minFDE"] for d in arr_b], rt, rr),
        "Top1_FDE": paired_gain_stats([d["Top1_FDE"] for d in arr_a], [d["Top1_FDE"] for d in arr_b], rt, rr),
        "J_cov_pp": paired_gain_stats([d["J_cov"] for d in arr_a], [d["J_cov"] for d in arr_b], rt, rr, higher_is_better=True),
        "hard_minFDE": paired_gain_stats([d["minFDE"] for d in arr_a], [d["minFDE"] for d in arr_b], rt, rr, mask=rh),
        "fast_minFDE": paired_gain_stats([d["minFDE"] for d in arr_a], [d["minFDE"] for d in arr_b], rt, rr, mask=rf),
    }


def main() -> None:
    summ = json.loads((K_OUT / "STUDY_SUMMARY.json").read_bytes())

    # C1: sparse4 ART_M1_v2b vs Phase 40 D0/D1/D2/D3
    c1_vs_p40 = {}
    for fold in ("eth", "hotel", "zara01", "zara02"):
        _, art_arr = load_npz_dir(K_OUT, f"{fold}_ART_M1_v2b")
        c1_vs_p40[fold] = {}
        for d_arm in ("D0_v2b_M1", "D1_v2b_M1", "D2_v2b_M1", "D3_v2b_M1"):
            d_arr = load_p40_npz(f"{fold}_{d_arm}")
            c1_vs_p40[fold][f"{d_arm}_vs_ART_M1_v2b"] = paired_compare(d_arr, art_arr)

    # C3: univ D0_E_only_M1 & ART_h_pool_M1 vs Phase 40 ART_M1_v2b & D0_v2b_M1
    _, d0e_arr = load_npz_dir(K_OUT, "univ_D0_E_only_M1")
    _, arth_arr = load_npz_dir(K_OUT, "univ_ART_h_pool_M1")
    u_art_arr = load_p40_npz("univ_ART_M1_v2b")
    u_d0_arr = load_p40_npz("univ_D0_v2b_M1")
    c3_vs_p40 = {
        "D0_E_only_vs_ART": paired_compare(d0e_arr, u_art_arr),
        "D0_E_only_vs_D0": paired_compare(d0e_arr, u_d0_arr),
        "ART_h_pool_vs_ART": paired_compare(arth_arr, u_art_arr),
        "ART_h_pool_vs_D0": paired_compare(arth_arr, u_d0_arr),
        "ART_h_pool_vs_D0_E_only": paired_compare(arth_arr, d0e_arr),
    }

    # C4: zara02_sub9900 D0 vs ART and vs full-data D0/ART
    _, s_art_arr = load_npz_dir(K_OUT, "zara02_sub9900_ART_M1_v2b")
    _, s_d0_arr = load_npz_dir(K_OUT, "zara02_sub9900_D0_v2b_M1")
    _, f_art_arr = load_npz_dir(K_OUT, "zara02_ART_M1_v2b")
    f_d0_arr = load_p40_npz("zara02_D0_v2b_M1")
    c4_vs = {
        "sub9900_D0_vs_sub9900_ART": paired_compare(s_d0_arr, s_art_arr),
        "full_D0_vs_full_ART": paired_compare(f_d0_arr, f_art_arr),
        "sub9900_ART_vs_full_ART": paired_compare(s_art_arr, f_art_arr),
        "sub9900_D0_vs_full_D0": paired_compare(s_d0_arr, f_d0_arr),
    }

    out_report = {
        "status": "COMPLETE",
        "kaggle_summary": summ,
        "C1_vs_Phase40_paired": c1_vs_p40,
        "C3_vs_Phase40_paired": c3_vs_p40,
        "C4_paired": c4_vs,
    }
    out_p = ROOT / "outputs" / "DIAG_FULL_ANALYSIS_REPORT.json"
    out_p.write_text(json.dumps(out_report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"WROTE {out_p}")


if __name__ == "__main__":
    main()

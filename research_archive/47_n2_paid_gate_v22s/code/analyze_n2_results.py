"""Stage 3 analysis for EXP-N2-GATE: integrity, MC1-MC8, accuracy/CI, Net Rescue, kinematics, univ mech & verdicts."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
SRC_DIR = EXP_DIR / "source"
OUT_DIR = EXP_DIR / "outputs"
STAGE1_RUNS = OUT_DIR / "stage1_colab" / "runs"
STAGE2_RUNS = OUT_DIR / "stage2_colab" / "runs"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from defs_path_keep import verify_mc5  # noqa: E402

FOLDS = ("univ", "zara01", "eth", "hotel", "zara02")
FOLDS_NO_ETH = ("univ", "zara01", "hotel", "zara02")
ARMS = ("B0_A0", "B1_full", "N2_0", "N2_star")
SEEDS = (42, 43, 44)
BOOT_DRAWS = 2000
BOOT_SEED = 20261201
A0_UNIV_REF_MINFDE = 0.3821
PHASE46_A0_REF = {"S_D1_hy": 0.870, "S_D3_hy": 0.915, "delta_S_pp": 4.5, "Z": 0.0}


def _cluster_draws(tracks: np.ndarray, n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED):
    units, inv = np.unique(tracks, return_inverse=True)
    rng = np.random.default_rng(seed)
    sel = rng.integers(len(units), size=(n_boot, len(units)), dtype=np.int32)
    counts = np.zeros((n_boot, len(units)), dtype=np.int32)
    np.add.at(counts, (np.arange(n_boot)[:, None], sel), 1)
    return units, inv, counts


def _ci95(boot: np.ndarray) -> list[float]:
    q = np.quantile(boot, [0.025, 0.975])
    return [float(q[0]), float(q[1])]


def _bootstrap_ratio(
    num: np.ndarray,
    den: np.ndarray,
    inv: np.ndarray,
    counts: np.ndarray,
    scale: float = 1.0,
) -> tuple[float, list[float], np.ndarray]:
    n_sum = np.bincount(inv, weights=num.astype(np.float64), minlength=counts.shape[1])
    d_sum = np.bincount(inv, weights=den.astype(np.float64), minlength=counts.shape[1])
    pt = float(scale * n_sum.sum() / max(d_sum.sum(), 1.0e-12))
    boot = scale * (counts @ n_sum) / np.maximum(counts @ d_sum, 1.0e-12)
    return pt, _ci95(boot), boot


def _fold_track_stats(tracks: np.ndarray) -> dict[str, Any]:
    units, cnts = np.unique(tracks, return_counts=True)
    cnts_sorted = np.sort(cnts)[::-1]
    tot = int(len(tracks))
    top10 = int(cnts_sorted[:10].sum())
    return {
        "windows": tot,
        "tracks": int(len(units)),
        "top10_windows": top10,
        "top10_share": float(top10 / max(tot, 1)),
    }


def _load_stage2_runs() -> tuple[dict, dict]:
    runs: dict[tuple[str, str, int], dict[str, Any]] = {}
    integrity_errors: list[str] = []
    param_issues: list[str] = []
    mc6_issues: list[str] = []

    for fold in FOLDS:
        for arm in ARMS:
            for seed in SEEDS:
                rdir = STAGE2_RUNS / f"{fold}_{arm}_s{seed}"
                rjson = rdir / "RESULT.json"
                if not rjson.is_file():
                    integrity_errors.append(f"Missing RESULT.json: {rdir}")
                    continue
                res = json.loads(rjson.read_text(encoding="utf-8"))
                if res.get("status") != "PASS":
                    integrity_errors.append(f"Non-PASS status in {rdir}: {res.get('status')}")
                for fname, skey in (
                    ("METRICS.npz", "metrics_sha256"),
                    ("RECALL_METRICS.npz", "recall_sha256"),
                    ("MECH.npz", "mech_sha256"),
                ):
                    fpath = rdir / fname
                    if not fpath.is_file():
                        integrity_errors.append(f"Missing {fname}: {rdir}")
                        continue
                    got = sha256(fpath.read_bytes()).hexdigest()
                    if got != res.get(skey):
                        integrity_errors.append(f"SHA mismatch {rdir}/{fname}: {got} != {res.get(skey)}")

                if res.get("parameters") != 110100 or res.get("trainable_parameters") != 109580:
                    param_issues.append(f"{fold}_{arm}_s{seed}: {res.get('parameters')}/{res.get('trainable_parameters')}")

                if arm in ("N2_0", "N2_star"):
                    lam_p = float(res["lam_price"])
                    hist = res.get("history", [])
                    if len(hist) != 40:
                        mc6_issues.append(f"stage2/{fold}_{arm}_s{seed}: history len={len(hist)}")
                    for row in hist:
                        ep = int(row["epoch"])
                        if ep <= 5:
                            if row["n2_gate_on"] is not False or abs(row["lam_cur"]) > 1e-12:
                                mc6_issues.append(f"stage2/{fold}_{arm}_s{seed} ep{ep}: gate={row['n2_gate_on']} lam={row['lam_cur']}")
                            if abs(float(row["mean_k_star"]) - float(row["pool_av_mean"])) > 1e-5:
                                mc6_issues.append(f"stage2/{fold}_{arm}_s{seed} ep{ep}: K={row['mean_k_star']} != pool={row['pool_av_mean']}")
                        elif ep <= 15:
                            exp_lam = lam_p * (ep - 5) / 10.0
                            if row["n2_gate_on"] is not True or abs(float(row["lam_cur"]) - exp_lam) > 1e-9:
                                mc6_issues.append(f"stage2/{fold}_{arm}_s{seed} ep{ep}: lam={row['lam_cur']} != {exp_lam}")
                        else:
                            if row["n2_gate_on"] is not True or abs(float(row["lam_cur"]) - lam_p) > 1e-9:
                                mc6_issues.append(f"stage2/{fold}_{arm}_s{seed} ep{ep}: lam={row['lam_cur']} != {lam_p}")

                met = dict(np.load(rdir / "METRICS.npz", allow_pickle=False))
                mech = dict(np.load(rdir / "MECH.npz", allow_pickle=False))
                if not np.array_equal(met["window_keys"], mech["window_keys"]):
                    integrity_errors.append(f"METRICS vs MECH window_keys mismatch in {fold}_{arm}_s{seed}")
                runs[(fold, arm, seed)] = {"res": res, "met": met, "mech": mech}

    # Verify cross-arm & cross-seed window_keys alignment per fold
    for fold in FOLDS:
        ref_keys = runs[(fold, ARMS[0], SEEDS[0])]["met"]["window_keys"]
        for arm in ARMS:
            for seed in SEEDS:
                cur_keys = runs[(fold, arm, seed)]["met"]["window_keys"]
                if not np.array_equal(ref_keys, cur_keys):
                    integrity_errors.append(f"Fold {fold} window_keys mismatch: {arm} s{seed}")

    # Verify Stage 1 MC6 schedule too
    stage1_checked = 0
    for rdir in sorted(STAGE1_RUNS.iterdir()):
        rjson = rdir / "RESULT.json"
        if not rjson.is_file():
            continue
        stage1_checked += 1
        res = json.loads(rjson.read_text(encoding="utf-8"))
        lam_p = float(res["lam_price"])
        hist = res.get("history", [])
        if len(hist) != 40:
            mc6_issues.append(f"stage1/{rdir.name}: history len={len(hist)}")
        for row in hist:
            ep = int(row["epoch"])
            if ep <= 5:
                if row["n2_gate_on"] is not False or abs(row["lam_cur"]) > 1e-12:
                    mc6_issues.append(f"stage1/{rdir.name} ep{ep}: gate={row['n2_gate_on']} lam={row['lam_cur']}")
                if abs(float(row["mean_k_star"]) - float(row["pool_av_mean"])) > 1e-5:
                    mc6_issues.append(f"stage1/{rdir.name} ep{ep}: K={row['mean_k_star']} != pool={row['pool_av_mean']}")
            elif ep <= 15:
                exp_lam = lam_p * (ep - 5) / 10.0
                if row["n2_gate_on"] is not True or abs(float(row["lam_cur"]) - exp_lam) > 1e-9:
                    mc6_issues.append(f"stage1/{rdir.name} ep{ep}: lam={row['lam_cur']} != {exp_lam}")
            else:
                if row["n2_gate_on"] is not True or abs(float(row["lam_cur"]) - lam_p) > 1e-9:
                    mc6_issues.append(f"stage1/{rdir.name} ep{ep}: lam={row['lam_cur']} != {lam_p}")

    diag = {
        "stage2_loaded_runs": len(runs),
        "stage1_checked_runs": stage1_checked,
        "integrity_errors": integrity_errors,
        "param_issues": param_issues,
        "mc6_issues": mc6_issues,
    }
    return runs, diag


def _compute_mc_report(runs: dict, diag: dict) -> dict[str, Any]:
    local_mcs = json.loads((OUT_DIR / "LOCAL_MC1_MC5_MC8.json").read_text(encoding="utf-8"))
    mc8_live = verify_mc5()

    b0_univ_seeds = {str(s): float(runs[("univ", "B0_A0", s)]["res"]["test_summary"]["minFDE"]) for s in SEEDS}
    b0_univ_mean = float(np.mean(list(b0_univ_seeds.values())))
    mc7_rel_diff = abs(b0_univ_mean - A0_UNIV_REF_MINFDE) / A0_UNIV_REF_MINFDE
    mc7_pass = bool(mc7_rel_diff <= 0.01)

    mc5_pass = bool(local_mcs["MC5"]["pass"] and len(diag["param_issues"]) == 0)
    mc6_pass = bool(diag["stage2_loaded_runs"] == 60 and diag["stage1_checked_runs"] == 25 and len(diag["mc6_issues"]) == 0)
    mc8_pass = bool(mc8_live["pass"])
    integrity_pass = bool(diag["stage2_loaded_runs"] == 60 and len(diag["integrity_errors"]) == 0)

    report = {
        "integrity": {
            "stage2_runs": diag["stage2_loaded_runs"],
            "errors": diag["integrity_errors"],
            "pass": integrity_pass,
        },
        "MC1": local_mcs["MC1"],
        "MC2": local_mcs["MC2"],
        "MC3": local_mcs["MC3"],
        "MC4": local_mcs["MC4"],
        "MC5": {
            "expected": {"total": 110100, "trainable": 109580},
            "stage2_checked_runs": diag["stage2_loaded_runs"],
            "issues": diag["param_issues"],
            "pass": mc5_pass,
        },
        "MC6": {
            "stage1_checked_runs": diag["stage1_checked_runs"],
            "stage2_n2_checked_runs": 30,
            "issues": diag["mc6_issues"],
            "pass": mc6_pass,
        },
        "MC7": {
            "B0_A0_univ_per_seed_minFDE": b0_univ_seeds,
            "B0_A0_univ_mean_minFDE": b0_univ_mean,
            "phase43_A0_ref_minFDE": A0_UNIV_REF_MINFDE,
            "rel_diff": float(mc7_rel_diff),
            "threshold": 0.01,
            "pass": mc7_pass,
        },
        "MC8": mc8_live,
    }
    report["all_pass"] = bool(
        integrity_pass
        and report["MC1"]["pass"]
        and report["MC2"]["pass"]
        and report["MC3"]["pass"]
        and report["MC4"]["pass"]
        and mc5_pass
        and mc6_pass
        and mc7_pass
        and mc8_pass
    )
    return report


def _paired_fold_bootstrap(
    runs: dict,
    arm: str,
    base: str,
    fold_draws: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    per_fold: dict[str, Any] = {}
    boot_rel_fde_f: list[np.ndarray] = []
    boot_rel_ade_f: list[np.ndarray] = []
    boot_arm_fde_f: list[np.ndarray] = []
    boot_base_fde_f: list[np.ndarray] = []
    boot_arm_ade_f: list[np.ndarray] = []
    boot_base_ade_f: list[np.ndarray] = []
    boot_jcov_pp_f: list[np.ndarray] = []

    noeth_rel_fde_f: list[np.ndarray] = []
    noeth_rel_ade_f: list[np.ndarray] = []
    noeth_arm_fde_f: list[np.ndarray] = []
    noeth_base_fde_f: list[np.ndarray] = []
    noeth_arm_ade_f: list[np.ndarray] = []
    noeth_base_ade_f: list[np.ndarray] = []
    noeth_jcov_pp_f: list[np.ndarray] = []

    for fold in FOLDS:
        units, inv, counts = fold_draws[fold]
        a_fde_s = [runs[(fold, arm, s)]["met"]["minFDE"].astype(np.float64) for s in SEEDS]
        b_fde_s = [runs[(fold, base, s)]["met"]["minFDE"].astype(np.float64) for s in SEEDS]
        a_ade_s = [runs[(fold, arm, s)]["met"]["minADE"].astype(np.float64) for s in SEEDS]
        b_ade_s = [runs[(fold, base, s)]["met"]["minADE"].astype(np.float64) for s in SEEDS]
        a_cov_s = [runs[(fold, arm, s)]["met"]["J_cov"].astype(np.float64) for s in SEEDS]
        b_cov_s = [runs[(fold, base, s)]["met"]["J_cov"].astype(np.float64) for s in SEEDS]

        a_fde = np.mean(a_fde_s, axis=0)
        b_fde = np.mean(b_fde_s, axis=0)
        a_ade = np.mean(a_ade_s, axis=0)
        b_ade = np.mean(b_ade_s, axis=0)
        a_cov = np.mean(a_cov_s, axis=0)
        b_cov = np.mean(b_cov_s, axis=0)

        ones = np.ones_like(a_fde)
        pt_afde, _, bt_afde = _bootstrap_ratio(a_fde, ones, inv, counts, 1.0)
        pt_bfde, _, bt_bfde = _bootstrap_ratio(b_fde, ones, inv, counts, 1.0)
        pt_gfde, ci_gfde, bt_gfde = _bootstrap_ratio(b_fde - a_fde, b_fde, inv, counts, 100.0)

        pt_aade, _, bt_aade = _bootstrap_ratio(a_ade, ones, inv, counts, 1.0)
        pt_bade, _, bt_bade = _bootstrap_ratio(b_ade, ones, inv, counts, 1.0)
        pt_gade, ci_gade, bt_gade = _bootstrap_ratio(b_ade - a_ade, b_ade, inv, counts, 100.0)

        pt_acov = float(a_cov.mean())
        pt_bcov = float(b_cov.mean())
        pt_djcov, ci_djcov, bt_djcov = _bootstrap_ratio(a_cov - b_cov, ones, inv, counts, 100.0)

        # Net rescue on J_cov across 3 seeds
        rescue_s = [float(((av > 0.5) & (bv < 0.5)).mean() * 100.0) for av, bv in zip(a_cov_s, b_cov_s)]
        lost_s = [float(((av < 0.5) & (bv > 0.5)).mean() * 100.0) for av, bv in zip(a_cov_s, b_cov_s)]
        net_s = [r - l for r, l in zip(rescue_s, lost_s)]

        by_seed_fde = [float(100.0 * (bv.mean() - av.mean()) / max(bv.mean(), 1e-12)) for av, bv in zip(a_fde_s, b_fde_s)]
        by_seed_jcov = [float((av.mean() - bv.mean()) * 100.0) for av, bv in zip(a_cov_s, b_cov_s)]

        per_fold[fold] = {
            "windows": int(len(a_fde)),
            "tracks": int(len(units)),
            "arm_minFDE": pt_afde,
            "base_minFDE": pt_bfde,
            "minFDE_gain_pct": pt_gfde,
            "minFDE_ci95_pct": ci_gfde,
            "minFDE_by_seed_gain_pct": by_seed_fde,
            "arm_minADE": pt_aade,
            "base_minADE": pt_bade,
            "minADE_gain_pct": pt_gade,
            "minADE_ci95_pct": ci_gade,
            "arm_J_cov": pt_acov,
            "base_J_cov": pt_bcov,
            "J_cov_diff_pp": pt_djcov,
            "J_cov_ci95_pp": ci_djcov,
            "J_cov_by_seed_diff_pp": by_seed_jcov,
            "rescue_pp_mean": float(np.mean(rescue_s)),
            "lost_pp_mean": float(np.mean(lost_s)),
            "net_rescue_pp_mean": float(np.mean(net_s)),
            "net_rescue_by_seed_pp": net_s,
        }

        boot_rel_fde_f.append(bt_gfde)
        boot_rel_ade_f.append(bt_gade)
        boot_arm_fde_f.append(bt_afde)
        boot_base_fde_f.append(bt_bfde)
        boot_arm_ade_f.append(bt_aade)
        boot_base_ade_f.append(bt_bade)
        boot_jcov_pp_f.append(bt_djcov)
        if fold in FOLDS_NO_ETH:
            noeth_rel_fde_f.append(bt_gfde)
            noeth_rel_ade_f.append(bt_gade)
            noeth_arm_fde_f.append(bt_afde)
            noeth_base_fde_f.append(bt_bfde)
            noeth_arm_ade_f.append(bt_aade)
            noeth_base_ade_f.append(bt_bade)
            noeth_jcov_pp_f.append(bt_djcov)

    def _agg_macro(fold_list, rel_fde_l, rel_ade_l, afde_l, bfde_l, aade_l, bade_l, jcov_l):
        # Ratio-of-macro gain = (mean_f(B0_f) - mean_f(Arm_f)) / mean_f(B0_f) * 100
        a_mac_fde = float(np.mean([per_fold[f]["arm_minFDE"] for f in fold_list]))
        b_mac_fde = float(np.mean([per_fold[f]["base_minFDE"] for f in fold_list]))
        pt_ratio_fde = float(100.0 * (b_mac_fde - a_mac_fde) / max(b_mac_fde, 1e-12))
        bt_a_mac_fde = np.mean(afde_l, axis=0)
        bt_b_mac_fde = np.mean(bfde_l, axis=0)
        bt_ratio_fde = 100.0 * (bt_b_mac_fde - bt_a_mac_fde) / np.maximum(bt_b_mac_fde, 1e-12)

        # Equal-weight mean of per-fold gain%
        pt_mean_rel_fde = float(np.mean([per_fold[f]["minFDE_gain_pct"] for f in fold_list]))
        bt_mean_rel_fde = np.mean(rel_fde_l, axis=0)

        a_mac_ade = float(np.mean([per_fold[f]["arm_minADE"] for f in fold_list]))
        b_mac_ade = float(np.mean([per_fold[f]["base_minADE"] for f in fold_list]))
        pt_ratio_ade = float(100.0 * (b_mac_ade - a_mac_ade) / max(b_mac_ade, 1e-12))
        bt_ratio_ade = 100.0 * (np.mean(bade_l, axis=0) - np.mean(aade_l, axis=0)) / np.maximum(np.mean(bade_l, axis=0), 1e-12)
        bt_mean_rel_ade = np.mean(rel_ade_l, axis=0)
        pt_mean_rel_ade = float(np.mean([per_fold[f]["minADE_gain_pct"] for f in fold_list]))

        pt_jcov = float(np.mean([per_fold[f]["J_cov_diff_pp"] for f in fold_list]))
        bt_jcov = np.mean(jcov_l, axis=0)

        seed_macro_gains_ratio = []
        for s_idx, seed in enumerate(SEEDS):
            am = np.mean([runs[(f, arm, seed)]["res"]["test_summary"]["minFDE"] for f in fold_list])
            bm = np.mean([runs[(f, base, seed)]["res"]["test_summary"]["minFDE"] for f in fold_list])
            seed_macro_gains_ratio.append(float(100.0 * (bm - am) / max(bm, 1e-12)))
        pos_seeds = int(sum(g > 0 for g in seed_macro_gains_ratio))
        neg_seeds = int(sum(g < 0 for g in seed_macro_gains_ratio))

        return {
            "arm_minFDE": a_mac_fde,
            "base_minFDE": b_mac_fde,
            "minFDE_gain_pct": pt_ratio_fde,
            "minFDE_ci95_pct": _ci95(bt_ratio_fde),
            "minFDE_fold_avg_gain_pct": pt_mean_rel_fde,
            "minFDE_fold_avg_ci95_pct": _ci95(bt_mean_rel_fde),
            "minFDE_by_seed_gain_pct": seed_macro_gains_ratio,
            "seed_positive_count": pos_seeds,
            "seed_negative_count": neg_seeds,
            "arm_minADE": a_mac_ade,
            "base_minADE": b_mac_ade,
            "minADE_gain_pct": pt_ratio_ade,
            "minADE_ci95_pct": _ci95(bt_ratio_ade),
            "minADE_fold_avg_gain_pct": pt_mean_rel_ade,
            "minADE_fold_avg_ci95_pct": _ci95(bt_mean_rel_ade),
            "J_cov_diff_pp": pt_jcov,
            "J_cov_ci95_pp": _ci95(bt_jcov),
            "rescue_pp_mean": float(np.mean([per_fold[f]["rescue_pp_mean"] for f in fold_list])),
            "lost_pp_mean": float(np.mean([per_fold[f]["lost_pp_mean"] for f in fold_list])),
            "net_rescue_pp_mean": float(np.mean([per_fold[f]["net_rescue_pp_mean"] for f in fold_list])),
        }

    return {
        "arm": arm,
        "base": base,
        "per_fold": per_fold,
        "macro5": _agg_macro(
            FOLDS, boot_rel_fde_f, boot_rel_ade_f, boot_arm_fde_f, boot_base_fde_f, boot_arm_ade_f, boot_base_ade_f, boot_jcov_pp_f
        ),
        "macro4_no_eth": _agg_macro(
            FOLDS_NO_ETH, noeth_rel_fde_f, noeth_rel_ade_f, noeth_arm_fde_f, noeth_base_fde_f, noeth_arm_ade_f, noeth_base_ade_f, noeth_jcov_pp_f
        ),
    }


def _summarize_runs(runs: dict) -> dict[str, Any]:
    per_arm_fold_seed: dict[str, Any] = {}
    per_arm_fold_mean: dict[str, Any] = {}
    per_arm_macro5: dict[str, Any] = {}
    per_arm_macro4_no_eth: dict[str, Any] = {}
    fold_track_info = {}

    for fold in FOLDS:
        fold_track_info[fold] = _fold_track_stats(runs[(fold, "B0_A0", 42)]["met"]["tracks"])

    metrics_list = [
        "minFDE", "minADE", "J_cov", "J_cont", "eff_good_clusters",
        "speed_p95", "acc_mean", "acc_p95", "jerk_mean", "jerk_p95",
        "K_nonstat", "pool_av_nonstat", "K_over_pool",
        "Z_nonstat", "Z_hy", "Z_hn", "delta_Z", "delta_mean_nonstat", "delta_pos_frac_nonstat",
    ]

    for arm in ARMS:
        per_arm_fold_seed[arm] = {}
        per_arm_fold_mean[arm] = {}
        for fold in FOLDS:
            per_arm_fold_seed[arm][fold] = {}
            seed_rows = []
            for seed in SEEDS:
                r = runs[(fold, arm, seed)]
                met = r["met"]
                ts = r["res"]["test_summary"]
                ms = r["res"]["test_mech_summary"]
                k_ns = float(ms["K_nonstat"])
                p_ns = float(ms["pool_av_nonstat"])
                row = {
                    "minFDE": float(ts["minFDE"]),
                    "minADE": float(ts["minADE"]),
                    "J_cov": float(ts["J_cov"]),
                    "J_cont": float(ts["J_cont"]),
                    "eff_good_clusters": float(ts["eff_good_clusters"]),
                    "speed_p95": float(met["speed_p95"].mean()),
                    "acc_mean": float(met["acc_mean"].mean()),
                    "acc_p95": float(met["acc_p95"].mean()),
                    "jerk_mean": float(met["jerk_mean"].mean()),
                    "jerk_p95": float(met["jerk_p95"].mean()),
                    "K_nonstat": k_ns,
                    "pool_av_nonstat": p_ns,
                    "K_over_pool": float(k_ns / max(p_ns, 1e-12)),
                    "Z_nonstat": float(ms["Z_nonstat"]),
                    "Z_hy": float(ms["Z_hy"]),
                    "Z_hn": float(ms["Z_hn"]),
                    "delta_Z": float(ms["delta_Z"]),
                    "delta_mean_nonstat": float(ms["delta_mean_nonstat"]),
                    "delta_pos_frac_nonstat": float(ms["delta_pos_frac_nonstat"]),
                    "elapsed_sec": float(r["res"]["elapsed_sec"]),
                }
                per_arm_fold_seed[arm][fold][str(seed)] = row
                seed_rows.append(row)
            per_arm_fold_mean[arm][fold] = {
                k: {"mean": float(np.mean([sr[k] for sr in seed_rows])), "std": float(np.std([sr[k] for sr in seed_rows], ddof=0))}
                for k in metrics_list
            }

        def _macro_block(fold_list):
            per_seed_m = {}
            for s in SEEDS:
                per_seed_m[str(s)] = {
                    k: float(np.mean([per_arm_fold_seed[arm][f][str(s)][k] for f in fold_list]))
                    for k in metrics_list
                }
            agg = {
                k: {
                    "mean": float(np.mean([per_seed_m[str(s)][k] for s in SEEDS])),
                    "std": float(np.std([per_seed_m[str(s)][k] for s in SEEDS], ddof=0)),
                }
                for k in metrics_list
            }
            return {"per_seed": per_seed_m, "mean_std": agg}

        per_arm_macro5[arm] = _macro_block(FOLDS)
        per_arm_macro4_no_eth[arm] = _macro_block(FOLDS_NO_ETH)

    fold_draws = {
        fold: _cluster_draws(runs[(fold, "B0_A0", 42)]["met"]["tracks"], n_boot=BOOT_DRAWS, seed=BOOT_SEED + i)
        for i, fold in enumerate(FOLDS)
    }
    pairings = {}
    for key, arm, base in (
        ("N2_star_vs_B0_A0", "N2_star", "B0_A0"),
        ("N2_0_vs_B0_A0", "N2_0", "B0_A0"),
        ("B1_full_vs_B0_A0", "B1_full", "B0_A0"),
        ("N2_star_vs_N2_0", "N2_star", "N2_0"),
        ("N2_star_vs_B1_full", "N2_star", "B1_full"),
    ):
        pairings[key] = _paired_fold_bootstrap(runs, arm, base, fold_draws)

    # Training dynamics diagnostics (epochs 1, 5, 10, 15, 25, 40)
    diag_eps = (1, 5, 10, 15, 25, 40)
    train_dynamics: dict[str, Any] = {}
    for arm in ARMS:
        train_dynamics[arm] = {}
        for fold in FOLDS:
            train_dynamics[arm][fold] = {}
            for ep in diag_eps:
                rows_ep = [runs[(fold, arm, s)]["res"]["history"][ep - 1] for s in SEEDS]
                train_dynamics[arm][fold][str(ep)] = {
                    "mean_k_star": float(np.mean([r["mean_k_star"] for r in rows_ep])),
                    "pool_av_mean": float(np.mean([r["pool_av_mean"] for r in rows_ep])),
                    "nonsolo_zero_nb_rate": float(np.mean([r["nonsolo_zero_nb_rate"] for r in rows_ep])),
                    "delta_mean": float(np.mean([r["delta_mean"] for r in rows_ep])),
                    "delta_pos_frac": float(np.mean([r["delta_pos_frac"] for r in rows_ep])),
                }

    return {
        "fold_tracks": fold_track_info,
        "per_arm_fold_seed": per_arm_fold_seed,
        "per_arm_fold_mean": per_arm_fold_mean,
        "macro5": per_arm_macro5,
        "macro4_no_eth": per_arm_macro4_no_eth,
        "pairings": pairings,
        "train_dynamics": train_dynamics,
    }


def _univ_arm_mech(runs: dict, arm: str, mask_extra: np.ndarray | None = None, seed_offset: int = 0) -> dict[str, Any]:
    ref = runs[("univ", arm, 42)]["mech"]
    ns_mask = ref["nonstat"].astype(bool)
    if mask_extra is not None:
        ns_mask = ns_mask & mask_extra
    hy_mask = ns_mask & ref["hard"].astype(bool)
    hn_mask = ns_mask & (~ref["hard"].astype(bool))

    mechs = [runs[("univ", arm, s)]["mech"] for s in SEEDS]
    k_sum = np.mean([m["k_sum"].astype(np.float64) for m in mechs], axis=0)
    pav_sum = np.mean([m["pool_av_sum"].astype(np.float64) for m in mechs], axis=0)
    n_av = np.mean([m["n_avail_frames"].astype(np.float64) for m in mechs], axis=0)
    ns_fr = np.mean([m["ns_frames"].astype(np.float64) for m in mechs], axis=0)
    ns_z = np.mean([m["ns_zero_frames"].astype(np.float64) for m in mechs], axis=0)

    tracks_ns = ref["tracks"][ns_mask]
    units_ns, inv_ns, counts_ns = _cluster_draws(tracks_ns, n_boot=BOOT_DRAWS, seed=BOOT_SEED + seed_offset)

    # C1 bootstrap on all nonstat tracks so Z_hy and Z_hn stay paired at track level!
    z_hy_num = np.where(ref["hard"][ns_mask], ns_z[ns_mask], 0.0)
    z_hy_den = np.where(ref["hard"][ns_mask], ns_fr[ns_mask], 0.0)
    z_hn_num = np.where(~ref["hard"][ns_mask], ns_z[ns_mask], 0.0)
    z_hn_den = np.where(~ref["hard"][ns_mask], ns_fr[ns_mask], 0.0)

    k_pt, k_ci, _ = _bootstrap_ratio(k_sum[ns_mask], n_av[ns_mask], inv_ns, counts_ns, 1.0)
    pav_pt, _, _ = _bootstrap_ratio(pav_sum[ns_mask], n_av[ns_mask], inv_ns, counts_ns, 1.0)
    z_all_pt, z_all_ci, _ = _bootstrap_ratio(ns_z[ns_mask], ns_fr[ns_mask], inv_ns, counts_ns, 1.0)

    n_zhy_s = np.bincount(inv_ns, weights=z_hy_num, minlength=len(units_ns))
    d_zhy_s = np.bincount(inv_ns, weights=z_hy_den, minlength=len(units_ns))
    n_zhn_s = np.bincount(inv_ns, weights=z_hn_num, minlength=len(units_ns))
    d_zhn_s = np.bincount(inv_ns, weights=z_hn_den, minlength=len(units_ns))

    z_hy_pt = float(n_zhy_s.sum() / max(d_zhy_s.sum(), 1e-12))
    z_hn_pt = float(n_zhn_s.sum() / max(d_zhn_s.sum(), 1e-12))
    dz_pt_pp = float((z_hn_pt - z_hy_pt) * 100.0)

    bt_zhy = (counts_ns @ n_zhy_s) / np.maximum(counts_ns @ d_zhy_s, 1e-12)
    bt_zhn = (counts_ns @ n_zhn_s) / np.maximum(counts_ns @ d_zhn_s, 1e-12)
    bt_dz_pp = (bt_zhn - bt_zhy) * 100.0

    # Scene defs on hard_yes
    tracks_hy = ref["tracks"][hy_mask]
    units_hy, inv_hy, counts_hy = _cluster_draws(tracks_hy, n_boot=BOOT_DRAWS, seed=BOOT_SEED + 100 + seed_offset)

    def_stats: dict[str, Any] = {}
    bt_s: dict[str, np.ndarray] = {}
    for dk in ("D1", "D2", "D3", "D1_ctrv", "T"):
        tot = np.mean([m[f"{dk}_tot"].astype(np.float64) for m in mechs], axis=0)[hy_mask]
        sel = np.mean([m[f"{dk}_sel"].astype(np.float64) for m in mechs], axis=0)[hy_mask]
        pt, ci, bt = _bootstrap_ratio(sel, tot, inv_hy, counts_hy, 1.0)
        bt_s[dk] = bt
        def_stats[dk] = {
            "rate": pt,
            "ci95": ci,
            "N_mean": float(tot.sum()),
            "by_seed_rate": [
                float(m[f"{dk}_sel"][hy_mask].sum() / max(float(m[f"{dk}_tot"][hy_mask].sum()), 1e-12))
                for m in mechs
            ],
        }

    ds_pt_pp = float((def_stats["D3"]["rate"] - def_stats["D1"]["rate"]) * 100.0)
    bt_ds_pp = (bt_s["D3"] - bt_s["D1"]) * 100.0

    by_seed_z = []
    for s in SEEDS:
        ms = runs[("univ", arm, s)]["res"]["test_mech_summary"]
        if mask_extra is None:
            by_seed_z.append({
                "seed": s,
                "Z_hy": float(ms["Z_hy"]),
                "Z_hn": float(ms["Z_hn"]),
                "delta_Z_pp": float(ms["delta_Z"] * 100.0),
                "S_D1": float(ms["scene_defs"]["S_D1_hy"]),
                "S_D3": float(ms["scene_defs"]["S_D3_hy"]),
                "delta_S_pp": float(ms["scene_defs"]["delta_S_hy"] * 100.0),
            })

    return {
        "nonstat_windows": int(ns_mask.sum()),
        "nonstat_tracks": int(len(units_ns)),
        "hard_yes_windows": int(hy_mask.sum()),
        "hard_yes_tracks": int(len(units_hy)),
        "hard_no_windows": int(hn_mask.sum()),
        "K_nonstat": k_pt,
        "K_ci95": k_ci,
        "pool_av_nonstat": pav_pt,
        "K_over_pool": float(k_pt / max(pav_pt, 1e-12)),
        "Z_nonstat": z_all_pt,
        "Z_ci95": z_all_ci,
        "Z_hy": z_hy_pt,
        "Z_hy_ci95": _ci95(bt_zhy),
        "Z_hn": z_hn_pt,
        "Z_hn_ci95": _ci95(bt_zhn),
        "delta_Z_pp": dz_pt_pp,
        "delta_Z_ci95_pp": _ci95(bt_dz_pp),
        "scene_defs": def_stats,
        "S_D1": def_stats["D1"]["rate"],
        "S_D3": def_stats["D3"]["rate"],
        "delta_S_pp": ds_pt_pp,
        "delta_S_ci95_pp": _ci95(bt_ds_pp),
        "by_seed": by_seed_z,
    }


def _leave_one_track_out_univ(runs: dict, arm: str) -> dict[str, Any]:
    ref = runs[("univ", arm, 42)]["mech"]
    ns_mask = ref["nonstat"].astype(bool)
    hy_mask = ns_mask & ref["hard"].astype(bool)
    mechs = [runs[("univ", arm, s)]["mech"] for s in SEEDS]

    # C1 LOTO: largest weight = sum(ns_frames), plus worst-case min delta_Z_pp
    ns_tracks = ref["tracks"][ns_mask]
    ns_fr = np.mean([m["ns_frames"].astype(np.float64) for m in mechs], axis=0)[ns_mask]
    ns_z = np.mean([m["ns_zero_frames"].astype(np.float64) for m in mechs], axis=0)[ns_mask]
    hard_ns = ref["hard"][ns_mask]

    u_ns = sorted(set(ns_tracks.tolist()))
    largest_ns_tr = max(u_ns, key=lambda t: float(ns_fr[ns_tracks == t].sum()))

    def _eval_c1_drop(drop_tr: str) -> dict[str, Any]:
        m_sub = ns_mask.copy()
        m_sub[ref["tracks"] == drop_tr] = False
        sub = _univ_arm_mech(runs, arm, mask_extra=(ref["tracks"] != drop_tr), seed_offset=500)
        return {
            "dropped_track": drop_tr,
            "dropped_windows": int((ns_tracks == drop_tr).sum()),
            "Z_hy": sub["Z_hy"],
            "Z_hn": sub["Z_hn"],
            "delta_Z_pp": sub["delta_Z_pp"],
            "delta_Z_ci95_pp": sub["delta_Z_ci95_pp"],
        }

    # Find worst-case min delta_Z_pp across all nonstat tracks cheaply first
    tot_hy_n = float(ns_z[hard_ns].sum())
    tot_hy_d = float(ns_fr[hard_ns].sum())
    tot_hn_n = float(ns_z[~hard_ns].sum())
    tot_hn_d = float(ns_fr[~hard_ns].sum())
    worst_dz_tr = largest_ns_tr
    worst_dz_val = 1e9
    for tr in u_ns:
        sel = ns_tracks == tr
        hn_n = tot_hn_n - float(ns_z[sel & (~hard_ns)].sum())
        hn_d = tot_hn_d - float(ns_fr[sel & (~hard_ns)].sum())
        hy_n = tot_hy_n - float(ns_z[sel & hard_ns].sum())
        hy_d = tot_hy_d - float(ns_fr[sel & hard_ns].sum())
        if hn_d > 0 and hy_d > 0:
            dz = (hn_n / hn_d - hy_n / hy_d) * 100.0
            if dz < worst_dz_val:
                worst_dz_val = dz
                worst_dz_tr = tr

    # C2 LOTO on hard_yes: largest D1_tot+D3_tot, plus worst-case min delta_S_pp
    hy_tracks = ref["tracks"][hy_mask]
    d1_t = np.mean([m["D1_tot"].astype(np.float64) for m in mechs], axis=0)[hy_mask]
    d1_s = np.mean([m["D1_sel"].astype(np.float64) for m in mechs], axis=0)[hy_mask]
    d3_t = np.mean([m["D3_tot"].astype(np.float64) for m in mechs], axis=0)[hy_mask]
    d3_s = np.mean([m["D3_sel"].astype(np.float64) for m in mechs], axis=0)[hy_mask]
    u_hy = sorted(set(hy_tracks.tolist()))
    largest_hy_tr = max(u_hy, key=lambda t: float((d1_t + d3_t)[hy_tracks == t].sum()))

    tot_1t, tot_1s = float(d1_t.sum()), float(d1_s.sum())
    tot_3t, tot_3s = float(d3_t.sum()), float(d3_s.sum())
    worst_ds_tr = largest_hy_tr
    worst_ds_val = 1e9
    for tr in u_hy:
        sel = hy_tracks == tr
        t1 = tot_1t - float(d1_t[sel].sum())
        s1 = tot_1s - float(d1_s[sel].sum())
        t3 = tot_3t - float(d3_t[sel].sum())
        s3 = tot_3s - float(d3_s[sel].sum())
        if t1 > 0 and t3 > 0:
            ds = (s3 / t3 - s1 / t1) * 100.0
            if ds < worst_ds_val:
                worst_ds_val = ds
                worst_ds_tr = tr

    def _eval_c2_drop(drop_tr: str) -> dict[str, Any]:
        sub = _univ_arm_mech(runs, arm, mask_extra=(ref["tracks"] != drop_tr), seed_offset=600)
        return {
            "dropped_track": drop_tr,
            "dropped_hy_windows": int((hy_tracks == drop_tr).sum()),
            "S_D1": sub["S_D1"],
            "S_D3": sub["S_D3"],
            "delta_S_pp": sub["delta_S_pp"],
            "delta_S_ci95_pp": sub["delta_S_ci95_pp"],
        }

    return {
        "C1_drop_largest_ns_frames_track": _eval_c1_drop(largest_ns_tr),
        "C1_drop_worst_case_track": _eval_c1_drop(worst_dz_tr),
        "C2_drop_largest_D1D3_track": _eval_c2_drop(largest_hy_tr),
        "C2_drop_worst_case_track": _eval_c2_drop(worst_ds_tr),
    }


def _compute_univ_mech_and_verdicts(runs: dict, summary: dict, lam_val: dict) -> dict[str, Any]:
    univ_arms = {arm: _univ_arm_mech(runs, arm) for arm in ARMS}
    # Add S_D3 drop relative to B0_A0 and Phase 46 A0 (0.915)
    b0_sd3 = univ_arms["B0_A0"]["S_D3"]
    for arm in ARMS:
        univ_arms[arm]["S_D3_diff_vs_B0_pp"] = float((univ_arms[arm]["S_D3"] - b0_sd3) * 100.0)
        univ_arms[arm]["S_D3_diff_vs_P46A0_pp"] = float((univ_arms[arm]["S_D3"] - PHASE46_A0_REF["S_D3_hy"]) * 100.0)

    # Sensitivities: students001 vs students003 on univ
    ref_rec = runs[("univ", "B0_A0", 42)]["mech"]["recordings"]
    ref_tr = runs[("univ", "B0_A0", 42)]["mech"]["tracks"]
    sub_rec_sens: dict[str, Any] = {}
    for rec_tag, rec_sub in (("students001", "students001"), ("students003", "students003")):
        mask_r = np.asarray([rec_sub in str(r) for r in ref_rec], dtype=bool)
        units_r, inv_r, counts_r = _cluster_draws(ref_tr[mask_r], n_boot=BOOT_DRAWS, seed=BOOT_SEED + 800)
        acc_pairs = {}
        for pname, arm in (("N2_star_vs_B0_A0", "N2_star"), ("N2_0_vs_B0_A0", "N2_0")):
            a_fde = np.mean([runs[("univ", arm, s)]["met"]["minFDE"][mask_r].astype(np.float64) for s in SEEDS], axis=0)
            b_fde = np.mean([runs[("univ", "B0_A0", s)]["met"]["minFDE"][mask_r].astype(np.float64) for s in SEEDS], axis=0)
            pt, ci, _ = _bootstrap_ratio(b_fde - a_fde, b_fde, inv_r, counts_r, 100.0)
            acc_pairs[pname] = {
                "arm_minFDE": float(a_fde.mean()),
                "base_minFDE": float(b_fde.mean()),
                "minFDE_gain_pct": pt,
                "minFDE_ci95_pct": ci,
            }
        sub_rec_sens[rec_tag] = {
            "windows": int(mask_r.sum()),
            "tracks": int(len(units_r)),
            "accuracy": acc_pairs,
            "arms": {arm: _univ_arm_mech(runs, arm, mask_extra=mask_r, seed_offset=900) for arm in ARMS},
        }

    loto = {arm: _leave_one_track_out_univ(runs, arm) for arm in ("B0_A0", "N2_0", "N2_star")}

    # Pre-registered §7 Verdicts
    price_constrained = bool(lam_val["selection"]["price_constrained"])

    def _grade_arm(arm: str, pair_key: str) -> dict[str, Any]:
        mac_pair = summary["pairings"][pair_key]["macro5"]
        gain = float(mac_pair["minFDE_gain_pct"])
        ci_lo, ci_hi = mac_pair["minFDE_ci95_pct"]
        if gain >= 1.0 and ci_lo > 0.0:
            verdict_a = "BETTER"
        elif ci_lo > -1.0:
            verdict_a = "NON_INFERIOR"
        elif gain <= -1.0 and ci_hi < 0.0:
            verdict_a = "WORSE"
        else:
            verdict_a = "INDETERMINATE"

        ua = univ_arms[arm]
        c1_pass = bool(ua["delta_Z_pp"] >= 5.0 and ua["delta_Z_ci95_pp"][0] > 0.0)
        c2_pass = bool(ua["delta_S_pp"] >= 15.0 and ua["delta_S_ci95_pp"][0] > 0.0)
        c2_clean = bool(c2_pass and (ua["S_D3_diff_vs_P46A0_pp"] >= -10.0) and (ua["S_D3_diff_vs_B0_pp"] >= -10.0))

        z_hy = float(ua["Z_hy"])
        z_mac5 = float(summary["macro5"][arm]["mean_std"]["Z_nonstat"]["mean"])
        c3_pass = bool(z_hy <= 0.10 and z_mac5 <= 0.10)

        a_ok = verdict_a in ("BETTER", "NON_INFERIOR")
        if (verdict_a == "WORSE") or (not c3_pass):
            overall = "DO_NOT_ADOPT"
        elif a_ok and c3_pass and (c1_pass or c2_pass):
            overall = "ADOPT_N2"
        elif a_ok and c3_pass:
            overall = "FORM_VIABLE_SIGNAL_INSUFFICIENT"
        else:
            overall = "INDETERMINATE"

        return {
            "A_accuracy": {
                "verdict": verdict_a,
                "macro5_minFDE_gain_pct": gain,
                "macro5_minFDE_ci95_pct": [float(ci_lo), float(ci_hi)],
                "macro4_no_eth_minFDE_gain_pct": float(summary["pairings"][pair_key]["macro4_no_eth"]["minFDE_gain_pct"]),
                "macro4_no_eth_ci95_pct": summary["pairings"][pair_key]["macro4_no_eth"]["minFDE_ci95_pct"],
            },
            "C1_demand_zero": {
                "pass": c1_pass,
                "univ_Z_hy": z_hy,
                "univ_Z_hn": float(ua["Z_hn"]),
                "univ_delta_Z_pp": float(ua["delta_Z_pp"]),
                "univ_delta_Z_ci95_pp": ua["delta_Z_ci95_pp"],
            },
            "C2_reject_harmful": {
                "pass": c2_pass,
                "clean_pass_S_D3_drop_le_10pp": c2_clean,
                "univ_S_D1": float(ua["S_D1"]),
                "univ_S_D3": float(ua["S_D3"]),
                "univ_delta_S_pp": float(ua["delta_S_pp"]),
                "univ_delta_S_ci95_pp": ua["delta_S_ci95_pp"],
                "S_D3_diff_vs_B0_pp": float(ua["S_D3_diff_vs_B0_pp"]),
                "S_D3_diff_vs_P46A0_pp": float(ua["S_D3_diff_vs_P46A0_pp"]),
            },
            "C3_no_overprune": {
                "pass": c3_pass,
                "univ_Z_hy": z_hy,
                "macro5_Z_nonstat": z_mac5,
            },
            "overall_7_3": overall,
        }

    g_star = _grade_arm("N2_star", "N2_star_vs_B0_A0")
    g_n2_0 = _grade_arm("N2_0", "N2_0_vs_B0_A0")

    # §7.4 Q4: Is paying necessary?
    n2_0_k_over_pool = float(summary["macro5"]["N2_0"]["mean_std"]["K_over_pool"]["mean"])
    n2_0_nearly_full = bool(n2_0_k_over_pool >= 0.90)
    q4_paid_necessary_cond = bool(
        n2_0_nearly_full or ((not g_n2_0["C1_demand_zero"]["pass"]) and g_star["C1_demand_zero"]["pass"])
    )
    q4_not_necessary_cond = bool(
        (g_n2_0["A_accuracy"]["verdict"] == g_star["A_accuracy"]["verdict"])
        and (g_n2_0["C1_demand_zero"]["pass"] == g_star["C1_demand_zero"]["pass"])
        and (g_n2_0["C2_reject_harmful"]["pass"] == g_star["C2_reject_harmful"]["pass"])
        and (not n2_0_nearly_full)
    )
    if q4_paid_necessary_cond:
        q4_verdict = "PAID_NECESSARY"
    elif q4_not_necessary_cond:
        q4_verdict = "PAID_NOT_NECESSARY"
    else:
        q4_verdict = "INDETERMINATE"

    verdicts = {
        "price_constrained": price_constrained,
        "selected_lam_star": float(lam_val["selection"]["selected_lam_star"]),
        "note_on_lam_star": (
            "Stage 1 found no lambda > 0 with macro_val_nonsolo_zero_nb_rate <= 0.10; "
            "fallback lambda* = 0.003 is flagged price_constrained=True and serves as reference only per §5.2."
            if price_constrained else "Selected within §5.2 eligibility threshold."
        ),
        "N2_star_vs_B0_A0": g_star,
        "N2_0_vs_B0_A0": g_n2_0,
        "Q4_paid_necessary": {
            "verdict": q4_verdict,
            "N2_0_macro5_K_nonstat": float(summary["macro5"]["N2_0"]["mean_std"]["K_nonstat"]["mean"]),
            "N2_0_macro5_pool_av_nonstat": float(summary["macro5"]["N2_0"]["mean_std"]["pool_av_nonstat"]["mean"]),
            "N2_0_macro5_K_over_pool": n2_0_k_over_pool,
            "N2_0_nearly_full_ge_0p9": n2_0_nearly_full,
        },
    }

    return {
        "phase46_A0_reference": PHASE46_A0_REF,
        "univ_per_arm": univ_arms,
        "sensitivities_recordings": sub_rec_sens,
        "sensitivities_leave_one_track_out": loto,
        "verdicts": verdicts,
    }


def _plot_k_vs_acc(lam_val: dict, runs: dict, summary: dict, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300)

    # Left: Validation Macro-5 minFDE vs Validation K
    ax = axes[0]
    val_k = [g["macro_val_mean_k_star"] for g in lam_val["grid"]]
    val_fde = [g["macro_val_minFDE"] for g in lam_val["grid"]]
    val_z = [g["macro_val_nonsolo_zero_nb_rate"] * 100.0 for g in lam_val["grid"]]
    lams = [g["lam"] for g in lam_val["grid"]]

    ax.plot(val_k, val_fde, "-o", color="#1f77b4", lw=2.0, ms=7, label="Stage 1 N2 grid (seed 42)")
    for k, f, z, lam in zip(val_k, val_fde, val_z, lams):
        dy = 0.0007 if lam != 0.01 else -0.0014
        ax.annotate(f"λ={lam}\n(Z={z:.1f}%)", (k, f), xytext=(4, 5 if dy > 0 else -18),
                    textcoords="offset points", fontsize=8)

    # Stage 2 B0_A0 & B1_full epoch-40 val from seed 42
    for arm, col, mk, lbl in (
        ("B0_A0", "#d62728", "s", "Stage 2 B0_A0 (s42 val ep40)"),
        ("B1_full", "#2ca02c", "^", "Stage 2 B1_full (s42 val ep40)"),
    ):
        vk = float(np.mean([runs[(f, arm, 42)]["res"]["history"][-1]["val_mean_k_star"] for f in FOLDS]))
        vf = float(np.mean([runs[(f, arm, 42)]["res"]["history"][-1]["val_minFDE"] for f in FOLDS]))
        ax.scatter([vk], [vf], color=col, marker=mk, s=75, zorder=5, label=lbl)
        ax.annotate(arm, (vk, vf), xytext=(5, 4), textcoords="offset points", fontsize=8, color=col)

    ax.axhline(lam_val["selection"]["threshold_1p005"], color="#7f7f7f", ls="--", lw=1.0, label="1.005× best val minFDE")
    ax.set_xlabel("Validation Mean Retained Neighbors K (mean_k_star)")
    ax.set_ylabel("Validation Macro-5 minFDE (m)")
    ax.set_title("Validation: N2 Price Grid vs Baselines")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # Right: Test Macro-5 minFDE vs Test K_nonstat (Stage 2 3-seed mean ± std)
    ax2 = axes[1]
    arm_styles = {
        "B0_A0": ("#d62728", "s", "B0_A0 (Top-p=0.9)"),
        "B1_full": ("#2ca02c", "^", "B1_full (p=1.0)"),
        "N2_0": ("#ff7f0e", "D", "N2_0 (λ=0)"),
        "N2_star": ("#1f77b4", "o", "N2_star (λ*=0.003)"),
    }
    for arm, (col, mk, lbl) in arm_styles.items():
        ms = summary["macro5"][arm]["mean_std"]
        xk = ms["K_nonstat"]["mean"]
        xerr = ms["K_nonstat"]["std"]
        yf = ms["minFDE"]["mean"]
        yerr = ms["minFDE"]["std"]
        zn = ms["Z_nonstat"]["mean"] * 100.0
        ax2.errorbar([xk], [yf], xerr=[xerr], yerr=[yerr], fmt=mk, color=col, ms=8, capsize=4, lw=1.6, label=lbl)
        ax2.annotate(f"{arm}\n(K={xk:.2f}, Z={zn:.1f}%)", (xk, yf), xytext=(-10, 10),
                     textcoords="offset points", fontsize=8, color=col)

    ax2.set_xlabel("Test Non-Stationary Retained Neighbors K_nonstat")
    ax2.set_ylabel("Test Macro-5 minFDE (m)")
    ax2.set_title("Test (5-Fold, 3 Seeds): K vs minFDE")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main() -> None:
    lam_val = json.loads((OUT_DIR / "LAMBDA_GRID_VAL.json").read_text(encoding="utf-8"))
    runs, diag = _load_stage2_runs()
    mc_report = _compute_mc_report(runs, diag)
    (OUT_DIR / "MC_N2.json").write_text(json.dumps(mc_report, indent=2) + "\n", encoding="utf-8")
    print(f"MC_N2_ALL_PASS={mc_report['all_pass']} MC7_rel_diff={mc_report['MC7']['rel_diff']:.5f}")
    if not mc_report["all_pass"]:
        print(json.dumps(mc_report, indent=2))
        raise SystemExit("Manipulation check or integrity failed! Stopping before verdicts.")

    summary = _summarize_runs(runs)
    (OUT_DIR / "N2_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    mech_univ = _compute_univ_mech_and_verdicts(runs, summary, lam_val)
    (OUT_DIR / "N2_MECH_UNIV.json").write_text(json.dumps(mech_univ, indent=2) + "\n", encoding="utf-8")

    _plot_k_vs_acc(lam_val, runs, summary, OUT_DIR / "K_VS_ACC.png")

    # Concise console summary
    print("\n=== STAGE 2 MACRO-5 RESULTS (3-seed mean ± std) ===")
    for arm in ARMS:
        ms = summary["macro5"][arm]["mean_std"]
        print(
            f"{arm:8s} minFDE={ms['minFDE']['mean']:.4f}±{ms['minFDE']['std']:.4f} "
            f"minADE={ms['minADE']['mean']:.4f} J_cov={ms['J_cov']['mean']*100:.2f}% "
            f"K_ns={ms['K_nonstat']['mean']:.3f}/{ms['pool_av_nonstat']['mean']:.3f} "
            f"Z_ns={ms['Z_nonstat']['mean']*100:.2f}%"
        )
    print("\n=== PRIMARY VERDICTS (§7) ===")
    print(json.dumps(mech_univ["verdicts"], indent=2))


if __name__ == "__main__":
    main()

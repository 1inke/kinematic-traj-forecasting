"""Full statistical & mechanism analysis for EXP-DEMO-FAIR (111 runs across 5 folds x 3 seeds)."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
OUT_DIR = EXP_DIR / "outputs"

FOLDS = ("univ", "zara02", "zara01", "hotel", "eth")
FOLDS_NO_ETH = ("univ", "zara02", "zara01", "hotel")
MAIN7_ARMS = ("R_ART", "R_D0", "S_D0", "S_D0_wide", "S_D1", "S_D1_byp", "H_D1")
ALL8_ARMS = ("R_ART", "R_D0", "S_D0", "S_D0_wide", "S_D1", "S_D1_byp", "H_D1", "S_D1_noaux")
SOCIAL_ARMS = ("S_D0", "S_D0_wide", "S_D1", "S_D1_byp", "S_D1_noaux")
STATE_ARMS = ("S_D1", "S_D1_byp", "H_D1", "S_D1_noaux")
SEEDS = (42, 43, 44)
BOOT_DRAWS = 2000
BOOT_SEED = 20261201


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


def _find_run_dir(fold: str, arm: str, seed: int) -> Path | None:
    name = f"{fold}_{arm}_s{seed}"
    candidates = [
        OUT_DIR / "kaggle_k4_raw" / "df_k4_results" / "runs" / name,
        OUT_DIR / "kaggle_k4" / "runs" / name,
        OUT_DIR / "colab_eth" / "runs" / name,
    ]
    for p in candidates:
        if (p / "RESULT.json").is_file():
            return p
    return None


def _load_all_runs() -> tuple[dict, list[str]]:
    runs: dict[tuple[str, str, int], dict[str, Any]] = {}
    errors: list[str] = []

    for fold in FOLDS:
        f_arms = ALL8_ARMS if fold in ("univ", "zara02") else MAIN7_ARMS
        for arm in f_arms:
            for seed in SEEDS:
                rdir = _find_run_dir(fold, arm, seed)
                if rdir is None:
                    errors.append(f"Missing run dir for {fold}_{arm}_s{seed}")
                    continue
                res = json.loads((rdir / "RESULT.json").read_text(encoding="utf-8"))
                if res.get("status") != "PASS":
                    errors.append(f"Non-PASS status in {rdir.name}: {res.get('status')}")

                mfile = rdir / "METRICS.npz"
                if not mfile.is_file():
                    errors.append(f"Missing METRICS.npz in {rdir.name}")
                    continue
                if sha256(mfile.read_bytes()).hexdigest() != res.get("metrics_sha256"):
                    errors.append(f"METRICS SHA mismatch in {rdir.name}")
                met = dict(np.load(mfile, allow_pickle=False))

                u1_tm = None
                u1_sh = None
                if arm in STATE_ARMS:
                    tm_file = rdir / "U1_TIME_MEAN.npz"
                    sh_file = rdir / "U1_SHUFFLE.npz"
                    if not tm_file.is_file() or not sh_file.is_file():
                        errors.append(f"Missing U1 files in {rdir.name}")
                    else:
                        if sha256(tm_file.read_bytes()).hexdigest() != res.get("u1_time_mean_sha256"):
                            errors.append(f"U1_TIME_MEAN SHA mismatch in {rdir.name}")
                        if sha256(sh_file.read_bytes()).hexdigest() != res.get("u1_shuffle_sha256"):
                            errors.append(f"U1_SHUFFLE SHA mismatch in {rdir.name}")
                        u1_tm = dict(np.load(tm_file, allow_pickle=False))
                        u1_sh = dict(np.load(sh_file, allow_pickle=False))
                        if not np.array_equal(met["window_keys"], u1_tm["window_keys"]):
                            errors.append(f"window_keys mismatch METRICS vs U1_TIME_MEAN in {rdir.name}")
                        if not np.array_equal(met["window_keys"], u1_sh["window_keys"]):
                            errors.append(f"window_keys mismatch METRICS vs U1_SHUFFLE in {rdir.name}")

                runs[(fold, arm, seed)] = {"res": res, "met": met, "u1_tm": u1_tm, "u1_sh": u1_sh}

    # Verify cross-arm & cross-seed window_keys alignment per fold
    for fold in FOLDS:
        f_arms = ALL8_ARMS if fold in ("univ", "zara02") else MAIN7_ARMS
        ref = runs[(fold, f_arms[0], SEEDS[0])]["met"]["window_keys"]
        for arm in f_arms:
            for seed in SEEDS:
                cur = runs[(fold, arm, seed)]["met"]["window_keys"]
                if not np.array_equal(ref, cur):
                    errors.append(f"Fold {fold} window_keys mismatch: {arm}_s{seed}")

    return runs, errors


def _compute_mcs(runs: dict, integrity_errors: list[str]) -> dict[str, Any]:
    preflight = json.loads((OUT_DIR / "LOCAL_PREFLIGHT_MC1_MC2.json").read_text(encoding="utf-8"))

    # MC2 live check on decoder_parameters
    sd1_dec = runs[("univ", "S_D1", 42)]["res"]["decoder_parameters"]
    sd0w_dec = runs[("univ", "S_D0_wide", 42)]["res"]["decoder_parameters"]
    mc2_rel = abs(sd0w_dec - sd1_dec) / max(sd1_dec, 1)
    mc2_pass = bool(preflight["MC2"]["pass"] and mc2_rel <= 0.05)

    # MC3 social context neighbor tokens
    mc3_table: dict[str, Any] = {}
    mc3_pass = True
    for fold in FOLDS:
        mc3_table[fold] = {}
        for arm in SOCIAL_ARMS:
            if (fold, arm, 42) not in runs:
                continue
            has_r = float(np.mean([runs[(fold, arm, s)]["res"]["test_summary"]["has_nb_tok_rate"] for s in SEEDS]))
            cnt_r = float(np.mean([runs[(fold, arm, s)]["res"]["test_summary"]["mean_nb_tok_count"] for s in SEEDS]))
            mc3_table[fold][arm] = {"has_nb_tok_rate": has_r, "mean_nb_tok_count": cnt_r}
            if fold == "univ" and has_r < 0.50:
                mc3_pass = False

    # MC4 mean_k_star within <= 15% of R_ART
    mc4_table: dict[str, Any] = {}
    mc4_violations: list[str] = []
    for fold in FOLDS:
        r_k = float(np.mean([runs[(fold, "R_ART", s)]["res"]["test_summary"]["mean_k_star"] for s in SEEDS]))
        mc4_table[fold] = {"R_ART_k": r_k, "arms": {}}
        f_arms = ALL8_ARMS if fold in ("univ", "zara02") else MAIN7_ARMS
        for arm in f_arms:
            a_k = float(np.mean([runs[(fold, arm, s)]["res"]["test_summary"]["mean_k_star"] for s in SEEDS]))
            rel = abs(a_k - r_k) / max(r_k, 1e-12)
            mc4_table[fold]["arms"][arm] = {"mean_k_star": a_k, "rel_diff_vs_R_ART": float(rel)}
            if rel > 0.15:
                mc4_violations.append(f"{fold}_{arm}: rel_diff={rel:.4f} ({a_k:.3f} vs {r_k:.3f})")

    mc4_macro: dict[str, Any] = {}
    r_k_mac = float(np.mean([mc4_table[f]["R_ART_k"] for f in FOLDS]))
    for arm in MAIN7_ARMS:
        a_k_mac = float(np.mean([mc4_table[f]["arms"][arm]["mean_k_star"] for f in FOLDS]))
        rel_m = abs(a_k_mac - r_k_mac) / max(r_k_mac, 1e-12)
        mc4_macro[arm] = {"mean_k_star": a_k_mac, "rel_diff_vs_R_ART": float(rel_m)}
        if rel_m > 0.15:
            mc4_violations.append(f"macro5_{arm}: rel_diff={rel_m:.4f}")

    # MC5 S_D1_byp res_rms_ratio < 0.05
    mc5_table: dict[str, Any] = {}
    mc5_pass = True
    for fold in FOLDS:
        vals = [float(runs[(fold, "S_D1_byp", s)]["res"]["test_summary"]["res_rms_ratio"]) for s in SEEDS]
        m = float(np.mean(vals))
        mc5_table[fold] = {"mean": m, "by_seed": vals}
        if m >= 0.05:
            mc5_pass = False
    mc5_macro = float(np.mean([mc5_table[f]["mean"] for f in FOLDS]))

    # MC6 finite training losses & final-epoch reg <= 1.2 * R_D0
    mc6_nonfinite: list[str] = []
    mc6_reg_violations: list[dict[str, Any]] = []
    mc6_max_ratio = 0.0
    for (fold, arm, seed), d in sorted(runs.items()):
        hist = d["res"].get("history", [])
        if len(hist) != 40:
            mc6_nonfinite.append(f"{fold}_{arm}_s{seed}: epochs={len(hist)}")
            continue
        for row in hist:
            if not np.isfinite(row["loss"]) or not np.isfinite(row["reg"]):
                mc6_nonfinite.append(f"{fold}_{arm}_s{seed} ep{row['epoch']}: loss={row['loss']} reg={row['reg']}")
        reg_fin = float(hist[-1]["reg"])
        reg_r_d0 = float(runs[(fold, "R_D0", seed)]["res"]["history"][-1]["reg"])
        ratio = reg_fin / max(reg_r_d0, 1e-12)
        mc6_max_ratio = max(mc6_max_ratio, ratio)
        if ratio > 1.2:
            mc6_reg_violations.append({
                "run": f"{fold}_{arm}_s{seed}",
                "reg_final": reg_fin,
                "R_D0_reg_final": reg_r_d0,
                "ratio": float(ratio),
            })

    mc6_pass = bool(len(mc6_nonfinite) == 0 and len(mc6_reg_violations) == 0)
    mc4_pass = bool(len(mc4_violations) == 0)
    integrity_pass = bool(len(runs) == 111 and len(integrity_errors) == 0)

    return {
        "integrity": {"loaded_runs": len(runs), "expected_runs": 111, "errors": integrity_errors, "pass": integrity_pass},
        "MC1": preflight["MC1"],
        "MC2": {
            "S_D1_decoder_params": sd1_dec,
            "S_D0_wide_decoder_params": sd0w_dec,
            "rel_diff": float(mc2_rel),
            "threshold": 0.05,
            "pass": mc2_pass,
        },
        "MC3": {"per_fold": mc3_table, "univ_threshold": 0.50, "pass": mc3_pass},
        "MC4": {
            "per_fold": mc4_table,
            "macro5": mc4_macro,
            "violations": mc4_violations,
            "frozen_encoder_triggered": not mc4_pass,
            "pass": mc4_pass,
        },
        "MC5": {"S_D1_byp_res_rms_ratio": mc5_table, "macro5_mean": mc5_macro, "threshold": 0.05, "pass": mc5_pass},
        "MC6": {
            "checked_runs": len(runs),
            "nonfinite_issues": mc6_nonfinite,
            "max_reg_ratio_vs_R_D0": float(mc6_max_ratio),
            "reg_violations_gt_1p2": mc6_reg_violations,
            "threshold": 1.2,
            "pass": mc6_pass,
        },
        "all_pass": bool(integrity_pass and preflight["MC1_all_pass"] and mc2_pass and mc3_pass and mc4_pass and mc5_pass and mc6_pass),
    }


def _paired_comparison(
    runs: dict,
    arm: str,
    base: str,
    fold_list: tuple[str, ...],
    fold_draws: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    fold_submasks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    per_fold: dict[str, Any] = {}
    bt_rel_fde_l: list[np.ndarray] = []
    bt_rel_ade_l: list[np.ndarray] = []
    bt_arm_fde_l: list[np.ndarray] = []
    bt_base_fde_l: list[np.ndarray] = []
    bt_jcov_pp_l: list[np.ndarray] = []

    noeth_rel_fde_l: list[np.ndarray] = []
    noeth_rel_ade_l: list[np.ndarray] = []
    noeth_jcov_pp_l: list[np.ndarray] = []

    for fold in fold_list:
        units, inv_full, counts_full = fold_draws[fold]
        if fold_submasks is None:
            mask = np.ones(len(runs[(fold, base, 42)]["met"]["minFDE"]), dtype=bool)
            inv, counts, u_cnt = inv_full, counts_full, len(units)
        else:
            mask = fold_submasks[fold]
            if not mask.any():
                per_fold[fold] = {"windows": 0, "tracks": 0}
                continue
            tr_sub = runs[(fold, base, 42)]["met"]["tracks"][mask]
            u_sub, inv, counts = _cluster_draws(tr_sub, n_boot=BOOT_DRAWS, seed=BOOT_SEED + 300 + FOLDS.index(fold))
            u_cnt = len(u_sub)

        a_fde_s = [runs[(fold, arm, s)]["met"]["minFDE"][mask].astype(np.float64) for s in SEEDS]
        b_fde_s = [runs[(fold, base, s)]["met"]["minFDE"][mask].astype(np.float64) for s in SEEDS]
        a_ade_s = [runs[(fold, arm, s)]["met"]["minADE"][mask].astype(np.float64) for s in SEEDS]
        b_ade_s = [runs[(fold, base, s)]["met"]["minADE"][mask].astype(np.float64) for s in SEEDS]
        a_cov_s = [runs[(fold, arm, s)]["met"]["J_cov"][mask].astype(np.float64) for s in SEEDS]
        b_cov_s = [runs[(fold, base, s)]["met"]["J_cov"][mask].astype(np.float64) for s in SEEDS]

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
        pt_gade, ci_gade, bt_gade = _bootstrap_ratio(b_ade - a_ade, b_ade, inv, counts, 100.0)
        pt_djcov, ci_djcov, bt_djcov = _bootstrap_ratio(a_cov - b_cov, ones, inv, counts, 100.0)

        by_seed_fde = [float(100.0 * (bv.mean() - av.mean()) / max(bv.mean(), 1e-12)) for av, bv in zip(a_fde_s, b_fde_s)]
        rescue_s = [float(((av > 0.5) & (bv < 0.5)).mean() * 100.0) for av, bv in zip(a_cov_s, b_cov_s)]
        lost_s = [float(((av < 0.5) & (bv > 0.5)).mean() * 100.0) for av, bv in zip(a_cov_s, b_cov_s)]
        net_s = [r - l for r, l in zip(rescue_s, lost_s)]

        per_fold[fold] = {
            "windows": int(mask.sum()),
            "tracks": int(u_cnt),
            "arm_minFDE": pt_afde,
            "base_minFDE": pt_bfde,
            "minFDE_gain_pct": pt_gfde,
            "minFDE_ci95_pct": ci_gfde,
            "minFDE_by_seed_gain_pct": by_seed_fde,
            "arm_minADE": float(a_ade.mean()),
            "base_minADE": float(b_ade.mean()),
            "minADE_gain_pct": pt_gade,
            "minADE_ci95_pct": ci_gade,
            "arm_J_cov": float(a_cov.mean()),
            "base_J_cov": float(b_cov.mean()),
            "J_cov_diff_pp": pt_djcov,
            "J_cov_ci95_pp": ci_djcov,
            "rescue_pp_mean": float(np.mean(rescue_s)),
            "lost_pp_mean": float(np.mean(lost_s)),
            "net_rescue_pp_mean": float(np.mean(net_s)),
        }
        bt_rel_fde_l.append(bt_gfde)
        bt_rel_ade_l.append(bt_gade)
        bt_arm_fde_l.append(bt_afde)
        bt_base_fde_l.append(bt_bfde)
        bt_jcov_pp_l.append(bt_djcov)
        if fold in FOLDS_NO_ETH:
            noeth_rel_fde_l.append(bt_gfde)
            noeth_rel_ade_l.append(bt_gade)
            noeth_jcov_pp_l.append(bt_djcov)

    def _agg(fl, rel_fde_l, rel_ade_l, jcov_l):
        valid_fl = [f for f in fl if per_fold.get(f, {}).get("windows", 0) > 0]
        if not valid_fl:
            return {}
        # §7.1: five-fold macro is equal-weight mean of per-fold gains
        pt_fde = float(np.mean([per_fold[f]["minFDE_gain_pct"] for f in valid_fl]))
        bt_fde = np.mean(rel_fde_l, axis=0)
        pt_ade = float(np.mean([per_fold[f]["minADE_gain_pct"] for f in valid_fl]))
        bt_ade = np.mean(rel_ade_l, axis=0)
        pt_cov = float(np.mean([per_fold[f]["J_cov_diff_pp"] for f in valid_fl]))
        bt_cov = np.mean(jcov_l, axis=0)

        a_mac_fde = float(np.mean([per_fold[f]["arm_minFDE"] for f in valid_fl]))
        b_mac_fde = float(np.mean([per_fold[f]["base_minFDE"] for f in valid_fl]))
        ratio_mac = float(100.0 * (b_mac_fde - a_mac_fde) / max(b_mac_fde, 1e-12))

        seed_fold_avg = [
            float(np.mean([per_fold[f]["minFDE_by_seed_gain_pct"][si] for f in valid_fl]))
            for si in range(len(SEEDS))
        ]
        return {
            "folds": list(valid_fl),
            "arm_minFDE_macro": a_mac_fde,
            "base_minFDE_macro": b_mac_fde,
            "minFDE_gain_pct": pt_fde,
            "minFDE_ci95_pct": _ci95(bt_fde),
            "minFDE_ratio_of_macro_gain_pct": ratio_mac,
            "minFDE_by_seed_gain_pct": seed_fold_avg,
            "seed_positive_count": int(sum(x > 0 for x in seed_fold_avg)),
            "minADE_gain_pct": pt_ade,
            "minADE_ci95_pct": _ci95(bt_ade),
            "J_cov_diff_pp": pt_cov,
            "J_cov_ci95_pp": _ci95(bt_cov),
            "rescue_pp_mean": float(np.mean([per_fold[f]["rescue_pp_mean"] for f in valid_fl])),
            "lost_pp_mean": float(np.mean([per_fold[f]["lost_pp_mean"] for f in valid_fl])),
            "net_rescue_pp_mean": float(np.mean([per_fold[f]["net_rescue_pp_mean"] for f in valid_fl])),
        }

    out: dict[str, Any] = {"arm": arm, "base": base, "per_fold": per_fold}
    if len(fold_list) == 5:
        out["macro5"] = _agg(FOLDS, bt_rel_fde_l, bt_rel_ade_l, bt_jcov_pp_l)
        out["macro4_no_eth"] = _agg(FOLDS_NO_ETH, noeth_rel_fde_l, noeth_rel_ade_l, noeth_jcov_pp_l)
        # Window-weighted pooled across all 5 folds (§8.3)
        valid_pool = [f for f in FOLDS if per_fold.get(f, {}).get("windows", 0) > 0]
        tot_w = sum(per_fold[f]["windows"] for f in valid_pool)
        pool_a = sum(per_fold[f]["arm_minFDE"] * per_fold[f]["windows"] for f in valid_pool) / max(tot_w, 1)
        pool_b = sum(per_fold[f]["base_minFDE"] * per_fold[f]["windows"] for f in valid_pool) / max(tot_w, 1)
        out["pooled_window_weighted"] = {
            "total_windows": tot_w,
            "arm_minFDE": float(pool_a),
            "base_minFDE": float(pool_b),
            "minFDE_gain_pct": float(100.0 * (pool_b - pool_a) / max(pool_b, 1e-12)),
        }
    else:
        out["macro_subset"] = _agg(fold_list, bt_rel_fde_l, bt_rel_ade_l, bt_jcov_pp_l)
    return out


def _u1_ablation(
    runs: dict,
    arm: str,
    fold_list: tuple[str, ...],
    fold_draws: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    key_name: str,  # "u1_tm" or "u1_sh"
    fold_submasks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    per_fold: dict[str, Any] = {}
    bt_deg_l: list[np.ndarray] = []
    noeth_deg_l: list[np.ndarray] = []

    for fold in fold_list:
        units, inv_full, counts_full = fold_draws[fold]
        if fold_submasks is None:
            mask = np.ones(len(runs[(fold, arm, 42)]["met"]["minFDE"]), dtype=bool)
            inv, counts = inv_full, counts_full
        else:
            mask = fold_submasks[fold]
            tr_sub = runs[(fold, arm, 42)]["met"]["tracks"][mask]
            _, inv, counts = _cluster_draws(tr_sub, n_boot=BOOT_DRAWS, seed=BOOT_SEED + 400)

        norm_s = [runs[(fold, arm, s)]["met"]["minFDE"][mask].astype(np.float64) for s in SEEDS]
        abl_s = [runs[(fold, arm, s)][key_name]["minFDE"][mask].astype(np.float64) for s in SEEDS]
        norm = np.mean(norm_s, axis=0)
        abl = np.mean(abl_s, axis=0)

        # Positive = ablation worsened minFDE (larger error than normal)
        pt_deg, ci_deg, bt_deg = _bootstrap_ratio(abl - norm, norm, inv, counts, 100.0)
        by_seed = [float(100.0 * (av.mean() - nv.mean()) / max(nv.mean(), 1e-12)) for nv, av in zip(norm_s, abl_s)]

        n_ade = np.mean([runs[(fold, arm, s)]["met"]["minADE"][mask].astype(np.float64) for s in SEEDS], axis=0)
        a_ade = np.mean([runs[(fold, arm, s)][key_name]["minADE"][mask].astype(np.float64) for s in SEEDS], axis=0)
        pt_ade_deg, ci_ade_deg, _ = _bootstrap_ratio(a_ade - n_ade, n_ade, inv, counts, 100.0)

        per_fold[fold] = {
            "normal_minFDE": float(norm.mean()),
            "ablated_minFDE": float(abl.mean()),
            "minFDE_degrad_pct": pt_deg,
            "minFDE_degrad_ci95_pct": ci_deg,
            "by_seed_degrad_pct": by_seed,
            "minADE_degrad_pct": pt_ade_deg,
            "minADE_degrad_ci95_pct": ci_ade_deg,
        }
        bt_deg_l.append(bt_deg)
        if fold in FOLDS_NO_ETH:
            noeth_deg_l.append(bt_deg)

    out: dict[str, Any] = {"arm": arm, "ablation": key_name, "per_fold": per_fold}
    if len(fold_list) == 5:
        out["macro5"] = {
            "minFDE_degrad_pct": float(np.mean([per_fold[f]["minFDE_degrad_pct"] for f in FOLDS])),
            "minFDE_degrad_ci95_pct": _ci95(np.mean(bt_deg_l, axis=0)),
            "by_seed_macro5_pct": [
                float(np.mean([per_fold[f]["by_seed_degrad_pct"][si] for f in FOLDS]))
                for si in range(len(SEEDS))
            ],
        }
        out["macro4_no_eth"] = {
            "minFDE_degrad_pct": float(np.mean([per_fold[f]["minFDE_degrad_pct"] for f in FOLDS_NO_ETH])),
            "minFDE_degrad_ci95_pct": _ci95(np.mean(noeth_deg_l, axis=0)),
        }
    else:
        out["macro_subset"] = {
            "minFDE_degrad_pct": float(np.mean([per_fold[f]["minFDE_degrad_pct"] for f in fold_list])),
            "minFDE_degrad_ci95_pct": _ci95(np.mean(bt_deg_l, axis=0)),
        }
    return out


def main() -> None:
    runs, errors = _load_all_runs()
    mc_report = _compute_mcs(runs, errors)
    (OUT_DIR / "MC_DEMO_FAIR.json").write_text(json.dumps(mc_report, indent=2) + "\n", encoding="utf-8")
    print(
        f"DEMO_FAIR_INTEGRITY={mc_report['integrity']['loaded_runs']}/111 "
        f"ALL_MC_PASS={mc_report['all_pass']} "
        f"MC4_frozen_triggered={mc_report['MC4']['frozen_encoder_triggered']}"
    )

    fold_tracks = {fold: _fold_track_stats(runs[(fold, "R_ART", 42)]["met"]["tracks"]) for fold in FOLDS}
    fold_draws = {
        fold: _cluster_draws(runs[(fold, "R_ART", 42)]["met"]["tracks"], n_boot=BOOT_DRAWS, seed=BOOT_SEED + i)
        for i, fold in enumerate(FOLDS)
    }

    # Per-arm per-fold per-seed & mean/std summary
    metric_keys = [
        "minFDE", "minADE", "J_cov", "J_cont", "eff_good_clusters",
        "speed_p95", "acc_mean", "acc_p95", "jerk_mean", "jerk_p95", "mean_k_star",
    ]
    per_arm_fold_seed: dict[str, Any] = {}
    per_arm_fold_mean: dict[str, Any] = {}
    for arm in ALL8_ARMS:
        per_arm_fold_seed[arm] = {}
        per_arm_fold_mean[arm] = {}
        for fold in FOLDS:
            if (fold, arm, 42) not in runs:
                continue
            per_arm_fold_seed[arm][fold] = {}
            rows = []
            for seed in SEEDS:
                d = runs[(fold, arm, seed)]
                met = d["met"]
                ts = d["res"]["test_summary"]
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
                    "mean_k_star": float(ts["mean_k_star"]),
                    "has_nb_tok_rate": ts.get("has_nb_tok_rate"),
                    "mean_nb_tok_count": ts.get("mean_nb_tok_count"),
                    "res_rms_ratio": ts.get("res_rms_ratio"),
                    "elapsed_sec": float(d["res"]["elapsed_sec"]),
                }
                per_arm_fold_seed[arm][fold][str(seed)] = row
                rows.append(row)
            per_arm_fold_mean[arm][fold] = {
                k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=0))}
                for k in metric_keys
            }

    macro5_arms: dict[str, Any] = {}
    macro4_arms: dict[str, Any] = {}
    pooled_arms: dict[str, Any] = {}
    tot_w = sum(fold_tracks[f]["windows"] for f in FOLDS)
    for arm in MAIN7_ARMS:
        for dst, fl in ((macro5_arms, FOLDS), (macro4_arms, FOLDS_NO_ETH)):
            s_vals = {
                str(sd): {
                    k: float(np.mean([per_arm_fold_seed[arm][f][str(sd)][k] for f in fl]))
                    for k in metric_keys
                }
                for sd in SEEDS
            }
            dst[arm] = {
                "per_seed": s_vals,
                "mean_std": {
                    k: {
                        "mean": float(np.mean([s_vals[str(sd)][k] for sd in SEEDS])),
                        "std": float(np.std([s_vals[str(sd)][k] for sd in SEEDS], ddof=0)),
                    }
                    for k in metric_keys
                },
            }
        pooled_arms[arm] = {
            k: float(sum(per_arm_fold_mean[arm][f][k]["mean"] * fold_tracks[f]["windows"] for f in FOLDS) / max(tot_w, 1))
            for k in ("minFDE", "minADE", "J_cov")
        }

    # Primary & explanatory pairings
    pairings: dict[str, Any] = {
        "G1_S_D1_vs_S_D0": _paired_comparison(runs, "S_D1", "S_D0", FOLDS, fold_draws),
        "G2_S_D1_vs_S_D0_wide": _paired_comparison(runs, "S_D1", "S_D0_wide", FOLDS, fold_draws),
        "S_D1_vs_S_D1_byp": _paired_comparison(runs, "S_D1", "S_D1_byp", FOLDS, fold_draws),
        "S_D1_vs_H_D1": _paired_comparison(runs, "S_D1", "H_D1", FOLDS, fold_draws),
        "S_D0_vs_R_D0": _paired_comparison(runs, "S_D0", "R_D0", FOLDS, fold_draws),
        "S_D0_wide_vs_S_D0": _paired_comparison(runs, "S_D0_wide", "S_D0", FOLDS, fold_draws),
        "S_D1_vs_S_D1_noaux_uz": _paired_comparison(runs, "S_D1", "S_D1_noaux", ("univ", "zara02"), fold_draws),
    }
    for arm in ("R_D0", "S_D0", "S_D0_wide", "S_D1", "S_D1_byp", "H_D1"):
        pairings[f"{arm}_vs_R_ART"] = _paired_comparison(runs, arm, "R_ART", FOLDS, fold_draws)
    pairings["S_D1_noaux_vs_R_ART_uz"] = _paired_comparison(runs, "S_D1_noaux", "R_ART", ("univ", "zara02"), fold_draws)

    # U1 state ablations (time_mean & shuffle_batch)
    u1: dict[str, Any] = {}
    for arm in ("S_D1", "S_D1_byp", "H_D1"):
        u1[f"{arm}_time_mean"] = _u1_ablation(runs, arm, FOLDS, fold_draws, "u1_tm")
        u1[f"{arm}_shuffle_batch"] = _u1_ablation(runs, arm, FOLDS, fold_draws, "u1_sh")
    u1["S_D1_noaux_time_mean_uz"] = _u1_ablation(runs, "S_D1_noaux", ("univ", "zara02"), fold_draws, "u1_tm")
    u1["S_D1_noaux_shuffle_batch_uz"] = _u1_ablation(runs, "S_D1_noaux", ("univ", "zara02"), fold_draws, "u1_sh")

    # Subgroups & sensitivities (§7.2, §8.3, §9)
    hard_masks = {f: runs[(f, "R_ART", 42)]["met"]["hard"].astype(bool) for f in FOLDS}
    fast_masks = {f: runs[(f, "R_ART", 42)]["met"]["fast"].astype(bool) for f in FOLDS}
    subgroups = {
        "hard": {
            "G1_S_D1_vs_S_D0": _paired_comparison(runs, "S_D1", "S_D0", FOLDS, fold_draws, hard_masks),
            "G2_S_D1_vs_S_D0_wide": _paired_comparison(runs, "S_D1", "S_D0_wide", FOLDS, fold_draws, hard_masks),
            "S_D1_vs_S_D1_byp": _paired_comparison(runs, "S_D1", "S_D1_byp", FOLDS, fold_draws, hard_masks),
            "S_D1_vs_H_D1": _paired_comparison(runs, "S_D1", "H_D1", FOLDS, fold_draws, hard_masks),
        },
        "fast": {
            "G1_S_D1_vs_S_D0": _paired_comparison(runs, "S_D1", "S_D0", FOLDS, fold_draws, fast_masks),
            "G2_S_D1_vs_S_D0_wide": _paired_comparison(runs, "S_D1", "S_D0_wide", FOLDS, fold_draws, fast_masks),
        },
    }

    # univ recording sensitivity (students001 vs students003) & nb_tok stratification for G1
    univ_recs = runs[("univ", "R_ART", 42)]["met"]["recordings"]
    univ_sens: dict[str, Any] = {}
    for tag in ("students001", "students003"):
        umask = {"univ": np.asarray([tag in str(r) for r in univ_recs], dtype=bool)}
        univ_sens[tag] = {
            "G1_S_D1_vs_S_D0": _paired_comparison(runs, "S_D1", "S_D0", ("univ",), fold_draws, umask)["per_fold"]["univ"],
            "G2_S_D1_vs_S_D0_wide": _paired_comparison(runs, "S_D1", "S_D0_wide", ("univ",), fold_draws, umask)["per_fold"]["univ"],
            "S_D1_vs_S_D1_byp": _paired_comparison(runs, "S_D1", "S_D1_byp", ("univ",), fold_draws, umask)["per_fold"]["univ"],
            "S_D1_vs_H_D1": _paired_comparison(runs, "S_D1", "H_D1", ("univ",), fold_draws, umask)["per_fold"]["univ"],
            "S_D1_vs_R_ART": _paired_comparison(runs, "S_D1", "R_ART", ("univ",), fold_draws, umask)["per_fold"]["univ"],
            "U1_S_D1_time_mean": _u1_ablation(runs, "S_D1", ("univ",), fold_draws, "u1_tm", umask)["per_fold"]["univ"],
        }

    # nb_tok stratification (§9) for G1 (S_D1 vs S_D0): nb_tok_cnt >= 1 vs == 0
    nb_has_masks = {f: (runs[(f, "S_D0", 42)]["met"]["nb_tok_cnt"] >= 1.0) for f in FOLDS}
    nb_zero_masks = {f: (runs[(f, "S_D0", 42)]["met"]["nb_tok_cnt"] < 1.0) for f in FOLDS}
    nb_tok_strat = {
        "has_nb_tok_ge_1": _paired_comparison(runs, "S_D1", "S_D0", FOLDS, fold_draws, nb_has_masks),
        "no_nb_tok_eq_0": _paired_comparison(runs, "S_D1", "S_D0", FOLDS, fold_draws, nb_zero_masks),
    }

    # §9 last-5-epoch validation trajectory check on univ & zara02
    val_tail_diag: dict[str, Any] = {}
    for fold in ("univ", "zara02"):
        val_tail_diag[fold] = {}
        for arm in ALL8_ARMS:
            ep35 = float(np.mean([next(r["val_minFDE"] for r in runs[(fold, arm, s)]["res"]["history"] if r["epoch"] == 35) for s in SEEDS]))
            ep40 = float(np.mean([next(r["val_minFDE"] for r in runs[(fold, arm, s)]["res"]["history"] if r["epoch"] == 40) for s in SEEDS]))
            val_tail_diag[fold][arm] = {"val_minFDE_ep35": ep35, "val_minFDE_ep40": ep40, "drop_35_to_40": float(ep35 - ep40)}

    # Pre-registered §7 Verdicts
    g1_m = pairings["G1_S_D1_vs_S_D0"]["macro5"]
    g1_u = pairings["G1_S_D1_vs_S_D0"]["per_fold"]["univ"]
    g1_pass = bool(g1_m["minFDE_gain_pct"] >= 1.0 and g1_m["minFDE_ci95_pct"][0] > 0.0 and g1_u["minFDE_ci95_pct"][0] > -1.0)

    g2_m = pairings["G2_S_D1_vs_S_D0_wide"]["macro5"]
    g2_pass = bool(g2_m["minFDE_ci95_pct"][0] > 0.0)

    u1_tm_m = u1["S_D1_time_mean"]["macro5"]
    u1_sh_m = u1["S_D1_shuffle_batch"]["macro5"]
    u1_pass = bool(u1_tm_m["minFDE_degrad_pct"] >= 0.5)
    u1_clean_pass = bool(u1_pass and u1_sh_m["minFDE_degrad_pct"] >= 0.5)

    byp_m = pairings["S_D1_vs_S_D1_byp"]["macro5"]
    hd1_m = pairings["S_D1_vs_H_D1"]["macro5"]
    s_vs_r_m = pairings["S_D0_vs_R_D0"]["macro5"]

    if g1_pass and g2_pass and u1_pass:
        decision_7_3 = "SOCIAL_DEMO_ESTABLISHED_PROCEED_Q2"
    elif g1_pass and (not g2_pass):
        decision_7_3 = "CAPACITY_GAIN_ONLY_NO_Q2"
    elif (not g1_pass) and (not u1_pass):
        if byp_m["minFDE_gain_pct"] >= 0.5 and byp_m["minFDE_ci95_pct"][0] > 0:
            decision_7_3 = "F1_BYPASS_CONFIRMED_BUT_STATE_NO_HEADROOM_OVER_D0"
        else:
            decision_7_3 = "NO_STATE_HEADROOM_EVEN_WITHOUT_BYPASS_KEEP_SIMPLE_DECODER"
    else:
        decision_7_3 = "MIXED_SEE_DETAILS"

    verdicts = {
        "G1_S_D1_vs_S_D0": {
            "pass": g1_pass,
            "macro5_minFDE_gain_pct": g1_m["minFDE_gain_pct"],
            "macro5_ci95_pct": g1_m["minFDE_ci95_pct"],
            "macro4_no_eth_gain_pct": pairings["G1_S_D1_vs_S_D0"]["macro4_no_eth"]["minFDE_gain_pct"],
            "macro4_ci95_pct": pairings["G1_S_D1_vs_S_D0"]["macro4_no_eth"]["minFDE_ci95_pct"],
            "univ_minFDE_gain_pct": g1_u["minFDE_gain_pct"],
            "univ_ci95_pct": g1_u["minFDE_ci95_pct"],
        },
        "G2_S_D1_vs_S_D0_wide": {
            "pass": g2_pass,
            "macro5_minFDE_gain_pct": g2_m["minFDE_gain_pct"],
            "macro5_ci95_pct": g2_m["minFDE_ci95_pct"],
            "macro4_no_eth_gain_pct": pairings["G2_S_D1_vs_S_D0_wide"]["macro4_no_eth"]["minFDE_gain_pct"],
        },
        "U1_S_D1_state_ablation": {
            "pass_time_mean_ge_0p5": u1_pass,
            "clean_pass_with_shuffle_control": u1_clean_pass,
            "time_mean_macro5_degrad_pct": u1_tm_m["minFDE_degrad_pct"],
            "time_mean_ci95_pct": u1_tm_m["minFDE_degrad_ci95_pct"],
            "shuffle_batch_macro5_degrad_pct": u1_sh_m["minFDE_degrad_pct"],
            "shuffle_batch_ci95_pct": u1_sh_m["minFDE_degrad_ci95_pct"],
        },
        "explanatory": {
            "S_D1_vs_S_D1_byp_macro5_gain_pct": byp_m["minFDE_gain_pct"],
            "S_D1_vs_S_D1_byp_ci95_pct": byp_m["minFDE_ci95_pct"],
            "S_D1_vs_H_D1_macro5_gain_pct": hd1_m["minFDE_gain_pct"],
            "S_D1_vs_H_D1_ci95_pct": hd1_m["minFDE_ci95_pct"],
            "S_D0_vs_R_D0_macro5_gain_pct": s_vs_r_m["minFDE_gain_pct"],
            "S_D0_vs_R_D0_ci95_pct": s_vs_r_m["minFDE_ci95_pct"],
        },
        "decision_7_3": decision_7_3,
    }

    summary = {
        "fold_tracks": fold_tracks,
        "per_arm_fold_seed": per_arm_fold_seed,
        "per_arm_fold_mean": per_arm_fold_mean,
        "macro5": macro5_arms,
        "macro4_no_eth": macro4_arms,
        "pooled_window_weighted": pooled_arms,
        "pairings": pairings,
        "U1": u1,
        "subgroups": subgroups,
        "univ_recording_sensitivity": univ_sens,
        "nb_tok_stratified_G1": nb_tok_strat,
        "val_tail_ep35_to_40": val_tail_diag,
        "verdicts": verdicts,
    }
    (OUT_DIR / "DEMO_FAIR_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== MACRO-5 MAIN7 ARMS (3-seed mean ± std) ===")
    for arm in MAIN7_ARMS:
        ms = macro5_arms[arm]["mean_std"]
        print(
            f"{arm:10s} minFDE={ms['minFDE']['mean']:.4f}±{ms['minFDE']['std']:.4f} "
            f"minADE={ms['minADE']['mean']:.4f} J_cov={ms['J_cov']['mean']*100:.2f}% "
            f"k*={ms['mean_k_star']['mean']:.3f}"
        )
    print("\n=== §7 VERDICTS ===")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()

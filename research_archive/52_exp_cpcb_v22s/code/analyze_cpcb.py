"""EXP-CPCB statistical analysis & manipulation check audit (Phase 52).

Computes:
  - 4-fold primary macro (no eth: hotel, univ, zara01, zara02), 5-fold macro, pooled, per-fold, eth sensitivity
  - Track-cluster bootstrap (2,000x) 95% CI + Seed-level t-distribution 95% CI (t=4.3027 for 3 seeds)
  - H1 (confirmatory: A2_full vs A1B_free_IB) + H2-H9 (exploratory)
  - MC1-MC9 audit table + A0_R_ART vs Phase 48 R_ART (0.3661) MC8 check + univ per-recording breakdown
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

PRIMARY_FOLDS = ("hotel", "univ", "zara01", "zara02")
ALL_FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
SEEDS = (42, 43, 44)
PHASE48_R_ART_5FOLD = 0.3661
T_CRIT_95 = {2: 12.7062, 3: 4.3027, 4: 3.1824, 5: 2.7764}

HYPOTHESES = [
    ("H1_primary", "A2_full", "A1B_free_IB", 2.0, True),
    ("H2_sigma_clean", "A7_no_cal", "A9_sigma_off", 1.0, False),
    ("H2_sigma_ref", "A2_full", "A9_sigma_off", 1.0, False),
    ("H3_regime_cb", "A2_full", "A2S_shared_cb", 1.0, False),
    ("H4_sigma_adapt", "A2_full", "A3_sigma_global", 1.0, False),
    ("H5_sigma_aniso", "A2_full", "A5_sigma_iso", 1.0, False),
    ("H6_pmean", "A2_full", "A4_no_pmean", 1.0, False),
    ("H7_bezier", "A2_full", "A6_direct", 1.0, False),
    ("H8_cal", "A2_full", "A7_no_cal", 1.0, False),
    ("H9_ib_vel_dir", "A1B_free_IB", "A1_free", 1.0, False),
    ("REF_A2_vs_A0", "A2_full", "A0_R_ART", 2.0, False),
    ("REF_A1B_vs_A0", "A1B_free_IB", "A0_R_ART", 2.0, False),
]


def load_run(runs_dir: Path, fold: str, arm: str, seed: int) -> tuple[dict, dict[str, np.ndarray]]:
    rdir = runs_dir / f"{fold}_{arm}_s{seed}"
    res = json.loads((rdir / "RESULT.json").read_text(encoding="utf-8"))
    z = np.load(rdir / "METRICS.npz", allow_pickle=False)
    order = np.argsort(z["window_keys"])
    m = {k: z[k][order] for k in z.files}
    return res, m


def cluster_boot_gain_pct(
    a_vals: np.ndarray, b_vals: np.ndarray, tracks: np.ndarray, B: int = 2000, seed: int = 2026
) -> tuple[float, list[float]]:
    """Positive gain_pct = a has lower error than b: (mean(b) - mean(a)) / mean(b) * 100."""
    uniq, inv = np.unique(tracks, return_inverse=True)
    n_c = len(uniq)
    sa = np.bincount(inv, weights=a_vals, minlength=n_c)
    sb = np.bincount(inv, weights=b_vals, minlength=n_c)
    est = float((sb.sum() - sa.sum()) / max(sb.sum(), 1e-12) * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(B, n_c))
    ba = sa[idx].sum(axis=1)
    bb = sb[idx].sum(axis=1)
    gains = (bb - ba) / np.maximum(bb, 1e-12) * 100.0
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return est, [float(lo), float(hi)]


def seed_t_ci(seed_gains: list[float]) -> tuple[float, list[float]]:
    n = len(seed_gains)
    arr = np.array(seed_gains, dtype=np.float64)
    mean = float(arr.mean())
    if n < 2:
        return mean, [mean, mean]
    se = float(arr.std(ddof=1) / math.sqrt(n))
    t_val = T_CRIT_95.get(n, 2.0)
    return mean, [float(mean - t_val * se), float(mean + t_val * se)]


def classify_verdict(gain: float, ci: list[float], folds_same_sign: int, n_folds: int, thresh: float) -> str:
    lo, hi = ci
    if gain >= thresh and lo > 0 and folds_same_sign >= 3:
        return "SUPPORTED"
    if gain <= -thresh and hi < 0 and folds_same_sign >= 3:
        return "REVERSED"
    if abs(lo) <= 1.0 and abs(hi) <= 1.0:
        return "EQUIVALENT"
    return "INCONCLUSIVE"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    runs_dir = Path(args.runs)
    all_arms = sorted({d.name.split("_", 1)[1].rsplit("_s", 1)[0] for d in runs_dir.iterdir() if d.is_dir()})
    cache: dict[tuple[str, str, int], tuple[dict, dict[str, np.ndarray]]] = {}
    missing = []
    for arm in all_arms:
        for fold in ALL_FOLDS:
            for s in SEEDS:
                rf = runs_dir / f"{fold}_{arm}_s{s}" / "RESULT.json"
                mf = runs_dir / f"{fold}_{arm}_s{s}" / "METRICS.npz"
                if rf.is_file() and mf.is_file():
                    cache[(fold, arm, s)] = load_run(runs_dir, fold, arm, s)
                else:
                    missing.append(f"{fold}_{arm}_s{s}")

    # Per-arm summary across folds
    arm_table: dict[str, dict] = {}
    for arm in all_arms:
        pf = {}
        for fold in ALL_FOLDS:
            runs_f = [cache[(fold, arm, s)][0] for s in SEEDS if (fold, arm, s) in cache]
            if not runs_f:
                continue
            pf[fold] = {
                "minFDE": float(np.mean([r["test_summary"]["minFDE"] for r in runs_f])),
                "minFDE_seeds": [round(r["test_summary"]["minFDE"], 5) for r in runs_f],
                "minADE": float(np.mean([r["test_summary"]["minADE"] for r in runs_f])),
                "Top1_FDE": float(np.mean([r["test_summary"]["Top1_FDE"] for r in runs_f])),
                "J_cov": float(np.mean([r["test_summary"]["J_cov"] for r in runs_f])),
                "lat_ms": float(np.mean([r["decoder_latency_ms_b16_n8"] for r in runs_f])),
                "dec_params": int(runs_f[0]["dec_params"]),
            }
        m4_fde = float(np.mean([pf[f]["minFDE"] for f in PRIMARY_FOLDS if f in pf]))
        m5_fde = float(np.mean([pf[f]["minFDE"] for f in ALL_FOLDS if f in pf]))
        m4_ade = float(np.mean([pf[f]["minADE"] for f in PRIMARY_FOLDS if f in pf]))
        m4_jcov = float(np.mean([pf[f]["J_cov"] for f in PRIMARY_FOLDS if f in pf]))
        arm_table[arm] = {
            "macro4_no_eth_minFDE": m4_fde,
            "macro5_minFDE": m5_fde,
            "macro4_no_eth_minADE": m4_ade,
            "macro4_no_eth_J_cov": m4_jcov,
            "dec_params": pf["univ"]["dec_params"] if "univ" in pf else None,
            "mean_lat_ms": float(np.mean([v["lat_ms"] for v in pf.values()])),
            "per_fold": pf,
        }

    # MC8 check: A0_R_ART 5-fold mean vs Phase 48 R_ART (0.3661)
    mc8 = {}
    if "A0_R_ART" in arm_table:
        a0_m5 = arm_table["A0_R_ART"]["macro5_minFDE"]
        dev_pct = (a0_m5 - PHASE48_R_ART_5FOLD) / PHASE48_R_ART_5FOLD * 100.0
        mc8 = {
            "A0_macro5_minFDE": a0_m5,
            "phase48_R_ART_macro5": PHASE48_R_ART_5FOLD,
            "rel_dev_pct": dev_pct,
            "pass": abs(dev_pct) <= 2.0,
        }

    # Hypotheses H1-H9 (on minFDE and minADE)
    hyp_results = {}
    for hname, arm_a, arm_b, thresh, is_conf in HYPOTHESES:
        if arm_a not in arm_table or arm_b not in arm_table:
            continue
        for metric in ("minFDE", "minADE"):
            per_fold_cmp = {}
            seed_macro4_a, seed_macro4_b = {s: [] for s in SEEDS}, {s: [] for s in SEEDS}
            pool_a_all, pool_b_all, pool_tr_all = [], [], []
            for fold in ALL_FOLDS:
                if not all((fold, arm_a, s) in cache and (fold, arm_b, s) in cache for s in SEEDS):
                    continue
                arr_a = np.mean([cache[(fold, arm_a, s)][1][metric] for s in SEEDS], axis=0)
                arr_b = np.mean([cache[(fold, arm_b, s)][1][metric] for s in SEEDS], axis=0)
                tr = cache[(fold, arm_a, SEEDS[0])][1]["tracks"]
                assert np.array_equal(cache[(fold, arm_a, SEEDS[0])][1]["window_keys"], cache[(fold, arm_b, SEEDS[0])][1]["window_keys"])
                g, ci = cluster_boot_gain_pct(arr_a, arr_b, tr)
                per_fold_cmp[fold] = {"gain_pct": g, "boot_ci": ci, "mean_a": float(arr_a.mean()), "mean_b": float(arr_b.mean())}
                pool_a_all.append(arr_a)
                pool_b_all.append(arr_b)
                pool_tr_all.append(np.array([f"{fold}|{x}" for x in tr]))
                if fold in PRIMARY_FOLDS:
                    for s in SEEDS:
                        seed_macro4_a[s].append(float(cache[(fold, arm_a, s)][1][metric].mean()))
                        seed_macro4_b[s].append(float(cache[(fold, arm_b, s)][1][metric].mean()))

            seed_gains = [
                (float(np.mean(seed_macro4_b[s])) - float(np.mean(seed_macro4_a[s]))) / max(float(np.mean(seed_macro4_b[s])), 1e-12) * 100.0
                for s in SEEDS
            ]
            s_mean, s_ci = seed_t_ci(seed_gains)
            macro4_gain = float(np.mean([per_fold_cmp[f]["gain_pct"] for f in PRIMARY_FOLDS if f in per_fold_cmp]))
            same_sign = sum(1 for f in PRIMARY_FOLDS if f in per_fold_cmp and (per_fold_cmp[f]["gain_pct"] * s_mean > 0))
            pool_g, pool_ci = cluster_boot_gain_pct(
                np.concatenate(pool_a_all), np.concatenate(pool_b_all), np.concatenate(pool_tr_all)
            )
            verdict = classify_verdict(s_mean, s_ci, same_sign, len(PRIMARY_FOLDS), thresh)
            hyp_results[f"{hname}|{metric}"] = {
                "arm_a": arm_a,
                "arm_b": arm_b,
                "confirmatory": is_conf,
                "threshold_pct": thresh,
                "seed_macro4_gain_pct": s_mean,
                "seed_t_ci": s_ci,
                "seed_gains": seed_gains,
                "macro4_mean_of_fold_gains_pct": macro4_gain,
                "folds_same_sign": same_sign,
                "pooled_5fold_gain_pct": pool_g,
                "pooled_5fold_boot_ci": pool_ci,
                "verdict": verdict,
                "per_fold": per_fold_cmp,
            }

    # MC1-MC9 audit summary per arm
    mc_audit = {}
    for arm in all_arms:
        rows = [cache[(f, arm, s)][0] for f in ALL_FOLDS for s in SEEDS if (f, arm, s) in cache]
        mcs = [r["mc_checks"] for r in rows]
        mc9s = [r["mc9_grad_norms"] for r in rows if r.get("mc9_grad_norms")]
        entry: dict = {
            "n_runs": len(rows),
            "min_modes_ever_winner": int(min(m.get("modes_ever_winner", 0) for m in mcs)),
            "min_winner_entropy_bits": float(min(m.get("winner_entropy_bits", 0.0) for m in mcs)),
        }
        if any("cb_max_abs_mean" in m for m in mcs):
            entry["max_cb_abs_mean"] = float(max(m.get("cb_max_abs_mean", 0.0) for m in mcs))
        if any("cb_end_rms_max_dev" in m for m in mcs):
            entry["max_cb_end_rms_dev"] = float(max(m.get("cb_end_rms_max_dev", 0.0) for m in mcs))
        if any("mc4_abs_diff_pp" in m for m in mcs):
            entry["max_mc4_diff_pp"] = float(max(m.get("mc4_abs_diff_pp", 0.0) for m in mcs))
        if any("pmean_end_err_mean_m" in m for m in mcs):
            folds_better = 0
            for f in ALL_FOLDS:
                rs = [cache[(f, arm, s)][0]["mc_checks"] for s in SEEDS if (f, arm, s) in cache]
                if rs and np.mean([x["pmean_end_err_mean_m"] for x in rs]) < np.mean([x["cv_end_err_mean_m"] for x in rs]):
                    folds_better += 1
            entry["mc5_pmean_better_folds"] = folds_better
        if any("sigma_cv_par" in m for m in mcs):
            entry["mean_sigma_cv_par"] = float(np.mean([m["sigma_cv_par"] for m in mcs if "sigma_cv_par" in m]))
            entry["mean_sigma_cv_perp"] = float(np.mean([m["sigma_cv_perp"] for m in mcs if "sigma_cv_perp" in m]))
            entry["mean_spearman_sigma_perp_speed"] = float(np.mean([m["spearman_sigma_perp_speed"] for m in mcs if "spearman_sigma_perp_speed" in m]))
            entry["mean_cal_cov_par"] = float(np.mean([m["cal_cov_par"] for m in mcs if "cal_cov_par" in m]))
            entry["mean_cal_cov_perp"] = float(np.mean([m["cal_cov_perp"] for m in mcs if "cal_cov_perp" in m]))
        if mc9s:
            entry["mc9_median_ratio_max"] = float(max(x["ratio_median"] for x in mc9s))
            entry["mc9_flagged_runs"] = int(sum(1 for x in mc9s if x.get("flagged_gt_10")))
        mc_audit[arm] = entry

    out_doc = {
        "study": "EXP-CPCB-V22S",
        "total_loaded_runs": len(cache),
        "missing_runs": missing,
        "mc8_A0_parity": mc8,
        "arms": arm_table,
        "hypotheses": hyp_results,
        "mc_audit": mc_audit,
    }
    Path(args.out).write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    h1 = hyp_results.get("H1_primary|minFDE", {})
    print(
        f"ANALYZE_CPCB_DONE runs={len(cache)} missing={len(missing)} "
        f"MC8_pass={mc8.get('pass')} H1={h1.get('verdict')} "
        f"({h1.get('seed_macro4_gain_pct', 0):+.2f}% CI {h1.get('seed_t_ci')})"
    )


if __name__ == "__main__":
    main()

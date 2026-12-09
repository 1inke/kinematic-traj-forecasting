"""EXP-BZ-OPT statistical analysis & manipulation check audit (Phase 53, exact §9.3 logic)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FOLDS = ["eth", "hotel", "univ", "zara01", "zara02"]
BIWI, UCY = ["eth", "hotel"], ["univ", "zara01", "zara02"]
PRIMARY4 = ["hotel", "univ", "zara01", "zara02"]
GAIN_MAIN, BIWI_MIN, UCY_MAX_LOSS, EQUIV, ORDER_EQUIV = 1.5, 3.0, 1.5, 0.5, 1.0
BOOT_B, SEEDS = 2000, (42, 43, 44)
P52_A1B = {"eth": 0.7019, "hotel": 0.2229, "univ": 0.3846, "zara01": 0.3126, "zara02": 0.2340}
PRED_SIGN_C2 = {"eth": +1, "hotel": +1, "univ": -1, "zara01": -1, "zara02": -1}


def gain(a: float, b: float) -> float:
    return 100.0 * (b - a) / b


def load_runs(runs_dir: Path, p52_runs_dir: Path | None = None):
    res_map, win_map = {}, {}
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir() or not (d / "RESULT.json").is_file():
            continue
        r = json.loads((d / "RESULT.json").read_text(encoding="utf-8"))
        fold, arm, seed = r["fold"], r["arm"], int(r["seed"])
        res_map[(fold, arm, seed)] = r
        z = np.load(d / "METRICS.npz", allow_pickle=False)
        ord_ = np.argsort(z["window_keys"])
        win_map[(fold, arm, seed)] = {k: z[k][ord_] for k in z.files}

    if p52_runs_dir is not None and p52_runs_dir.is_dir():
        for fold in FOLDS:
            for s in SEEDS:
                d = p52_runs_dir / f"{fold}_A0_R_ART_s{s}"
                if (d / "RESULT.json").is_file() and (d / "METRICS.npz").is_file():
                    res_map[(fold, "A0_R_ART", s)] = json.loads((d / "RESULT.json").read_text(encoding="utf-8"))
                    z = np.load(d / "METRICS.npz", allow_pickle=False)
                    ord_ = np.argsort(z["window_keys"])
                    win_map[(fold, "A0_R_ART", s)] = {k: z[k][ord_] for k in z.files}
    return res_map, win_map


def seed_avg_windows(win_map, arm: str, fold: str, metric: str = "minFDE"):
    x = np.stack([win_map[(fold, arm, s)][metric] for s in SEEDS]).mean(0)
    return x, win_map[(fold, arm, SEEDS[0])]["tracks"]


def macro_boot(win_map, arm_a: str, arm_b: str, folds: list[str], metric: str = "minFDE", B: int = BOOT_B, seed: int = 0):
    rng = np.random.default_rng(seed)
    per = {}
    for f in folds:
        a, trk = seed_avg_windows(win_map, arm_a, f, metric)
        b, trk_b = seed_avg_windows(win_map, arm_b, f, metric)
        assert np.array_equal(win_map[(f, arm_a, SEEDS[0])]["window_keys"], win_map[(f, arm_b, SEEDS[0])]["window_keys"])
        _, inv = np.unique(trk, return_inverse=True)
        sa = np.bincount(inv, a)
        sb = np.bincount(inv, b)
        n = np.bincount(inv)
        per[f] = (sa, sb, n)
    g = np.empty(B)
    nf = float(len(folds))
    for i in range(B):
        ma = mb = 0.0
        for f in folds:
            sa, sb, n = per[f]
            idx = rng.integers(len(n), size=len(n))
            ma += sa[idx].sum() / n[idx].sum()
            mb += sb[idx].sum() / n[idx].sum()
        g[i] = gain(ma / nf, mb / nf)
    lo, hi = np.percentile(g, [2.5, 97.5])
    return [float(lo), float(hi)]


def seed_macro(seedsumm, arm: str, folds: list[str]) -> np.ndarray:
    return np.array([np.mean([seedsumm[(f, arm, s)] for f in folds]) for s in SEEDS])


def decide_HA(summ, seedsumm, win_map, a: str = "C5_gate_center", b: str = "C0_last") -> dict:
    fa = {f: summ[(f, a)] for f in FOLDS}
    fb = {f: summ[(f, b)] for f in FOLDS}
    g5 = gain(float(np.mean(list(fa.values()))), float(np.mean(list(fb.values()))))
    g4 = gain(float(np.mean([fa[f] for f in PRIMARY4])), float(np.mean([fb[f] for f in PRIMARY4])))
    gf = {f: gain(fa[f], fb[f]) for f in FOLDS}
    gs = np.array([gain(x, y) for x, y in zip(seed_macro(seedsumm, a, FOLDS), seed_macro(seedsumm, b, FOLDS))])
    lo, hi = macro_boot(win_map, a, b, FOLDS)
    lo4, hi4 = macro_boot(win_map, a, b, PRIMARY4)
    if (g5 >= GAIN_MAIN and lo > 0 and (gs > 0).all()
            and all(gf[f] >= BIWI_MIN for f in BIWI) and all(gf[f] >= -UCY_MAX_LOSS for f in UCY)):
        v = "SUPPORTED"
    elif abs(g5) < EQUIV and all(abs(gf[f]) < 1.5 for f in BIWI):
        v = "EQUIVALENT"
    elif g5 <= -GAIN_MAIN and (gs < 0).sum() >= 2:
        v = "REVERSED"
    else:
        v = "INCONCLUSIVE"
    return {
        "verdict": v, "macro5_gain": g5, "boot_ci_macro5": [lo, hi],
        "macro4_gain": g4, "boot_ci_macro4": [lo4, hi4],
        "seed_gains_macro5": gs.tolist(), "fold_gains": gf,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--p52-runs", default="qoder_work/EXP_CPCB_20261209/outputs/runs")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    res_map, win_map = load_runs(Path(args.runs), Path(args.p52_runs))
    arms = sorted({a for (_, a, _) in res_map})
    summ = {}
    seedsumm = {}
    arm_table = {}
    for arm in arms:
        pf = {}
        for f in FOLDS:
            rs = [res_map[(f, arm, s)] for s in SEEDS if (f, arm, s) in res_map]
            if len(rs) != 3:
                continue
            for r in rs:
                seedsumm[(f, arm, int(r["seed"]))] = float(r["test_summary"]["minFDE"])
            mfde = float(np.mean([r["test_summary"]["minFDE"] for r in rs]))
            summ[(f, arm)] = mfde
            pf[f] = {
                "minFDE": mfde,
                "minFDE_seeds": [round(r["test_summary"]["minFDE"], 5) for r in rs],
                "minADE": float(np.mean([r["test_summary"]["minADE"] for r in rs])),
                "Top1_FDE": float(np.mean([r["test_summary"]["Top1_FDE"] for r in rs])),
                "J_cov": float(np.mean([r["test_summary"]["J_cov"] for r in rs])),
                "jerk_p95": float(np.mean([r["test_summary"]["jerk_p95"] for r in rs])),
            }
            if "bz_checks" in rs[0]:
                pf[f]["top1_over_cv"] = float(np.mean([r["bz_checks"]["top1_over_cv"] for r in rs]))
                pf[f]["lat_unfolded_ms"] = float(np.mean([r["bz_checks"]["lat_unfolded_ms"] for r in rs]))
                pf[f]["lat_folded_ms"] = float(np.mean([r["bz_checks"]["lat_folded_ms"] for r in rs]))
        arm_table[arm] = {
            "macro5_minFDE": float(np.mean([pf[f]["minFDE"] for f in FOLDS])),
            "macro4_minFDE": float(np.mean([pf[f]["minFDE"] for f in PRIMARY4])),
            "macro5_minADE": float(np.mean([pf[f]["minADE"] for f in FOLDS])),
            "macro5_J_cov": float(np.mean([pf[f]["J_cov"] for f in FOLDS])),
            "macro5_jerk_p95": float(np.mean([pf[f]["jerk_p95"] for f in FOLDS])),
            "dec_params": int(res_map[("univ", arm, 42)]["dec_params"]),
            "per_fold": pf,
        }

    # MC-A: C0 vs Phase 52 A1B
    d5 = abs(gain(float(np.mean([summ[(f, "C0_last")] for f in FOLDS])), float(np.mean([P52_A1B[f] for f in FOLDS]))))
    df = {f: abs(gain(summ[(f, "C0_last")], P52_A1B[f])) for f in FOLDS}
    mc_a = {"pass": d5 <= 1.5 and max(df.values()) <= 4.0, "macro5_absdiff_pct": d5, "fold_absdiff_pct": df}

    # H-A & 2x2 decomposition
    ha_c5 = decide_HA(summ, seedsumm, win_map, "C5_gate_center", "C0_last")
    ha_c3 = decide_HA(summ, seedsumm, win_map, "C3_gate", "C0_last")
    ha_c4 = decide_HA(summ, seedsumm, win_map, "C4_last_center", "C0_last")
    interaction = ha_c5["macro5_gain"] - ha_c3["macro5_gain"] - ha_c4["macro5_gain"]

    # H-B
    u = lambda a: float(np.mean([summ[(f, a)] for f in UCY]))
    near = lambda x, y: abs(gain(x, y)) <= 1.0
    src = ("prior" if near(u("C1_noprior"), u("A0_R_ART")) and not near(u("C1_noprior"), u("C0_last")) else
           "parameterisation" if near(u("C1_noprior"), u("C0_last")) and not near(u("C1_noprior"), u("A0_R_ART")) else "mixed")
    hb = {
        "ucy_gain_source": src,
        "ucy_means": {"A0": u("A0_R_ART"), "C0": u("C0_last"), "C1": u("C1_noprior")},
        "biwi_gains_C1_over_C0": {f: gain(summ[(f, "C1_noprior")], summ[(f, "C0_last")]) for f in BIWI},
        "biwi_supports_E1": all(gain(summ[(f, "C1_noprior")], summ[(f, "C0_last")]) >= BIWI_MIN for f in BIWI),
    }

    # H-C
    gf_c2 = {f: gain(summ[(f, "C2_mean4")], summ[(f, "C0_last")]) for f in FOLDS}
    ok_c2 = all(np.sign(gf_c2[f]) == PRED_SIGN_C2[f] for f in FOLDS) and gf_c2["hotel"] >= BIWI_MIN
    hc = {"verdict": "SUPPORTED" if ok_c2 else "NOT_SUPPORTED", "fold_gains": gf_c2}

    # H-D
    hd = {}
    for arm in ("S1_order4", "S2_order6"):
        g5 = gain(arm_table[arm]["macro5_minFDE"], arm_table["C0_last"]["macro5_minFDE"])
        hd[arm] = {
            "verdict": "ORDER_INSENSITIVE" if abs(g5) < ORDER_EQUIV else "SENSITIVE",
            "macro5_gain": g5,
            "fold_gains": {f: gain(summ[(f, arm)], summ[(f, "C0_last")]) for f in FOLDS},
        }

    # H-E
    g5_s3 = gain(arm_table["S3_scale"]["macro5_minFDE"], arm_table["C0_last"]["macro5_minFDE"])
    gh_s3 = gain(summ[("hotel", "S3_scale")], summ[("hotel", "C0_last")])
    he = {
        "verdict": "SUPPORTED" if gh_s3 >= BIWI_MIN and g5_s3 >= 0 else "NOT_SUPPORTED",
        "hotel_gain": gh_s3, "macro5_gain": g5_s3,
        "fold_gains": {f: gain(summ[(f, "S3_scale")], summ[(f, "C0_last")]) for f in FOLDS},
    }

    # Best arm vs A0
    bz_arms = [a for a in arms if a != "A0_R_ART"]
    best_arm = min(bz_arms, key=lambda a: arm_table[a]["macro5_minFDE"])
    best_vs_a0 = decide_HA(summ, seedsumm, win_map, best_arm, "A0_R_ART")
    best_vs_a0["best_arm"] = best_arm

    # Dependency structure (top-10 track window share) & univ per-recording
    dep = {}
    for f in FOLDS:
        trk = win_map[(f, "C0_last", 42)]["tracks"]
        _, cnts = np.unique(trk, return_counts=True)
        cnts = np.sort(cnts)[::-1]
        dep[f] = {"n_windows": int(len(trk)), "n_tracks": int(len(cnts)), "top10_track_window_share": float(cnts[:10].sum() / len(trk))}

    univ_rec = {}
    recs_u = win_map[("univ", "C0_last", 42)]["recordings"]
    for rec in sorted(set(recs_u.tolist())):
        m = recs_u == rec
        univ_rec[rec] = {
            "n_windows": int(m.sum()),
            "A0": float(seed_avg_windows(win_map, "A0_R_ART", "univ")[0][m].mean()),
            "C0": float(seed_avg_windows(win_map, "C0_last", "univ")[0][m].mean()),
            "C5": float(seed_avg_windows(win_map, "C5_gate_center", "univ")[0][m].mean()),
        }

    # MC-C..I audit
    mc_audit = {}
    for arm in bz_arms:
        rs = [res_map[(f, arm, s)] for f in FOLDS for s in SEEDS]
        bcs = [r["bz_checks"] for r in rs]
        ent = {
            "min_modes_ever_winner": int(min(b["modes_ever_winner"] for b in bcs)),
            "min_winner_entropy_bits": float(min(b["winner_entropy_bits"] for b in bcs)),
            "max_fold_equiv_maxabs": float(max(b["fold_equiv_maxabs"] for b in bcs)),
            "mean_lat_unfolded_ms": float(np.mean([b["lat_unfolded_ms"] for b in bcs])),
            "mean_lat_folded_ms": float(np.mean([b["lat_folded_ms"] for b in bcs])),
            "top1_over_cv_by_fold": {f: round(float(np.mean([res_map[(f, arm, s)]["bz_checks"]["top1_over_cv"] for s in SEEDS])), 4) for f in FOLDS},
            "basis_shape": rs[0]["basis_shape"],
        }
        if "dmu_end_norm_mean_m" in bcs[0]:
            ent["dmu_end_norm_by_fold"] = {f: round(float(np.mean([res_map[(f, arm, s)]["bz_checks"]["dmu_end_norm_mean_m"] for s in SEEDS])), 4) for f in FOLDS}
            ent["center_over_cv_by_fold"] = {f: round(float(np.mean([res_map[(f, arm, s)]["bz_checks"]["center_over_cv"] for s in SEEDS])), 4) for f in FOLDS}
            ent["max_resid_zero_mean"] = float(max(b["resid_zero_mean_max"] for b in bcs))
        if "gate_w_mean" in bcs[0]:
            ent["gate_w_by_fold"] = {f: [round(float(x), 4) for x in np.mean([res_map[(f, arm, s)]["bz_checks"]["gate_w_mean"] for s in SEEDS], axis=0)] for f in FOLDS}
            ent["max_frac_gate_ge_0.95"] = float(max(b["frac_gate_max_ge_0.95"] for b in bcs))
        if "scale_mean" in bcs[0]:
            ent["scale_mean_by_fold"] = {f: round(float(np.mean([res_map[(f, arm, s)]["bz_checks"]["scale_mean"] for s in SEEDS])), 4) for f in FOLDS}
            ent["spearman_scale_speed_by_fold"] = {f: round(float(np.mean([res_map[(f, arm, s)]["bz_checks"]["spearman_scale_speed"] for s in SEEDS])), 4) for f in FOLDS}
        mc_audit[arm] = ent

    out_doc = {
        "study": "EXP-BZ-OPT-V22S",
        "total_bz_runs": sum(1 for (_, a, _) in res_map if a != "A0_R_ART"),
        "mc_A_repro_P52_A1B": mc_a,
        "arms": arm_table,
        "H_A_C5_vs_C0": ha_c5,
        "H_A_2x2": {"C3_gate": ha_c3, "C4_center": ha_c4, "interaction_pct": interaction},
        "H_B_source": hb,
        "H_C_C2_vs_C0": hc,
        "H_D_order": hd,
        "H_E_S3_vs_C0": he,
        "best_vs_A0": best_vs_a0,
        "dependency_structure": dep,
        "univ_per_recording": univ_rec,
        "mc_audit": mc_audit,
    }
    Path(args.out).write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"ANALYZE_BZOPT_DONE runs={out_doc['total_bz_runs']} MC_A={mc_a['pass']} "
        f"H_A={ha_c5['verdict']} ({ha_c5['macro5_gain']:+.2f}% CI {ha_c5['boot_ci_macro5']}) "
        f"best={best_arm} ({arm_table[best_arm]['macro5_minFDE']:.4f} vs A0 {arm_table['A0_R_ART']['macro5_minFDE']:.4f})"
    )


if __name__ == "__main__":
    main()

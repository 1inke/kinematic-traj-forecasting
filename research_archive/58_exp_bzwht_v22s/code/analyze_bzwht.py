"""EXP-BZ-WHT (Phase 58) Stage T analysis: statistics, pre-registered hypotheses H-W1..H-W5,
H-W1-opt, T2 trigger (§4.2), manipulation checks MC-W1..MC-W5 & MC-REPRO.
Standard library + numpy only.

    python analyze_bzwht.py --runs <outputs/runs> --stage0 <stage0> --out <outputs>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
PRIMARY = ("hotel", "univ", "zara01", "zara02")
SEEDS = (47, 48, 49, 50, 51)
GROUPS = ("static", "slow", "moving")
ALL_ARMS = ("C1_inc", "C1_wht", "C1_swht", "F0", "F_wht", "A0_N2", "F_swht", "C1_swht_iso", "F0_noIB", "A0_P2_N2")
CONTROL_OF = {"C1_wht": "C1_inc", "C1_swht": "C1_inc", "C1_swht_iso": "C1_inc", "F_wht": "F0", "F_swht": "F0"}
EXPECTED_DEC_PARAMS = {
    "C1_inc": 10443, "C1_wht": 10443, "C1_swht": 10443, "C1_swht_iso": 10443,
    "F0": 10475, "F_wht": 10475, "F_swht": 10475, "F0_noIB": 10475,
    "A0_N2": 11353, "A0_P2_N2": 11355,
}
# Phase 57 5-seed means (seeds 47-51) for MC-REPRO
P57_MEANS = {
    "C1_inc": dict(eth=0.70706, hotel=0.20664, univ=0.40325, zara01=0.31994, zara02=0.25071),
    "F0":     dict(eth=0.61080, hotel=0.17770, univ=0.40284, zara01=0.32760, zara02=0.22982),
    "A0_N2":  dict(eth=0.64751, hotel=0.19433, univ=0.39601, zara01=0.32231, zara02=0.25306),
}

Z = 2.0
BOOT_B, BOOT_SEED = 2000, 20261211
SUP_MACRO4 = 1.0
SUP_MIN_POS = 3
HARM_FOLD = -2.0
HARMFUL_MACRO4 = -1.0


def gain(a, b):
    return 100.0 * (np.asarray(b, float) - np.asarray(a, float)) / np.asarray(b, float)


def load_runs(runs: Path, arms=ALL_ARMS, seeds=SEEDS, folds=FOLDS) -> dict:
    D = {"ss": {}, "ade": {}, "top1": {}, "brier": {}, "jcov": {}, "jerk": {}, "rob": {}, "res": {}, "win": {}, "seeds": tuple(seeds)}
    missing = []
    present_arms = []
    for a in arms:
        any_found = any((runs / f"{f}_{a}_s{s}" / "RESULT.json").is_file() for f in folds for s in seeds)
        if not any_found:
            continue
        present_arms.append(a)
        for f in folds:
            per = {k: [] for k in ("err", "ade", "flong", "flat", "along", "alat")}
            ref = None
            for s in seeds:
                d = runs / f"{f}_{a}_s{s}"
                rp, mp = d / "RESULT.json", d / "METRICS.npz"
                if not rp.is_file() or not mp.is_file():
                    missing.append(d.name)
                    continue
                r = json.loads(rp.read_text(encoding="utf-8"))
                if r.get("status") != "PASS":
                    missing.append(f"{d.name}(status={r.get('status')})")
                    continue
                ts = r["test_summary"]
                D["res"][(f, a, s)] = r
                D["ss"][(f, a, s)] = float(ts["minFDE"])
                D["ade"][(f, a, s)] = float(ts["minADE"])
                D["top1"][(f, a, s)] = float(ts.get("Top1_FDE", np.nan))
                D["brier"][(f, a, s)] = float(ts.get("brier_minFDE", np.nan))
                D["jcov"][(f, a, s)] = float(ts.get("J_cov", np.nan))
                D["jerk"][(f, a, s)] = float(ts.get("jerk_p95", np.nan))
                for sk in ("0.010", "0.020"):
                    if sk in r.get("robust_eval", {}):
                        D["rob"][(f, a, s, sk)] = float(r["robust_eval"][sk]["minFDE"])
                with np.load(mp, allow_pickle=False) as z:
                    if ref is None:
                        ref = {k: z[k] for k in ("window_keys", "tracks", "recordings", "speed_group")}
                    else:
                        assert np.array_equal(z["window_keys"], ref["window_keys"]), f"window misalignment {d.name}"
                    per["err"].append(z["minFDE"].astype(np.float64))
                    per["ade"].append(z["minADE"].astype(np.float64))
                    if "fde_err_long" in z.files:
                        per["flong"].append(np.abs(z["fde_err_long"].astype(np.float64)))
                        per["flat"].append(np.abs(z["fde_err_lat"].astype(np.float64)))
                        per["along"].append(z["ade_abs_long"].astype(np.float64))
                        per["alat"].append(z["ade_abs_lat"].astype(np.float64))
            if ref is not None and len(per["err"]) == len(seeds):
                w = {
                    "err": np.mean(per["err"], 0),
                    "ade": np.mean(per["ade"], 0),
                    "track": ref["tracks"],
                    "group": ref["speed_group"].astype(int),
                    "rec": ref["recordings"],
                    "key": ref["window_keys"],
                }
                if per["flong"]:
                    w["abs_flong"] = np.mean(per["flong"], 0)
                    w["abs_flat"] = np.mean(per["flat"], 0)
                    w["ade_long"] = np.mean(per["along"], 0)
                    w["ade_lat"] = np.mean(per["alat"], 0)
                D["win"][(f, a)] = w
    D["missing"] = missing
    D["arms"] = tuple(a for a in present_arms if all((f, a, s) in D["ss"] for f in folds for s in seeds))
    return D


def have(D, *arms) -> bool:
    return all(a in D["arms"] for a in arms)


def seed_vals(D, fold, arm, key="ss"):
    return np.array([D[key][(fold, arm, s)] for s in D["seeds"]], float)


def _welch(xa, xb):
    g = float(gain(xa.mean(), xb.mean()))
    se = 100.0 * np.sqrt(xa.var(ddof=1) / len(xa) + xb.var(ddof=1) / len(xb)) / xb.mean()
    return g, (g / se if se > 0 else float("inf"))


def fold_gz(D, a, b, fold, key="ss"):
    return _welch(seed_vals(D, fold, a, key), seed_vals(D, fold, b, key))


def macro_seed_vec(D, arm, folds=PRIMARY, key="ss"):
    return np.mean([seed_vals(D, f, arm, key) for f in folds], 0)


def macro(D, arm, folds=PRIMARY, key="ss"):
    return float(macro_seed_vec(D, arm, folds, key).mean())


def macro_gz(D, a, b, folds=PRIMARY, key="ss"):
    return _welch(macro_seed_vec(D, a, folds, key), macro_seed_vec(D, b, folds, key))


def paired_pos_seeds(D, a, b, folds=PRIMARY, key="ss") -> int:
    xa = macro_seed_vec(D, a, folds, key)
    xb = macro_seed_vec(D, b, folds, key)
    return int(np.sum(xa < xb))


def boot_macro(D, a, b, folds=PRIMARY, B=BOOT_B, seed=BOOT_SEED, field="err"):
    rng = np.random.default_rng(seed)
    pre = []
    for f in folds:
        wa, wb = D["win"][(f, a)], D["win"][(f, b)]
        assert np.array_equal(wa["track"], wb["track"]), f"track misalignment {f}"
        _, inv = np.unique(wa["track"], return_inverse=True)
        pre.append((np.bincount(inv), np.bincount(inv, wa[field]), np.bincount(inv, wb[field])))
    out = np.empty(B)
    for i in range(B):
        ma = mb = 0.0
        for n, sa, sb in pre:
            idx = rng.integers(len(n), size=len(n))
            ma += sa[idx].sum() / n[idx].sum()
            mb += sb[idx].sum() / n[idx].sum()
        out[i] = gain(ma, mb)
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def boot_fold(D, a, b, fold, mask=None, B=BOOT_B, seed=BOOT_SEED, fa="err", fb="err"):
    wa, wb = D["win"][(fold, a)], D["win"][(fold, b)]
    m = np.ones(len(wa["err"]), bool) if mask is None else mask
    if m.sum() < 2:
        return [float("nan")] * 2
    _, inv = np.unique(wa["track"][m], return_inverse=True)
    n, sa, sb = np.bincount(inv), np.bincount(inv, wa[fa][m]), np.bincount(inv, wb[fb][m])
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for i in range(B):
        idx = rng.integers(len(n), size=len(n))
        out[i] = gain(sa[idx].sum() / n[idx].sum(), sb[idx].sum() / n[idx].sum())
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def compare(D, a, b, boot=True, key="ss"):
    folds = {f: fold_gz(D, a, b, f, key) for f in FOLDS}
    g4, z4 = macro_gz(D, a, b, PRIMARY, key)
    g5, z5 = macro_gz(D, a, b, FOLDS, key)
    out = {
        "a": a, "b": b,
        "folds": folds,
        "macro4": g4, "macro4_z": z4,
        "macro5": g5, "macro5_z": z5,
        "paired_pos_seeds_macro4": paired_pos_seeds(D, a, b, PRIMARY, key),
        "paired_pos_seeds_macro5": paired_pos_seeds(D, a, b, FOLDS, key),
        "n_pos_primary": int(sum(folds[f][0] > 0 for f in PRIMARY)),
        "harm_folds": [f for f, (g, z) in folds.items() if g <= HARM_FOLD and z <= -Z],
    }
    if boot and key == "ss" and all((f, x) in D["win"] for f in PRIMARY for x in (a, b)):
        out["macro4_ci"] = boot_macro(D, a, b)
    if key == "ss":
        g4_ade, z4_ade = macro_gz(D, a, b, PRIMARY, "ade")
        g5_ade, z5_ade = macro_gz(D, a, b, FOLDS, "ade")
        out["minADE_macro4"] = [g4_ade, z4_ade]
        out["minADE_macro5"] = [g5_ade, z5_ade]
    return out


def sup_verdict(c, z_req=Z):
    lo = c.get("macro4_ci", [np.nan, np.nan])[0]
    hi = c.get("macro4_ci", [np.nan, np.nan])[1]
    shape = c["macro4"] >= SUP_MACRO4 and lo > 0 and c["n_pos_primary"] >= SUP_MIN_POS and not c["harm_folds"]
    if shape and c["macro4_z"] >= z_req:
        return "SUPPORTED"
    if shape:
        return "DIRECTIONAL"
    if c["macro4"] <= HARMFUL_MACRO4 and hi < 0:
        return "HARMFUL"
    return "INCONCLUSIVE"


def H_W1_opt(D, a="C1_wht", b="C1_inc"):
    """§5 H-W1-opt: (a) ep40 v2b >= 1% lower in >=4/5 folds & macro z >= 2 -> OPT_BETTER;
    (b) first epoch arm v2b <= ctrl ep40 v2b earlier by >=5 epochs in >=3/4 primary folds -> FASTER;
    (c) macro4 minFDE seed std ratio <= 0.8 -> STABLER (with seed bootstrap CI)."""
    v2b40_a = {f: np.array([D["res"][(f, a, s)]["history"][-1]["v2b"] for s in D["seeds"]]) for f in FOLDS}
    v2b40_b = {f: np.array([D["res"][(f, b, s)]["history"][-1]["v2b"] for s in D["seeds"]]) for f in FOLDS}
    ep40_folds = {}
    n_red_1pct = 0
    for f in FOLDS:
        g, z = _welch(v2b40_a[f], v2b40_b[f])
        ep40_folds[f] = {"a": float(v2b40_a[f].mean()), "b": float(v2b40_b[f].mean()), "gain_pct": g, "z": z}
        if g >= 1.0:
            n_red_1pct += 1
    m5_a = np.mean([v2b40_a[f] for f in FOLDS], 0)
    m5_b = np.mean([v2b40_b[f] for f in FOLDS], 0)
    g_m5, z_m5 = _welch(m5_a, m5_b)
    opt_better = (n_red_1pct >= 4 and z_m5 >= Z)

    # (b) convergence epoch
    conv_folds = {}
    n_faster_primary = 0
    for f in FOLDS:
        n_ep = len(D["res"][(f, a, D["seeds"][0])]["history"])
        curve_a = np.mean([[D["res"][(f, a, s)]["history"][e]["v2b"] for e in range(n_ep)] for s in D["seeds"]], 0)
        target_b = float(v2b40_b[f].mean())
        hit = next((e + 1 for e in range(n_ep) if curve_a[e] <= target_b), None)
        conv_folds[f] = {"first_epoch_le_ctrl40": hit if hit is not None else "NOT_REACHED", "ctrl_ep40": target_b, "arm_ep40": float(curve_a[-1])}
        if f in PRIMARY and hit is not None and (n_ep - hit) >= 5:
            n_faster_primary += 1
    faster = (n_faster_primary >= 3)

    # (c) stability: macro4 minFDE seed std ratio
    xa = macro_seed_vec(D, a, PRIMARY, "ss")
    xb = macro_seed_vec(D, b, PRIMARY, "ss")
    sd_a, sd_b = float(xa.std(ddof=1)), float(xb.std(ddof=1))
    ratio = sd_a / sd_b if sd_b > 0 else float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    ratios = []
    for _ in range(BOOT_B):
        idx = rng.integers(len(xa), size=len(xa))
        sa = xa[idx].std(ddof=1)
        sb = xb[idx].std(ddof=1)
        if sb > 0:
            ratios.append(sa / sb)
    ratio_ci = [float(x) for x in np.percentile(ratios, [2.5, 97.5])] if ratios else [float("nan"), float("nan")]
    stabler = bool(ratio <= 0.8)

    return {
        "a": a, "b": b,
        "ep40_v2b": {"folds": ep40_folds, "macro5_gain_pct": g_m5, "macro5_z": z_m5, "n_folds_ge_1pct": n_red_1pct, "OPT_BETTER": opt_better},
        "convergence": {"folds": conv_folds, "n_primary_earlier_ge_5ep": n_faster_primary, "FASTER": faster},
        "stability": {"sd_a": sd_a, "sd_b": sd_b, "sd_ratio": ratio, "sd_ratio_ci": ratio_ci, "STABLER": stabler},
        "any_opt_positive": bool(opt_better or faster),
    }


def H_W2_details(D, a="C1_swht", b="C1_wht"):
    c = compare(D, a, b)
    c["verdict"] = sup_verdict(c)
    by_group = {}
    moving_lat_improved_primary = 0
    moving_lat_table = {}
    for f in FOLDS:
        wa, wb = D["win"][(f, a)], D["win"][(f, b)]
        g = wa["group"]
        for gi, gn in enumerate(GROUPS):
            m = g == gi
            if not m.any():
                continue
            by_group[f"{f}|{gn}"] = {
                "n": int(m.sum()),
                "a_minFDE": float(wa["err"][m].mean()),
                "b_minFDE": float(wb["err"][m].mean()),
                "gain_pct": float(gain(wa["err"][m].mean(), wb["err"][m].mean())),
                "ci": boot_fold(D, a, b, f, m),
                "a_abs_flong": float(wa["abs_flong"][m].mean()),
                "b_abs_flong": float(wb["abs_flong"][m].mean()),
                "a_abs_flat": float(wa["abs_flat"][m].mean()),
                "b_abs_flat": float(wb["abs_flat"][m].mean()),
                "lat_gain_pct": float(gain(wa["abs_flat"][m].mean(), wb["abs_flat"][m].mean())),
            }
            if gn == "moving":
                lat_g = float(gain(wa["abs_flat"][m].mean(), wb["abs_flat"][m].mean()))
                moving_lat_table[f] = {"a": float(wa["abs_flat"][m].mean()), "b": float(wb["abs_flat"][m].mean()), "gain_pct": lat_g}
                if f in PRIMARY and lat_g > 0:
                    moving_lat_improved_primary += 1
    c["by_group"] = by_group
    c["moving_abs_fde_lat"] = moving_lat_table
    c["n_primary_moving_lat_improved"] = moving_lat_improved_primary
    # §4.2 T2 trigger
    t2_trigger = (c["verdict"] != "HARMFUL") and (c["macro4"] > 0.0 or moving_lat_improved_primary >= 2)
    c["T2_TRIGGER"] = bool(t2_trigger)
    return c


def spearman_rank(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def manipulation_checks(D, stage0_dir: Path):
    mc = {}
    # MC-W1: init_out_rms diff <= 1e-4 for global whitened arms vs control
    w1_rows = {}
    w1_ok = True
    for a, b in (("C1_wht", "C1_inc"), ("F_wht", "F0")):
        if not have(D, a, b):
            continue
        diffs = []
        for f in FOLDS:
            for s in D["seeds"]:
                ra = D["res"][(f, a, s)]["bz_checks"]["init_out_rms"]
                rb = D["res"][(f, b, s)]["bz_checks"]["init_out_rms"]
                diffs.append(abs(ra - rb) / max(rb, 1e-12))
        mx = float(max(diffs))
        ok = mx <= 1e-4
        w1_ok &= ok
        w1_rows[f"{a}_vs_{b}"] = {"max_rel_diff": mx, "pass": ok}
    mc["MC-W1"] = {"pass": w1_ok, "pairs": w1_rows}

    # MC-W3: dec_params
    w3_bad = []
    for a in D["arms"]:
        for f in FOLDS:
            for s in D["seeds"]:
                dp = D["res"][(f, a, s)]["dec_params"]
                if dp != EXPECTED_DEC_PARAMS[a]:
                    w3_bad.append(f"{f}_{a}_s{s}:{dp}!={EXPECTED_DEC_PARAMS[a]}")
    mc["MC-W3"] = {"pass": len(w3_bad) == 0, "bad": w3_bad}

    # MC-W4: realized_head.cond
    w4 = {}
    w4_ok = True
    for a in D["arms"]:
        if a.startswith("A0"):
            continue
        vals = [D["res"][(f, a, s)]["bz_checks"]["realized_head"]["cond"] for f in FOLDS for s in D["seeds"]]
        mx, mn = float(max(vals)), float(np.mean(vals))
        w4[a] = {"mean": mn, "max": mx}
        if a in ("C1_wht", "C1_swht", "C1_swht_iso"):
            ok = mx <= 1.5
            w4[a]["pass"] = ok
            w4_ok &= ok
    if "F_wht" in w4 and "F0" in w4:
        w4["F_wht_lt_F0"] = bool(w4["F_wht"]["mean"] < w4["F0"]["mean"])
    mc["MC-W4"] = {"pass": w4_ok, "arms": w4}

    # MC-W5: Stage 0 summary
    s0 = json.loads((stage0_dir / "STAGE0_SUMMARY.json").read_text(encoding="utf-8"))
    mc["MC-W5"] = {"pass": s0.get("decision") == "OK", "decision": s0.get("decision")}

    # MC-REPRO vs Phase 57 (report only, backend differs)
    repro = {}
    for a, ref in P57_MEANS.items():
        if a not in D["arms"]:
            continue
        m4_now = macro(D, a, PRIMARY)
        m4_ref = float(np.mean([ref[f] for f in PRIMARY]))
        diff_pct = 100.0 * abs(m4_now - m4_ref) / m4_ref
        repro[a] = {
            "macro4_now": m4_now, "macro4_p57": m4_ref, "macro4_absdiff_pct": diff_pct,
            "within_2pct": bool(diff_pct <= 2.0),
            "folds_now": {f: float(seed_vals(D, f, a).mean()) for f in FOLDS},
        }
    mc["MC-REPRO"] = repro
    mc["mc_all_pass"] = bool(mc["MC-W1"]["pass"] and mc["MC-W3"]["pass"] and mc["MC-W4"]["pass"] and mc["MC-W5"]["pass"])
    return mc, s0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--stage0", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs_dir, stage0_dir, out_dir = Path(args.runs), Path(args.stage0), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    D = load_runs(runs_dir)
    assert not D["missing"], f"Missing runs: {D['missing'][:10]}"

    mc, s0 = manipulation_checks(D, stage0_dir)

    H_W1 = compare(D, "C1_wht", "C1_inc")
    H_W1["verdict"] = sup_verdict(H_W1)
    H_W1_o = H_W1_opt(D, "C1_wht", "C1_inc")
    H_W2 = H_W2_details(D, "C1_swht", "C1_wht")
    H_W3 = compare(D, "F_wht", "F0")
    H_W3["verdict"] = sup_verdict(H_W3)
    H_W3_opt = H_W1_opt(D, "F_wht", "F0")

    H_W2_aniso = None
    if have(D, "C1_swht_iso", "C1_swht"):
        H_W2_aniso = compare(D, "C1_swht_iso", "C1_swht")
        H_W2_aniso["verdict"] = sup_verdict(H_W2_aniso)

    H_W3_swht = None
    if have(D, "F_swht", "F0"):
        H_W3_swht = compare(D, "F_swht", "F0")
        H_W3_swht["verdict"] = sup_verdict(H_W3_swht)

    # H-W4: Spearman rank correlation of 5-fold C1_wht gain vs Stage 0 test cond improvement factor
    s0_map = {(r["fold"], r["mode"], r["prior"]): r for r in s0["rows"]}
    gains_5 = [H_W1["folds"][f][0] for f in FOLDS]
    cond_imp = [s0_map[(f, "global", "none")]["cond_inc_test"] / s0_map[(f, "global", "none")]["cond_head_test"] for f in FOLDS]
    H_W4 = {
        "folds": {f: {"gain_pct": g, "cond_improvement_factor": ci} for f, g, ci in zip(FOLDS, gains_5, cond_imp)},
        "spearman_rho": spearman_rank(gains_5, cond_imp),
    }

    # H-W5: best Bezier arm (by macro4) vs A0_N2
    bz_candidates = [a for a in ("F0", "F_wht", "F_swht", "F0_noIB") if a in D["arms"]]
    best_bz = min(bz_candidates, key=lambda a: macro(D, a, PRIMARY))
    H_W5 = {
        "best_bezier": best_bz,
        "vs_A0_N2": compare(D, best_bz, "A0_N2"),
    }
    if "A0_P2_N2" in D["arms"]:
        H_W5["vs_A0_P2_N2"] = compare(D, best_bz, "A0_P2_N2")

    # Arm summary table
    arm_rows = []
    for a in D["arms"]:
        row = {"arm": a}
        for f in FOLDS:
            v = seed_vals(D, f, a, "ss")
            va = seed_vals(D, f, a, "ade")
            row[f"{f}_fde_mean"] = round(float(v.mean()), 5)
            row[f"{f}_fde_sd"] = round(float(v.std(ddof=1)), 5)
            row[f"{f}_ade_mean"] = round(float(va.mean()), 5)
        row["macro4_fde"] = round(macro(D, a, PRIMARY, "ss"), 5)
        row["macro5_fde"] = round(macro(D, a, FOLDS, "ss"), 5)
        row["macro4_ade"] = round(macro(D, a, PRIMARY, "ade"), 5)
        row["macro5_ade"] = round(macro(D, a, FOLDS, "ade"), 5)
        row["macro5_top1_fde"] = round(macro(D, a, FOLDS, "top1"), 5)
        row["macro5_brier"] = round(macro(D, a, FOLDS, "brier"), 5)
        row["macro5_jcov"] = round(macro(D, a, FOLDS, "jcov"), 5)
        row["macro5_jerk_p95"] = round(macro(D, a, FOLDS, "jerk"), 4)
        row["ep40_v2b_macro5"] = round(float(np.mean([D["res"][(f, a, s)]["history"][-1]["v2b"] for f in FOLDS for s in D["seeds"]])), 5)
        arm_rows.append(row)

    with (out_dir / "T_fold_means.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(arm_rows[0].keys()))
        w.writeheader()
        w.writerows(arm_rows)

    summary = {
        "study": "EXP-BZ-WHT-V22S",
        "arms": list(D["arms"]),
        "n_runs": len(D["res"]),
        "boot_B": BOOT_B,
        "mc": mc,
        "H_W1": H_W1,
        "H_W1_opt": H_W1_o,
        "H_W2": H_W2,
        "H_W2_aniso": H_W2_aniso,
        "H_W3": H_W3,
        "H_W3_opt": H_W3_opt,
        "H_W3_swht": H_W3_swht,
        "H_W4": H_W4,
        "H_W5": H_W5,
        "arm_table": arm_rows,
        "flags": {
            "mc_all_pass": mc["mc_all_pass"],
            "H_W1": H_W1["verdict"],
            "H_W1_opt_better": H_W1_o["ep40_v2b"]["OPT_BETTER"],
            "H_W1_opt_faster": H_W1_o["convergence"]["FASTER"],
            "H_W1_opt_stabler": H_W1_o["stability"]["STABLER"],
            "H_W2": H_W2["verdict"],
            "T2_TRIGGER": H_W2["T2_TRIGGER"],
            "H_W3": H_W3["verdict"],
            "best_bezier": best_bz,
        },
    }
    (out_dir / "BZWHT_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary["flags"], indent=2))


if __name__ == "__main__":
    main()

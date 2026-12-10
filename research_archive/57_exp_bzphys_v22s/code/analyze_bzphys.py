"""EXP-BZ-PHYS (Phase 57) Stage T analysis: loading, statistics, pre-registered hypotheses, final selection,
manipulation checks. Standard library + numpy only.

    python analyze_bzphys.py --runs <phase57 runs> --out <dir> [--stage GO|REDUCED|STOP] [--runs55 <phase55 runs>]

--runs   <fold>_<arm>_s<seed>/{RESULT.json, METRICS.npz} for the 12 arms x 5 folds x seeds 47-51 (300 runs)
--runs55 optional Phase 55 runs (seeds 42-46); RESULT.json is enough (the repository copy has it), METRICS.npz
         is used when present. Enables the pooled 10-seed confirmation (H-CONF).

Conventions: gain(a, b) = 100 (b - a) / b on minFDE, > 0 means a is better. macro4 = mean of the per-fold
5-seed means over hotel, univ, zara01, zara02 (primary); macro5 adds eth (reported).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
PRIMARY = ("hotel", "univ", "zara01", "zara02")
BIWI, UCY = ("eth", "hotel"), ("univ", "zara01", "zara02")
SEEDS = (47, 48, 49, 50, 51)
SEEDS55 = (42, 43, 44, 45, 46)
SEEDS_T2 = (52, 53, 54, 55, 56)           # Stage T2 (only if H-P1 bezier is DIRECTIONAL): C1_inc and C1inc_P2
GROUPS = ("static", "slow", "moving")
ARMS = ("A0", "A0_N2", "C1_inc", "C3phi_inc_N2", "C3phi6_N3",
        "A0_P2", "C1inc_P2", "A0_P2_N2", "C1inc_P2_N2", "C1inc_P3", "C3phi_inc_N2_P2", "C1inc_K18", "C1_inc_noIB")
PHYS_ARMS = {"A0_P2": 2, "C1inc_P2": 2, "A0_P2_N2": 2, "C1inc_P2_N2": 2, "C1inc_P3": 3, "C3phi_inc_N2_P2": 2}
SIGMA = {"A0_N2": 0.02, "C3phi_inc_N2": 0.02, "C3phi6_N3": 0.03, "A0_P2_N2": 0.02, "C1inc_P2_N2": 0.02, "C3phi_inc_N2_P2": 0.02}
# decoder parameter counts measured by test_bzphys_units.py T1 (CPU, real modules)
EXPECTED_DEC_PARAMS = {"A0": 11353, "A0_N2": 11353, "C1_inc": 10443, "C3phi_inc_N2": 10473, "C3phi6_N3": 10478,
                       "A0_P2": 11355, "C1inc_P2": 10445, "A0_P2_N2": 11355, "C1inc_P2_N2": 10445,
                       "C1inc_P3": 10446, "C3phi_inc_N2_P2": 10475, "C1inc_K18": 10315, "C1_inc_noIB": 10443}
EXPECTED_K = {a: (18 if a == "C1inc_K18" else 20) for a in ARMS}
EXPECTED_NL = {a: (EXPECTED_K[a] - PHYS_ARMS.get(a, 0)) for a in ARMS}
# Phase 55 5-seed means (seeds 42-46), verified from research_archive/55_exp_bzsel_v22s/results/runs/*/RESULT.json
P55_MEANS = {
    "A0":        dict(eth=0.6763, hotel=0.2080, univ=0.3871, zara01=0.3200, zara02=0.2499),
    "A0_N2":     dict(eth=0.6262, hotel=0.2002, univ=0.3871, zara01=0.3154, zara02=0.2521),
    "C1_inc":    dict(eth=0.6872, hotel=0.2010, univ=0.4048, zara01=0.3172, zara02=0.2529),
    "C3phi6_N3": dict(eth=0.6209, hotel=0.1938, univ=0.4034, zara01=0.3197, zara02=0.2469),
}

# ---- pre-registered thresholds (design doc section 3) ----
Z = 2.0
Z_T2 = 2.24               # second look on 10 seeds (two looks at the same hypothesis)
BOOT_B, BOOT_SEED = 2000, 20261211
SUP_MACRO4 = 1.0          # % macro4 gain for SUPPORTED
SUP_MIN_POS = 3           # of the 4 primary folds with gain > 0
HARM_FOLD = -2.0          # % on any fold with z <= -Z blocks SUPPORTED
HARMFUL_MACRO4 = -1.0     # % macro4 with CI upper < 0
NI_MACRO4, NI_LO = -0.5, -1.5          # H-P3 non-inferiority
LOCUS_LOW, LOCUS_MOVING = 3.0, -2.0    # H-P2
NOISE_UCY_MIN = -1.0      # H-P4: every UCY fold gain of the N2 arm over its no-noise twin
GAP_EQ = 1.0              # H-P5: |univ gain| below this = gap closed
E_DELTA_PTS = 1.5         # H-P6: mean extra degradation at +2 cm (percentage points)
REPRO_MACRO, REPRO_FOLD = 2.0, 5.0
SEL_HARM, SEL_TIE, TOP1_FLAG = -3.0, 0.5, -5.0
SEL_CANDIDATES = ("C1inc_P2", "C1inc_P3", "C1inc_P2_N2", "C3phi_inc_N2", "C3phi_inc_N2_P2", "C3phi6_N3")   # simplest first
MC_P4_MIN, MC_P4_WARN = 0.02, 0.60
CONF_PAIRS = (("A0_N2", "A0"), ("C1_inc", "A0"), ("C3phi6_N3", "A0_N2"), ("C3phi6_N3", "C1_inc"))
# Stage T arm sets chosen by the Stage 0 decision (design doc section 2.1)
STAGE_ARMS = {"GO": ARMS,
              "REDUCED": ("A0", "C1_inc", "A0_P2", "C1inc_P2", "C1inc_K18"),
              "STOP": ("A0", "A0_N2", "C1_inc", "C3phi_inc_N2", "C3phi6_N3", "C1_inc_noIB")}


# ============================================================================ loading
def load_runs(runs: Path, arms=ARMS, seeds=SEEDS, folds=FOLDS, need_npz=True) -> dict:
    D = {"ss": {}, "ade": {}, "top1": {}, "brier": {}, "rob": {}, "res": {}, "win": {}, "seeds": tuple(seeds)}
    missing = []
    for f in folds:
        for a in arms:
            per = {k: [] for k in ("err", "ade", "err_l", "pw", "t1p")}
            ref = None
            for s in seeds:
                d = runs / f"{f}_{a}_s{s}"
                rp, mp = d / "RESULT.json", d / "METRICS.npz"
                if not rp.is_file() or (need_npz and not mp.is_file()):
                    missing.append(d.name)
                    continue
                r = json.loads(rp.read_text())
                if r.get("status") != "PASS":
                    missing.append(f"{d.name}(status={r.get('status')})")
                    continue
                ts = r["test_summary"]
                D["res"][(f, a, s)] = r
                D["ss"][(f, a, s)] = float(ts["minFDE"])
                D["ade"][(f, a, s)] = float(ts["minADE"])
                D["top1"][(f, a, s)] = float(ts.get("Top1_FDE", np.nan))
                D["brier"][(f, a, s)] = float(ts.get("brier_minFDE", np.nan))
                for sk in ("0.010", "0.020"):
                    if sk in r.get("robust_eval", {}):
                        D["rob"][(f, a, s, sk)] = float(r["robust_eval"][sk]["minFDE"])
                if not mp.is_file():
                    continue
                with np.load(mp, allow_pickle=False) as z:
                    if ref is None:
                        ref = {k: z[k] for k in ("window_keys", "tracks", "recordings", "speed_group")}
                    else:
                        assert np.array_equal(z["window_keys"], ref["window_keys"]), f"window misalignment {d.name}"
                    per["err"].append(z["minFDE"].astype(np.float64))
                    per["ade"].append(z["minADE"].astype(np.float64))
                    if "winner_fde" in z.files:
                        nl = int(r["bz_checks"]["n_learned"])
                        per["err_l"].append(z["minFDE_learned"].astype(np.float64))
                        per["pw"].append((z["winner_fde"] >= nl).astype(np.float64))
                        per["t1p"].append(z["top1_is_phys"].astype(np.float64))
            if ref is not None and len(per["err"]) == len(seeds):
                w = {"err": np.mean(per["err"], 0), "ade": np.mean(per["ade"], 0), "track": ref["tracks"],
                     "group": ref["speed_group"].astype(int), "rec": ref["recordings"], "key": ref["window_keys"]}
                if per["err_l"]:
                    w.update(err_l=np.mean(per["err_l"], 0), pw=np.mean(per["pw"], 0), t1p=np.mean(per["t1p"], 0))
                D["win"][(f, a)] = w
    D["missing"] = missing
    D["arms"] = tuple(a for a in arms if all((f, a, s) in D["ss"] for f in folds for s in seeds))
    return D


def have(D, *arms) -> bool:
    return all(a in D["arms"] for a in arms)


def pool(D57: dict, D55: dict) -> dict:
    """10-seed pool for arms present in both phases (seed ids are disjoint)."""
    P = {"ss": {**D55["ss"], **D57["ss"]}, "seeds": tuple(D55["seeds"]) + tuple(D57["seeds"]), "win": {}}
    for k, w57 in D57["win"].items():
        w55 = D55["win"].get(k)
        if w55 is not None and np.array_equal(w55["key"], w57["key"]):
            P["win"][k] = dict(w57, err=0.5 * (w55["err"] + w57["err"]))
    return P


# ============================================================================ statistics
def gain(a, b):
    return 100.0 * (np.asarray(b, float) - np.asarray(a, float)) / np.asarray(b, float)


def seed_vals(D, fold, arm, key="ss"):
    return np.array([D[key][(fold, arm, s)] for s in D["seeds"]], float)


def _welch(xa, xb):
    g = float(gain(xa.mean(), xb.mean()))
    se = 100.0 * np.sqrt(xa.var(ddof=1) / len(xa) + xb.var(ddof=1) / len(xb)) / xb.mean()
    return g, (g / se if se > 0 else float("inf"))


def fold_gz(D, a, b, fold, key="ss"):
    return _welch(seed_vals(D, fold, a, key), seed_vals(D, fold, b, key))


def macro(D, arm, folds=PRIMARY, key="ss"):
    return float(np.mean([seed_vals(D, f, arm, key).mean() for f in folds]))


def macro_gz(D, a, b, folds=PRIMARY, key="ss"):
    """Welch z on the per-seed macro values (seed s of arm a = mean over folds of its seed-s run)."""
    xa = np.mean([seed_vals(D, f, a, key) for f in folds], 0)
    xb = np.mean([seed_vals(D, f, b, key) for f in folds], 0)
    return _welch(xa, xb)


def _track_sums(w, mask=None):
    m = np.ones(len(w["err"]), bool) if mask is None else mask
    _, inv = np.unique(w["track"][m], return_inverse=True)
    return inv, m


def boot_macro(D, a, b, folds=PRIMARY, B=BOOT_B, seed=BOOT_SEED, field="err"):
    """Track-cluster bootstrap CI of the macro gain (tracks resampled within each fold)."""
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


def dependency(D, a, b, fold, mask=None, k_drop=3, fa="err", fb="err"):
    """Tracks, top-10 window share, top-10 share of the gain, gain after dropping the k tracks that
    contribute most to the difference, and per-recording gains (seed-averaged windows)."""
    wa, wb = D["win"][(fold, a)], D["win"][(fold, b)]
    m = np.ones(len(wa["err"]), bool) if mask is None else mask
    if m.sum() == 0:
        return {"windows": 0}
    trk = wa["track"][m]
    ea, eb = wa[fa][m], wb[fb][m]
    u, inv = np.unique(trk, return_inverse=True)
    n = np.bincount(inv)
    contrib = np.bincount(inv, eb - ea)                       # > 0: track favours a
    top10 = np.argsort(-n)[:10]
    drop = np.argsort(-np.abs(contrib))[:k_drop]
    keep = ~np.isin(inv, drop)
    tot = contrib.sum()
    rec = {}
    for r in np.unique(wa["rec"][m]):
        rm = wa["rec"][m] == r
        rec[str(r)] = float(gain(ea[rm].mean(), eb[rm].mean()))
    return {"windows": int(m.sum()), "tracks": int(len(u)), "top10_window_share": float(n[top10].sum() / n.sum()),
            "top10_gain_share": float(contrib[top10].sum() / tot) if tot != 0 else float("nan"),
            "gain": float(gain(ea.mean(), eb.mean())),
            f"gain_drop_top{k_drop}": float(gain(ea[keep].mean(), eb[keep].mean())) if keep.any() else float("nan"),
            "per_recording": rec}


def compare(D, a, b, boot=True, key="ss"):
    folds = {f: fold_gz(D, a, b, f, key) for f in FOLDS}
    g4, z4 = macro_gz(D, a, b, PRIMARY, key)
    g5, z5 = macro_gz(D, a, b, FOLDS, key)
    out = {"a": a, "b": b, "folds": folds, "macro4": g4, "macro4_z": z4, "macro5": g5, "macro5_z": z5,
           "n_pos_primary": int(sum(folds[f][0] > 0 for f in PRIMARY)),
           "harm_folds": [f for f, (g, z) in folds.items() if g <= HARM_FOLD and z <= -Z]}
    if boot and key == "ss" and all((f, x) in D["win"] for f in PRIMARY for x in (a, b)):
        out["macro4_ci"] = boot_macro(D, a, b)
    return out


def sup_verdict(c, z_req=Z):
    """SUPPORTED: macro4 >= +1 %, track-bootstrap CI lower > 0, seed z >= z_req, >= 3/4 primary folds > 0,
    no fold <= -2 % at z <= -2. DIRECTIONAL: all of that except the seed z (5 seeds detect about 1.6 %).
    HARMFUL: macro4 <= -1 % with CI upper < 0."""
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


# ============================================================================ hypotheses
def H_P1(D):
    """Primary (Bezier) and secondary (ART): 2 physics modes inside K = 20 vs 20 learned modes."""
    out = {}
    for tag, a, b in (("bezier_primary", "C1inc_P2", "C1_inc"), ("art_secondary", "A0_P2", "A0")):
        if not have(D, a, b):
            continue
        c = compare(D, a, b)
        c["verdict"] = sup_verdict(c)
        c["sensitivity"] = {f: dependency(D, a, b, f) for f in PRIMARY}
        out[tag] = c
    return out


def H_P1_T2(runs: Path):
    """Pre-registered second look, run only if H-P1 bezier is DIRECTIONAL: C1inc_P2 vs C1_inc on seeds 47-56."""
    D10 = load_runs(runs, arms=("C1_inc", "C1inc_P2"), seeds=SEEDS + SEEDS_T2)
    if D10["missing"]:
        return None
    c = compare(D10, "C1inc_P2", "C1_inc")
    c["verdict"] = sup_verdict(c, z_req=Z_T2)
    return c


def H_P1_iso(D):
    """Needs C1_inc, C1inc_K18, C1inc_P2. Exact additive split of the macro4 minFDE change (in % of C1_inc):
    total = [P2 - K18] (adding 2 physics modes to 18 learned) + [K18 - K20] (removing 2 learned modes)."""
    if not have(D, "C1_inc", "C1inc_K18", "C1inc_P2"):
        return None
    m20, m18, mp = macro(D, "C1_inc"), macro(D, "C1inc_K18"), macro(D, "C1inc_P2")
    pct = lambda x: 100.0 * x / m20                                           # noqa: E731
    return {"total_gain_pct": -pct(mp - m20), "physics_added_gain_pct": -pct(mp - m18),
            "learned_removed_gain_pct": -pct(m18 - m20),
            "P2_vs_K18": compare(D, "C1inc_P2", "C1inc_K18"), "K18_vs_K20": compare(D, "C1inc_K18", "C1_inc")}


def _group_table(D, a, b, fa="err", fb="err"):
    rows = {}
    for f in FOLDS:
        g = D["win"][(f, a)]["group"]
        for gi, gn in enumerate(GROUPS + ("low",)):
            m = (g <= 1) if gn == "low" else (g == gi)
            if m.sum() == 0:
                continue
            dep = dependency(D, a, b, f, m, fa=fa, fb=fb)
            dep["ci"] = boot_fold(D, a, b, f, m, fa=fa, fb=fb)
            rows[(f, gn)] = dep
    return rows


def H_P2(D):
    """Locus: low-speed gain >= 3 % with CI lower > 0 in >= 2 of {hotel, univ, zara02}, and the moving group
    no worse than -2 % on every primary fold."""
    out = {}
    for tag, a, b in (("bezier", "C1inc_P2", "C1_inc"), ("art", "A0_P2", "A0")):
        if not have(D, a, b):
            continue
        t = _group_table(D, a, b)
        low_ok = sum(1 for f in ("hotel", "univ", "zara02") if (f, "low") in t
                     and t[(f, "low")]["gain"] >= LOCUS_LOW and t[(f, "low")]["ci"][0] > 0)
        mov_ok = all(t[(f, "moving")]["gain"] >= LOCUS_MOVING for f in PRIMARY if (f, "moving") in t)
        v = "LOW_SPEED_LOCUS" if low_ok >= 2 and mov_ok else ("LOW_GAIN_MOVING_COST" if low_ok >= 2 else "NOT_SHOWN")
        out[tag] = {"verdict": v, "n_low_folds_ok": low_ok, "moving_ok": mov_ok,
                    "table": {f"{f}|{g}": r for (f, g), r in t.items()}}
    return out


def H_P3(D):
    """Physics modes without gate/noise vs the current gated, noise-trained Bezier (O6 variant)."""
    if not have(D, "C1inc_P2", "C3phi_inc_N2", "C3phi6_N3"):
        return None
    c = compare(D, "C1inc_P2", "C3phi_inc_N2")
    lo = c["macro4_ci"][0]
    if c["macro4"] >= SUP_MACRO4 and lo > 0:
        v = "SUPERIOR"
    elif c["macro4"] >= NI_MACRO4 and lo >= NI_LO:
        v = "NON_INFERIOR"
    else:
        v = "INFERIOR_OR_UNCLEAR"
    c["verdict"] = v
    c["vs_C3phi6_N3"] = compare(D, "C1inc_P2", "C3phi6_N3")
    return c


def H_P4(D):
    """Is observation-noise training still compatible once the prior is a mode (not mixed in)?"""
    out = {}
    for tag, a, b in (("bezier", "C1inc_P2_N2", "C1inc_P2"), ("art", "A0_P2_N2", "A0_P2")):
        if not have(D, a, b):
            continue
        c = compare(D, a, b)
        ucy_ok = all(c["folds"][f][0] >= NOISE_UCY_MIN for f in UCY)
        biwi = float(np.mean([c["folds"][f][0] for f in BIWI]))
        ucy_cost = any(c["folds"][f][0] <= NOISE_UCY_MIN and c["folds"][f][1] <= -Z for f in UCY)
        c["verdict"] = ("NOISE_COMPATIBLE" if ucy_ok and biwi > 0 else "NOISE_COSTS_UCY" if ucy_cost else "MIXED")
        c["biwi_mean_gain"] = biwi
        out[tag] = c
    return out


def H_P5(D):
    if not have(D, "C1inc_P2", "A0_P2", "C1_inc", "A0"):
        return None
    gap_new = fold_gz(D, "C1inc_P2", "A0_P2", "univ")
    gap_old = fold_gz(D, "C1_inc", "A0", "univ")
    ci = boot_fold(D, "C1inc_P2", "A0_P2", "univ")
    v = ("GAP_CLOSED" if abs(gap_new[0]) < GAP_EQ else
         "GAP_REMAINS" if gap_new[0] <= -GAP_EQ and ci[1] < 0 else "UNCLEAR")
    return {"verdict": v, "univ_gap_with_physics": gap_new, "univ_gap_ci": ci, "univ_gap_without": gap_old,
            "all": compare(D, "C1inc_P2", "A0_P2")}


def degradation(D, arm, sk="0.020"):
    return {f: float(np.mean([100.0 * (D["rob"][(f, arm, s, sk)] / D["ss"][(f, arm, s)] - 1.0) for s in D["seeds"]]))
            for f in FOLDS}


def H_P6(D):
    out = {}
    for a, b in (("C1inc_P2", "C1_inc"), ("A0_P2", "A0"), ("C1inc_P2_N2", "C1_inc"), ("C1inc_P3", "C1_inc")):
        if not have(D, a, b):
            continue
        da, db = degradation(D, a), degradation(D, b)
        delta = {f: da[f] - db[f] for f in FOLDS}
        mean = float(np.mean(list(delta.values())))
        out[f"{a}_vs_{b}"] = {"verdict": "ROBUST" if mean <= E_DELTA_PTS else "NOISE_SENSITIVE",
                              "mean_extra_pts": mean, "per_fold_extra_pts": delta, "deg_a": da, "deg_b": db}
    out["reference_deg_2cm"] = {a: degradation(D, a) for a in ("C3phi_inc_N2", "C3phi6_N3", "A0_N2") if have(D, a)}
    return out


def H_P7(D):
    if not have(D, "C1inc_P3", "C1inc_P2"):
        return None
    c = compare(D, "C1inc_P3", "C1inc_P2")
    c["verdict"] = {"SUPPORTED": "MEAN4_HELPS", "DIRECTIONAL": "MEAN4_HELPS_DIRECTIONAL",
                    "HARMFUL": "MEAN4_HURTS"}.get(sup_verdict(c), "NO_DIFFERENCE_SHOWN")
    return c


def H_IB(D):
    if not have(D, "C1_inc_noIB", "C1_inc"):
        return None
    c = compare(D, "C1_inc_noIB", "C1_inc")
    c["verdict"] = {"SUPPORTED": "DROP_IB", "DIRECTIONAL": "DROP_IB_DIRECTIONAL",
                    "HARMFUL": "KEEP_IB"}.get(sup_verdict(c), "INCONCLUSIVE")
    c["univ_ci"] = boot_fold(D, "C1_inc_noIB", "C1_inc", "univ")
    return c


def M_DIV(D):
    """Division of labour (descriptive): best-of-18 learned modes of C1inc_P2 vs the best-of-18 of C1inc_K18,
    per speed group. Negative on static = learned modes left the standers to the physics modes."""
    if not have(D, "C1inc_P2", "C1inc_K18") or not all((f, "C1inc_P2") in D["win"] and "err_l" in D["win"][(f, "C1inc_P2")] for f in FOLDS):
        return None
    t = _group_table(D, "C1inc_P2", "C1inc_K18", fa="err_l", fb="err")
    return {f"{f}|{g}": {"gain_learned_only": r["gain"], "ci": r["ci"]} for (f, g), r in t.items()}


def H_CONF(D57, D55):
    """Confirmation round: P55 comparisons re-measured on fresh seeds 47-51, and the 10-seed pool."""
    if D55 is None:
        return None
    P = pool(D57, D55)
    out = {}
    for a, b in CONF_PAIRS:
        if not (have(D57, a, b) and have(D55, a, b)):
            continue
        rows, n_agree, n_rev, n_tested = {}, 0, 0, 0
        for f in FOLDS:
            g55, z55 = fold_gz(D55, a, b, f)
            g57, z57 = fold_gz(D57, a, b, f)
            gp, zp = fold_gz(P, a, b, f)
            st = "untested"
            if abs(z55) >= Z:
                n_tested += 1
                if np.sign(g57) == np.sign(g55):
                    st, n_agree = "agree", n_agree + 1
                elif abs(z57) >= Z:
                    st, n_rev = "REVERSED", n_rev + 1
                else:
                    st = "weak"
            rows[f] = {"p55": (g55, z55), "p57": (g57, z57), "pooled10": (gp, zp), "status": st}
        v = ("REPLICATED" if n_rev == 0 and n_tested and n_agree >= np.ceil(2 * n_tested / 3) else
             "REVERSED" if n_rev else "PARTIAL" if n_tested else "NOTHING_TO_TEST")
        out[f"{a}_vs_{b}"] = {"verdict": v, "folds": rows, "pooled_macro4": macro_gz(P, a, b)}
    return out


def final_selection(D):
    """Pre-registered: among SEL_CANDIDATES (simplest first), drop any with a fold worse than A0_N2 by > 3 %
    at z <= -2; pick the lowest macro4 minFDE; within 0.5 % of the best, take the earliest (simplest).
    Top-1 flag (reported, not excluding): Top1_FDE macro4 worse than C3phi_inc_N2 by > 5 % at z <= -2."""
    if not have(D, "A0_N2"):
        return {"choice": None, "eligible": [], "note": "A0_N2 absent: no selection in this stage"}
    elig = []
    for a in SEL_CANDIDATES:
        if not have(D, a):
            continue
        c = compare(D, a, "A0_N2", boot=False)
        if not any(g <= SEL_HARM and z <= -Z for g, z in c["folds"].values()):
            elig.append((a, macro(D, a)))
    if not elig:
        return {"choice": None, "eligible": []}
    best = min(m for _, m in elig)
    choice = next(a for a, m in elig if gain(m, best) > -SEL_TIE)
    t1 = (macro_gz(D, choice, "C3phi_inc_N2", key="top1") if choice != "C3phi_inc_N2" and have(D, "C3phi_inc_N2")
          else (0.0, 0.0))
    return {"choice": choice, "macro4": macro(D, choice), "eligible": elig,
            "vs_A0_N2": compare(D, choice, "A0_N2"), "top1_vs_C3phi_inc_N2": t1,
            "top1_flag": bool(t1[0] <= TOP1_FLAG and t1[1] <= -Z),
            "deg_2cm": degradation(D, choice)}


# ============================================================================ manipulation checks
def manipulation_checks(D):
    mc = {"MC-P1": {}, "MC-P3": {}, "MC-P4": {}, "MC-P5": {}, "MC-P6": {}, "MC-K18": {}, "MC-L": {},
          "MC-E": {}, "MC-N": {}}
    ok = {k: True for k in mc}
    for (f, a, s), r in D["res"].items():
        bz = r.get("bz_checks", {})
        tag = f"{f}_{a}_s{s}"
        if r.get("dec_params") != EXPECTED_DEC_PARAMS[a] or bz.get("k_total", EXPECTED_K[a]) != EXPECTED_K[a] \
                or bz.get("n_learned", EXPECTED_NL[a]) != EXPECTED_NL[a]:
            ok["MC-P3"] = False
            mc["MC-P3"][tag] = (r.get("dec_params"), bz.get("k_total"), bz.get("n_learned"))
        if not all(k in r.get("robust_eval", {}) for k in ("0.010", "0.020")):
            ok["MC-E"] = False
            mc["MC-E"][tag] = "missing"
        if abs(float(r.get("sigma", 0.0)) - SIGMA.get(a, 0.0)) > 1e-9:
            ok["MC-N"] = False
            mc["MC-N"][tag] = r.get("sigma")
        hist = r.get("history", [])
        fr = [h["ib_phys_masked_frac"] for h in hist if "ib_phys_masked_frac" in h]
        is_bz_phys = a in PHYS_ARMS and not a.startswith("A0")
        if is_bz_phys and (not fr or not np.all(np.isfinite(fr)) or max(fr) <= 0):
            ok["MC-P6"] = False
            mc["MC-P6"][tag] = fr[:3]
        if not is_bz_phys and fr and max(fr) > 0:
            ok["MC-P6"] = False
            mc["MC-P6"][tag] = "non-physics arm masked windows"
        if a in PHYS_ARMS:
            pe = bz.get("phys_exact_maxabs_m")
            if pe is None or pe > 1e-5:
                ok["MC-P1"] = False
                mc["MC-P1"][tag] = pe
        if a == "C1inc_K18" and (bz.get("k_total") != 18 or bz.get("n_learned") != 18):
            ok["MC-K18"] = False
            mc["MC-K18"][tag] = (bz.get("k_total"), bz.get("n_learned"))
    # MC-P4 / MC-P5 on seed-averaged windows: physics used, used where expected, confidence head
    for a in PHYS_ARMS:
        if not have(D, a):
            continue
        rates = {}
        for f in FOLDS:
            w = D["win"].get((f, a))
            if w is None or "pw" not in w:
                continue
            g = w["group"]
            by = {gn: float(w["pw"][g == i].mean()) if (g == i).any() else None for i, gn in enumerate(GROUPS)}
            overall = float(w["pw"].mean())
            t1 = float(w["t1p"].mean())
            rates[f] = {"overall": overall, "by_group": by, "top1_phys": t1,
                        "top1_over_win": t1 / overall if overall > 0 else None}
            if overall < MC_P4_MIN or (by["static"] is not None and by["moving"] is not None and by["static"] <= by["moving"]):
                ok["MC-P4"] = False
            if overall > MC_P4_WARN:
                mc["MC-P4"].setdefault("WARN_high_rate", []).append(f"{f}_{a}")
        mc["MC-P4"][a] = rates
        mc["MC-P5"][a] = {f: v["top1_over_win"] for f, v in rates.items()}
    for a in D["arms"]:
        lat = [D["res"][(f, a, s)].get("bz_checks", {}).get("lat_v5_ms") for f in FOLDS for s in D["seeds"]
               if (f, a, s) in D["res"]]
        lat = [x for x in lat if x is not None]
        mc["MC-L"][a] = float(np.median(lat)) if lat else None
    ok["MC-L"] = all(v is not None for v in mc["MC-L"].values())
    ok["MC-P5"] = True                                    # descriptive
    mc["pass"] = ok
    return mc


def mc_repro(D):
    out = {}
    for a, ref in P55_MEANS.items():
        if not have(D, a):
            continue
        dm = abs(float(gain(macro(D, a, PRIMARY), np.mean([ref[f] for f in PRIMARY]))))
        df = {f: abs(float(gain(seed_vals(D, f, a).mean(), ref[f]))) for f in FOLDS}
        bad = [f for f, v in df.items() if v > REPRO_FOLD]
        out[a] = {"pass": dm <= REPRO_MACRO and not bad, "pass_except_eth": dm <= REPRO_MACRO and bad in ([], ["eth"]),
                  "macro4_absdiff_pct": dm, "fold_absdiff_pct": df}
    return out


# ============================================================================ main
def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def _dig(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def analyze(runs: Path, out: Path, runs55: Path | None = None, boot: int = BOOT_B, stage: str = "GO") -> dict:
    global BOOT_B
    BOOT_B = boot
    D = load_runs(runs, arms=STAGE_ARMS[stage])
    if D["missing"]:
        raise RuntimeError(f"stage {stage}: missing or failed runs ({len(D['missing'])}): {D['missing'][:10]}")
    D55 = None
    if runs55 is not None:
        D55 = load_runs(runs55, arms=tuple(P55_MEANS), seeds=SEEDS55, need_npz=False)
        if D55["missing"]:
            raise RuntimeError(f"Phase 55 runs missing: {D55['missing'][:10]}")
    S = {"study": "EXP-BZ-PHYS-V22S", "stage": stage, "arms": D["arms"], "n_runs": len(D["res"]), "boot_B": BOOT_B,
         "mc_repro": mc_repro(D), "mc": manipulation_checks(D),
         "H_P1": H_P1(D), "H_P1_iso": H_P1_iso(D), "H_P2": H_P2(D), "H_P3": H_P3(D), "H_P4": H_P4(D),
         "H_P5": H_P5(D), "H_P6": H_P6(D), "H_P7": H_P7(D), "H_IB": H_IB(D), "M_DIV": M_DIV(D),
         "H_CONF": H_CONF(D, D55), "final_selection": final_selection(D),
         "H_P1_T2": H_P1_T2(runs) if (runs / f"hotel_C1inc_P2_s{SEEDS_T2[0]}").is_dir() else None,
         "secondary_macro4": {a: {"minFDE": macro(D, a), "minADE": macro(D, a, key="ade"),
                                  "Top1_FDE": macro(D, a, key="top1"), "brier_minFDE": macro(D, a, key="brier")}
                              for a in D["arms"]}}
    g = lambda *ks: _dig(S, ks)                                               # noqa: E731
    S["flags"] = {"H_P1_bezier": g("H_P1", "bezier_primary", "verdict"), "H_P1_art": g("H_P1", "art_secondary", "verdict"),
                  "H_P2_bezier": g("H_P2", "bezier", "verdict"), "H_P3": g("H_P3", "verdict"),
                  "H_P4_bezier": g("H_P4", "bezier", "verdict"), "H_P5": g("H_P5", "verdict"),
                  "H_P6_bezier": g("H_P6", "C1inc_P2_vs_C1_inc", "verdict"), "H_P7": g("H_P7", "verdict"),
                  "H_IB": g("H_IB", "verdict"), "final_choice": g("final_selection", "choice"),
                  "H_P1_T2": g("H_P1_T2", "verdict"),
                  "run_stage_T2": g("H_P1", "bezier_primary", "verdict") == "DIRECTIONAL" and S["H_P1_T2"] is None,
                  "mc_all_pass": all(S["mc"]["pass"].values())}
    out.mkdir(parents=True, exist_ok=True)
    (out / "BZPHYS_SUMMARY.json").write_text(json.dumps(_py(S), indent=1, ensure_ascii=False))
    with open(out / "T_fold_means.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["arm"] + [f"{f}_mean" for f in FOLDS] + [f"{f}_sd" for f in FOLDS] + ["macro4", "macro5"])
        for a in D["arms"]:
            v = [seed_vals(D, f, a) for f in FOLDS]
            wr.writerow([a] + [f"{x.mean():.5f}" for x in v] + [f"{x.std(ddof=1):.5f}" for x in v]
                        + [f"{macro(D, a):.5f}", f"{macro(D, a, FOLDS):.5f}"])
    with open(out / "T_groups.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["comparison", "fold", "group", "windows", "tracks", "top10_window_share", "gain_pct",
                     "ci_lo", "ci_hi", "gain_drop_top3", "top10_gain_share"])
        for tag in S["H_P2"]:
            for k, r in S["H_P2"][tag]["table"].items():
                f, g = k.split("|")
                wr.writerow([tag, f, g, r["windows"], r.get("tracks"), f"{r.get('top10_window_share', np.nan):.3f}",
                             f"{r['gain']:.2f}", f"{r['ci'][0]:.2f}", f"{r['ci'][1]:.2f}",
                             f"{r.get('gain_drop_top3', np.nan):.2f}", f"{r.get('top10_gain_share', np.nan):.3f}"])
    print("[bzphys] flags:", json.dumps(_py(S["flags"])))
    return S


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--runs55", type=Path, default=None)
    ap.add_argument("--boot", type=int, default=BOOT_B)
    ap.add_argument("--stage", choices=tuple(STAGE_ARMS), default="GO",
                    help="arm set run in Stage T, as decided by Stage 0 (STAGE0_SUMMARY.json 'decision')")
    a = ap.parse_args()
    analyze(a.runs, a.out, a.runs55, a.boot, a.stage)


if __name__ == "__main__":
    main()

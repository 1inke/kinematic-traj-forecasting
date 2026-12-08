"""EXP-N2-KNOWN analysis: manipulation checks, predictions P1-P3, decision.

Usage: python -I analyze_known.py --runs <runs_dir> --out KNOWN_SUMMARY.json
Run dirs are named {fold}_{arm}_s{seed} and hold RESULT.json + INJ.npz. Missing runs are reported, not fatal.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import known_lib as K  # noqa: E402

BOOT_B, BOOT_SEED = 2000, 20261208
# pre-registered thresholds
MCA_BEN0, MCA_RATIO, MCA_MONO_TOL, MCA_DIST = 0.10, 1.0 / 3.0, 0.01, 0.02
MCB_MED, MCB_P95 = 0.05, 0.15
MCC_INPOOL, MCD_HASD = 0.90, 0.90
P1_GAP, P2_GAP, P2_MONO_TOL = 0.30, 0.20, 0.02
P3_INT, P3_STRONG_HI, P3_DIST_TOL = 0.10, 0.50, 0.02
FLOOR, CEIL, CALIB_LO, CALIB_HI = 0.05, 0.95, 0.10, 0.90
PRIMARY = "N2_l1e2"
LAM_ARMS = ("N2_l1e3", "N2_l1e2", "N2_l5e2")
P3_PAIR = ("N2_l1e3", "N2_l5e2")
WEAK = (15.0, 35.0)
AVG = ("ar_L", "ar_D", "delta_L", "delta_D", "beta_L", "beta_D", "fde_full", "fde_noL", "fde_noD",
       "joint_full", "joint_noL", "joint_noD")


def load(runs: Path):
    tabs, res, missing = {}, {}, []
    for fold in K.FOLDS:
        for arm in K.ARMS:
            per = []
            for s in K.SEEDS:
                d = runs / f"{fold}_{arm}_s{s}"
                if not (d / "INJ.npz").is_file():
                    missing.append(d.name)
                    continue
                z = dict(np.load(d / "INJ.npz", allow_pickle=False))
                per.append((s, z))
                res[(fold, arm, s)] = json.loads((d / "RESULT.json").read_text())
            if not per:
                continue
            keys = per[0][1]["key"]
            same = all(np.array_equal(z["key"], keys) for _, z in per)
            t = {k: per[0][1][k] for k in ("key", "level", "inpool_L", "inpool_D", "has_D", "host_track", "dist_L",
                                           "dist_D")}
            t["same_keys_across_seeds"] = same
            for k in AVG:
                t[k] = np.nanmean(np.stack([z[k] for _, z in per]), axis=0) if same else per[0][1][k]
            t["per_seed"] = {s: z for s, z in per}
            tabs[(fold, arm)] = t
    return tabs, res, missing


def boot(stat, groups: np.ndarray, alpha=0.05):
    """Track-cluster bootstrap CI of stat(idx)."""
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    rng = np.random.default_rng(BOOT_SEED)
    pt = stat(np.arange(len(groups)))
    vals = []
    for _ in range(BOOT_B):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[g] for g in pick])
        v = stat(idx)
        if v == v:
            vals.append(v)
    lo, hi = (np.quantile(vals, [alpha / 2, 1 - alpha / 2]) if vals else (np.nan, np.nan))
    return {"est": float(pt), "lo": float(lo), "hi": float(hi)}


def _m(x, idx, mask):
    sel = idx[mask[idx]]
    v = x[sel]
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else np.nan


def dependency(t):
    tr = t["host_track"]
    u, c = np.unique(tr, return_counts=True)
    return {"n_items": int(len(tr)), "n_tracks": int(len(u)), "top10_track_share": float(np.sort(c)[::-1][:10].sum() / len(tr))}


def mc_a(t):
    """Benefit on B1_inj (full attention): host minFDE with vs without the injected agent (ratio of means)."""
    lv, out = t["level"], {}
    for a in K.LEVELS_DEG:
        m = lv == a
        out[int(a)] = boot(lambda i: 1 - _m(t["fde_full"], i, m) / _m(t["fde_noL"], i, m), t["host_track"])
        out[f"joint_m_{int(a)}"] = float(np.mean(t["joint_noL"][m] - t["joint_full"][m])) if m.any() else None
    hd = t["has_D"]
    out["D"] = boot(lambda i: 1 - _m(t["fde_full"], i, hd) / _m(t["fde_noD"], i, hd), t["host_track"])
    b = [out[int(a)]["est"] for a in K.LEVELS_DEG]
    out["pass"] = bool(out[0]["est"] >= MCA_BEN0 and out[0]["lo"] > 0 and b[3] <= b[0] * MCA_RATIO
                       and all(b[i + 1] <= b[i] + MCA_MONO_TOL for i in range(3)) and abs(out["D"]["est"]) <= MCA_DIST)
    return out


def ar_level(t, a, idx=None, key="ar_L"):
    idx = np.arange(len(t["key"])) if idx is None else idx
    m = (t["level"] == a) & t["inpool_L"]
    return _m(t[key], idx, m)


def p1(t):
    m = (t["level"] == 0.0) & t["inpool_L"] & t["inpool_D"] & t["has_D"]
    diff = t["ar_L"] - t["ar_D"]
    r = boot(lambda i: _m(diff, i, m), t["host_track"])
    seeds = []
    for s, z in t["per_seed"].items():
        d = z["ar_L"] - z["ar_D"]
        seeds.append(float(np.nanmean(d[m])) if m.any() else np.nan)
    r["seed_pos"] = int(sum(x > 0 for x in seeds))
    r["AR_L0"] = ar_level(t, 0.0)
    r["AR_D"] = _m(t["ar_D"], np.arange(len(t["key"])), t["inpool_D"] & t["has_D"])
    r["pass"] = bool(r["est"] >= P1_GAP and r["lo"] > 0 and r["seed_pos"] >= 2)
    return r


def p2(t):
    ar = {int(a): ar_level(t, a) for a in K.LEVELS_DEG}
    r = boot(lambda i: ar_level(t, 0.0, i) - ar_level(t, 70.0, i), t["host_track"])
    vals = [ar[int(a)] for a in K.LEVELS_DEG]
    mono = all(vals[i + 1] <= vals[i] + P2_MONO_TOL for i in range(3))
    r.update(AR_by_level=ar, monotone=bool(mono), pass_=bool(r["est"] >= P2_GAP and r["lo"] > 0 and mono))
    r["pass"] = r.pop("pass_")
    return r


def p3(t_lo, t_hi):
    """Price hits weak leaders harder than strong ones: interaction D_a, a in WEAK (97.5% CI)."""
    assert np.array_equal(t_lo["key"], t_hi["key"])
    out, best = {}, None
    for a in WEAK:
        ceil_floor = ar_level(t_lo, a) <= FLOOR or ar_level(t_hi, a) >= CEIL
        st = lambda i, a=a: ((ar_level(t_lo, a, i) - ar_level(t_hi, a, i)) - (ar_level(t_lo, 0.0, i) - ar_level(t_hi, 0.0, i)))
        r = boot(st, t_lo["host_track"], alpha=0.025)
        r["ceiling_or_floor"] = bool(ceil_floor)
        out[int(a)] = r
        if not ceil_floor and (best is None or r["est"] > best["est"]):
            best = r
    strong_hi = ar_level(t_hi, 0.0)
    allD = np.arange(len(t_lo["key"]))
    d_lo = _m(t_lo["ar_D"], allD, t_lo["inpool_D"] & t_lo["has_D"])
    d_hi = _m(t_hi["ar_D"], allD, t_hi["inpool_D"] & t_hi["has_D"])
    out.update(AR_L0_hi=strong_hi, AR_D_lo=d_lo, AR_D_hi=d_hi)
    if best is None:
        out["status"] = "UNTESTABLE"
    else:
        ok = best["est"] >= P3_INT and best["lo"] > 0 and strong_hi >= P3_STRONG_HI and d_hi <= d_lo + P3_DIST_TOL
        out["status"] = "PASS" if ok else "FAIL"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tabs, res, missing = load(Path(a.runs))
    S = {"missing_runs": missing, "folds": {}, "mc": {}}
    # global MCs
    shas = {}
    for (f, arm, s), r in res.items():
        shas.setdefault(f, set()).add(r["inj_test"]["items_sha256"])
    S["mc"]["T_items_identical"] = {f: len(v) == 1 for f, v in shas.items()}
    S["mc"]["P_params_equal"] = len({r["n_params"] for r in res.values()}) == 1
    for f in K.FOLDS:
        F = {}
        anyt = next((tabs[(f, arm)] for arm in K.ARMS if (f, arm) in tabs), None)
        if anyt is None:
            continue
        F["dependency"] = dependency(anyt)
        F["MC_C_inpool"] = {"L": float(np.mean(anyt["inpool_L"])), "D": float(np.mean(anyt["inpool_D"][anyt["has_D"]]))}
        F["MC_C_pass"] = F["MC_C_inpool"]["L"] >= MCC_INPOOL and F["MC_C_inpool"]["D"] >= MCC_INPOOL
        F["MC_D_hasD"] = float(np.mean(anyt["has_D"]))
        dd = np.abs(anyt["dist_D"] - anyt["dist_L"])[anyt["has_D"]]
        F["MC_B_dist"] = {"median": float(np.median(dd)), "p95": float(np.quantile(dd, 0.95))}
        F["MC_B_pass"] = F["MC_B_dist"]["median"] <= MCB_MED and F["MC_B_dist"]["p95"] <= MCB_P95
        F["MC_A"] = mc_a(tabs[(f, "B1_inj")]) if (f, "B1_inj") in tabs else None
        F["P1"] = {arm: p1(tabs[(f, arm)]) for arm in ("N2_l0",) + LAM_ARMS + ("W2C_inj",) if (f, arm) in tabs}
        F["P2"] = {arm: p2(tabs[(f, arm)]) for arm in ("N2_l0",) + LAM_ARMS + ("W2C_inj",) if (f, arm) in tabs}
        if all((f, x) in tabs for x in P3_PAIR):
            F["P3"] = p3(tabs[(f, P3_PAIR[0])], tabs[(f, P3_PAIR[1])])
        F["clean_minFDE"] = {arm: float(np.mean([res[(f, arm, s)]["clean_test"]["minFDE"] for s in K.SEEDS
                                                 if (f, arm, s) in res])) for arm in K.ARMS
                             if any((f, arm, s) in res for s in K.SEEDS)}
        if f == "univ" and (f, PRIMARY) in tabs:  # leave-one-recording-out sensitivity on P1 for the primary arm
            t = tabs[(f, PRIMARY)]
            rec = np.array([k.split("|")[0] for k in t["key"]])
            F["P1_by_recording"] = {}
            for rname in np.unique(rec):
                sub = {k: (v[rec == rname] if isinstance(v, np.ndarray) and v.shape[:1] == rec.shape else v)
                       for k, v in t.items() if k != "per_seed"}
                sub["per_seed"] = {s: {k: z[k][rec == rname] for k in ("ar_L", "ar_D")} for s, z in t["per_seed"].items()}
                F["P1_by_recording"][rname] = p1(sub)
        S["folds"][f] = F
    # decision
    reasons = []
    folds = [f for f in K.FOLDS if f in S["folds"]]
    if missing:
        reasons.append(f"{len(missing)} runs missing")
    for f in folds:
        F = S["folds"][f]
        if not (F["MC_A"] and F["MC_A"]["pass"]):
            reasons.append(f"MC-A fail ({f})")
        if not F["MC_B_pass"]:
            reasons.append(f"MC-B fail ({f})")
        if not F["MC_C_pass"]:
            reasons.append(f"MC-C fail ({f})")
        if F["MC_D_hasD"] < MCD_HASD:
            reasons.append(f"MC-D fail ({f})")
    if not all(S["mc"]["T_items_identical"].values()):
        reasons.append("MC-T fail")
    if not S["mc"]["P_params_equal"]:
        reasons.append("MC-P fail")

    def both(fn):
        return all(fn(S["folds"][f]) for f in folds) if folds else False

    calib_fail = both(lambda F: all((F["P1"][x]["AR_L0"] <= CALIB_LO or F["P1"][x]["AR_D"] >= CALIB_HI)
                                    for x in LAM_ARMS if x in F["P1"]))
    p1_any = any(both(lambda F, x=x: x in F["P1"] and F["P1"][x]["pass"]) for x in LAM_ARMS)
    p1_pri = both(lambda F: PRIMARY in F["P1"] and F["P1"][PRIMARY]["pass"])
    p2_pri = both(lambda F: PRIMARY in F["P2"] and F["P2"][PRIMARY]["pass"])
    p3s = [S["folds"][f].get("P3", {}).get("status") for f in folds]
    if reasons:
        dec = "INCONCLUSIVE"
    elif calib_fail:
        dec = "CALIBRATION_FAIL"
    elif not p1_any:
        dec = "INFEASIBLE"
    elif p1_pri and not p2_pri:
        dec = "SELECTS_BUT_NOT_BY_BENEFIT"
    elif p1_pri and p2_pri:
        if all(s == "PASS" for s in p3s):
            dec = "FEASIBLE"
        elif any(s == "UNTESTABLE" for s in p3s):
            dec = "FEASIBLE_P3_UNTESTABLE"
        else:
            dec = "FEASIBLE_NO_PRICE_CONTROL"
    else:
        dec = "SELECTS_AT_OTHER_PRICE_ONLY"
    S["decision"] = {"decision": dec, "reasons": reasons, "P1_any_lambda": p1_any, "P1_primary": p1_pri,
                     "P2_primary": p2_pri, "P3_status": dict(zip(folds, p3s)), "primary_arm": PRIMARY}
    Path(a.out).write_text(json.dumps(S, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(json.dumps(S["decision"], indent=1))


if __name__ == "__main__":
    main()

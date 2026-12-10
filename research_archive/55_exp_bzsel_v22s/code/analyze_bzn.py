"""EXP-BZ-NOISE decision logic (core). I/O (loading RESULT.json / metrics.npz) is left to the local agent.

Inputs expected:
  seedsumm[(fold, arm, seed)] -> test minFDE (float)
  win[(fold, arm)]            -> dict(err=[W] seed-averaged per-window minFDE, track=[W] track ids,
                                      group=[W] speed group 0/1/2 from bzn_train_utils.speed_group)
  Windows are aligned across arms within a fold (same test set, same order) -- assert this.
"""
from __future__ import annotations

import numpy as np

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
UCY = ("univ", "zara01", "zara02")
SEEDS = (42, 43, 44, 45, 46)

# ---- pre-registered thresholds (design doc §5) ----
HOTEL_MIN = 3.0          # % gain on hotel
Z_ONE = 1.96             # single comparison
Z_BONF2 = 2.24           # two doses (Bonferroni, alpha 0.05 two-sided)
UCY_MAX_LOSS = 2.0       # % per UCY fold
EQUIV_FOLD = 1.5         # % for EQUIVALENT
DID_MIN = 3.0            # % difference-of-differences for "specific"
GATE_DID_MIN = 2.0
PHI_EQ_MACRO, PHI_EQ_FOLD = 1.0, 2.0
D_MIN, D_PARITY, D_GAP = 2.0, 1.5, 2.5
REPRO_MACRO, REPRO_FOLD = 2.0, 5.0
BOOT_B = 4000

P53 = {  # verified from research_archive/53_exp_bzopt_v22s RESULT.json (3-seed means)
    "C0": dict(eth=0.7172, hotel=0.2255, univ=0.3890, zara01=0.3155, zara02=0.2341),
    "C3": dict(eth=0.6873, hotel=0.2209, univ=0.3892, zara01=0.3154, zara02=0.2360),
    "C1": dict(eth=0.7478, hotel=0.2040, univ=0.4001, zara01=0.3150, zara02=0.2470),
    "A0": dict(eth=0.6733, hotel=0.1993, univ=0.3861, zara01=0.3228, zara02=0.2534),   # Phase 52
}


def gain(a, b):
    return 100.0 * (np.asarray(b) - np.asarray(a)) / np.asarray(b)


def seeds(ss, fold, arm):
    return np.array([ss[(fold, arm, s)] for s in SEEDS], dtype=float)


def gain_z(ss, a, b, fold):
    xa, xb = seeds(ss, fold, a), seeds(ss, fold, b)
    g = gain(xa.mean(), xb.mean())
    se = 100.0 * np.sqrt(xa.var(ddof=1) / len(xa) + xb.var(ddof=1) / len(xb)) / xb.mean()
    return float(g), float(g / se) if se > 0 else float("inf")


def macro(ss, arm, folds=FOLDS):
    return float(np.mean([seeds(ss, f, arm).mean() for f in folds]))


# ---------------------------------------------------------------- trajectory-cluster bootstrap
def _track_sums(win, fold, arms):
    trk = win[(fold, arms[0])]["track"]
    for a in arms[1:]:
        assert np.array_equal(win[(fold, a)]["track"], trk), f"window misalignment {fold} {a}"
    _, inv = np.unique(trk, return_inverse=True)
    n = np.bincount(inv)
    return n, [np.bincount(inv, win[(fold, a)]["err"]) for a in arms]


def boot_fold_gain(win, fold, a, b, B=BOOT_B, seed=0, did=None, q=(2.5, 97.5)):
    """Gain(a,b) on one fold; with did=(c,d) returns the CI of gain(a,b) - gain(c,d)."""
    arms = [a, b] + (list(did) if did else [])
    n, S = _track_sums(win, fold, arms)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for i in range(B):
        idx = rng.integers(len(n), size=len(n))
        m = [s[idx].sum() / n[idx].sum() for s in S]
        g = gain(m[0], m[1])
        out[i] = g - gain(m[2], m[3]) if did else g
    return np.percentile(out, q)


def boot_macro_gain(win, a, b, folds=FOLDS, B=BOOT_B, seed=0):
    rng = np.random.default_rng(seed)
    pre = {f: _track_sums(win, f, [a, b]) for f in folds}
    out = np.empty(B)
    for i in range(B):
        ma = mb = 0.0
        for f in folds:
            n, (sa, sb) = pre[f]
            idx = rng.integers(len(n), size=len(n))
            ma += sa[idx].sum() / n[idx].sum()
            mb += sb[idx].sum() / n[idx].sum()
        out[i] = gain(ma, mb)
    return np.percentile(out, [2.5, 97.5])


# ---------------------------------------------------------------- hypotheses
def _dose_pass(ss, win, arm, ref, z_req):
    gh, zh = gain_z(ss, arm, ref, "hotel")
    lo = boot_fold_gain(win, "hotel", arm, ref, q=(1.25, 98.75))[0]
    ucy = {f: gain_z(ss, arm, ref, f) for f in UCY}
    ok = (gh >= HOTEL_MIN and zh >= z_req and lo > 0
          and all(g >= -UCY_MAX_LOSS for g, _ in ucy.values()) and not any(z <= -z_req for _, z in ucy.values()))
    return ok, dict(hotel=(gh, zh, lo), ucy=ucy)


def H_N1(ss, win):
    """Primary: noise augmentation helps the gated Bezier head on hotel without hurting UCY."""
    res = {d: _dose_pass(ss, win, d, "C3", Z_BONF2) for d in ("C3_N1", "C3_N2")}
    hot = {d: gain_z(ss, d, "C3", "hotel") for d in res}
    ucy_bad = {d: sum(1 for f in UCY if (lambda g, z: g <= -2 and z <= -2)(*gain_z(ss, d, "C3", f))) for d in res}
    if any(ok for ok, _ in res.values()):
        v = "SUPPORTED"
    elif all(g <= -2 and z <= -2 for g, z in hot.values()) or all(n >= 2 for n in ucy_bad.values()):
        v = "REVERSED"
    elif all(abs(g) < EQUIV_FOLD for g, _ in hot.values()) and all(
            abs(gain_z(ss, d, "C3", f)[0]) < EQUIV_FOLD for d in res for f in UCY):
        v = "EQUIVALENT"
    else:
        v = "INCONCLUSIVE"
    passing = [d for d, (ok, _) in res.items() if ok]
    return dict(verdict=v, passing_doses=passing, detail={d: r for d, (_, r) in res.items()})


def H_N3_specificity(ss, win):
    """Per dose: difference-of-differences on hotel, gain(C3_Nx, C3) - gain(A0_Nx, A0)."""
    out = {}
    for x in ("N1", "N2"):
        g_bz, _ = gain_z(ss, f"C3_{x}", "C3", "hotel")
        g_art, z_art = gain_z(ss, f"A0_{x}", "A0", "hotel")
        lo, hi = boot_fold_gain(win, "hotel", f"C3_{x}", "C3", did=(f"A0_{x}", "A0"))
        did = g_bz - g_art
        if did >= DID_MIN and lo > 0:
            v = "BEZIER_GATE_SPECIFIC"
        elif g_art >= HOTEL_MIN and z_art >= Z_ONE and did < DID_MIN:
            v = "GENERAL_ROBUSTNESS"
        else:
            v = "UNCLEAR"
        out[x] = dict(verdict=v, did=did, did_ci=(lo, hi), gain_bz=g_bz, gain_art=g_art)
    return out


def H_N4_gate_needed(ss, win):
    did = gain_z(ss, "C3_N1", "C3", "hotel")[0] - gain_z(ss, "C0_N1", "C0", "hotel")[0]
    lo, hi = boot_fold_gain(win, "hotel", "C3_N1", "C3", did=("C0_N1", "C0"))
    return dict(verdict="GATE_NEEDED" if did >= GATE_DID_MIN and lo > 0 else "NOT_SHOWN", did=did, ci=(lo, hi))


def H_N5_final(ss, win, n1_res):
    """Same-recipe comparison: the passing Bezier dose (N1 preferred if both pass) vs ART with that dose;
    also vs plain A0. If no dose passes, C3 vs A0."""
    pd_ = n1_res["passing_doses"]
    bz = "C3_N1" if "C3_N1" in pd_ else (pd_[0] if pd_ else "C3")
    same = {"C3_N1": "A0_N1", "C3_N2": "A0_N2", "C3": "A0"}[bz]
    out = {"bezier_arm": bz, "same_recipe_ref": same}
    for ref in dict.fromkeys((same, "A0")):
        g5 = gain(macro(ss, bz), macro(ss, ref))
        gh = gain_z(ss, bz, ref, "hotel")[0]
        ci = boot_macro_gain(win, bz, ref)
        v = ("PARITY_OR_BETTER" if g5 >= 0 and gh >= -3.0 else
             "WORSE" if g5 <= -1.5 and ci[1] < 0 else "MIXED")
        out[ref] = dict(verdict=v, macro5=g5, ci=ci, hotel=gh, folds={f: gain_z(ss, bz, ref, f) for f in FOLDS})
    return out


def H_R1_real_noise(ss, win):
    ok, det = _dose_pass(ss, win, "C3_W15", "C3", Z_ONE)
    did = gain_z(ss, "C3_W15", "C3", "hotel")[0] - gain_z(ss, "A0_W15", "A0", "hotel")[0]
    ci = boot_fold_gain(win, "hotel", "C3_W15", "C3", did=("A0_W15", "A0"))
    vs_syn = gain_z(ss, "C3_W15", "C3_N1", "hotel")
    return dict(verdict="SUPPORTED" if ok else "NOT_SUPPORTED", detail=det, did=did, did_ci=ci, vs_C3_N1=vs_syn)


def H_R2_phi_gate(ss, win):
    g5 = gain(macro(ss, "C3phi"), macro(ss, "C3"))
    fold = {f: gain_z(ss, "C3phi", "C3", f) for f in FOLDS}
    eq = abs(g5) < PHI_EQ_MACRO and all(abs(g) < PHI_EQ_FOLD for g, _ in fold.values())
    return dict(verdict="EQUIVALENT_LIGHTER" if eq else "DIFFERENT", macro5=g5, folds=fold,
                with_noise_hotel=gain_z(ss, "C3phi_N1", "C3_N1", "hotel"))


def H_D(ss, arm):
    """arm in {'C1_inc','C1_noIB'}: does it close C1's gap to ART on univ and eth?"""
    own = {f: gain_z(ss, arm, "C1", f) for f in ("univ", "eth")}
    gap_new = {f: gain_z(ss, arm, "A0", f)[0] for f in ("univ", "eth")}
    gap_old = {f: gain_z(ss, "C1", "A0", f)[0] for f in ("univ", "eth")}
    closes = all(own[f][0] >= D_MIN and own[f][1] >= 2.0 for f in own) or all(
        abs(gap_new[f]) < D_PARITY and gap_old[f] <= -D_GAP for f in gap_new)
    return dict(verdict="EXPLAINS_GAP" if closes else "NOT_SHOWN", vs_C1=own, gap_to_A0_new=gap_new,
                gap_to_A0_old=gap_old)


def MC_repro(ss):
    out = {}
    for arm in ("C0", "C3", "C1", "A0"):
        dm = abs(gain(macro(ss, arm), np.mean(list(P53[arm].values()))))
        df = {f: abs(gain(seeds(ss, f, arm).mean(), P53[arm][f])) for f in FOLDS}
        out[arm] = dict(pass_=dm <= REPRO_MACRO and max(df.values()) <= REPRO_FOLD, macro_absdiff=dm, fold_absdiff=df)
    return out


def group_table(win, fold, arms, groups=(0, 1, 2)):
    """Stage-0 style breakdown (static / slow / moving) for the mechanism report (descriptive)."""
    rows = []
    for g in groups:
        m = win[(fold, arms[0])]["group"] == g
        rows.append(dict(group=g, n=int(m.sum()), n_tracks=int(len(np.unique(win[(fold, arms[0])]["track"][m]))),
                         **{a: float(win[(fold, a)]["err"][m].mean()) for a in arms}))
    return rows

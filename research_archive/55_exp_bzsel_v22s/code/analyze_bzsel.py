"""EXP-BZ-SEL decision logic (core). Reuses the statistics of analyze_bzn (Phase 54).

Inputs (as in Phase 54):
  ss[(fold, arm, seed)]  -> test minFDE
  win[(fold, arm)]       -> dict(err=[W] seed-averaged per-window minFDE, track=[W], group=[W])
  gw[(fold, arm)]        -> dict(static=[5], slow=[5], moving=[5]) seed-averaged gate weights (gate arms)
  rob[(fold, arm, sigma)]-> seed-averaged test minFDE with test-time noise sigma (E-stage)
"""
from __future__ import annotations

import numpy as np

from analyze_bzn import FOLDS, UCY, boot_fold_gain, boot_macro_gain, gain, gain_z, macro, seeds  # noqa: F401

Z = 2.0
UCY_GAIN_MIN = 1.0        # % univ improvement that counts as "cost reduced"
HOTEL_KEEP = -2.0         # % hotel may lose at most this much while reducing the UCY cost
HOTEL_MIN = 5.0           # % hotel gain over the no-noise gate for the overall check
UCY_MAX_LOSS = 1.5        # % per UCY fold for the overall check
SEL_W_MIN = 0.10          # UCY-moving w_last must be at least this much higher than with phi5 (mechanism)
EQ_MACRO, EQ_FOLD = 1.0, 2.0
INC_MACRO, INC_FOLD, INC_HARM = 1.0, 2.0, -2.0
D_EQ, D_MIN = 1.5, 2.0
A_EQ_MACRO, A_EQ_FOLD = 1.0, 2.0
A_PRIOR_ZARA02 = 5.0
FINAL_HARM, FINAL_TIE = -3.0, 0.5
P54 = {  # verified from research_archive/54_exp_bzn_v22s RESULT.json (5-seed means)
    "C3phi": dict(eth=0.6667, hotel=0.2221, univ=0.3928, zara01=0.3182, zara02=0.2361),
    "C1_inc": dict(eth=0.7026, hotel=0.2010, univ=0.3928, zara01=0.3146, zara02=0.2535),
    "A0": dict(eth=0.6865, hotel=0.2074, univ=0.3845, zara01=0.3214, zara02=0.2603),
    "A0_N2": dict(eth=0.7007, hotel=0.2004, univ=0.3905, zara01=0.3210, zara02=0.2510),
}


def _folds(ss, a, b):
    return {f: gain_z(ss, a, b, f) for f in FOLDS}


def H_S1_selective(ss, win, gw):
    """Primary: phi6 reduces the UCY cost of noise while keeping the hotel gain (C3phi6_N2 vs C3phi_N2)."""
    fz = _folds(ss, "C3phi6_N2", "C3phi_N2")
    lo_univ = boot_fold_gain(win, "univ", "C3phi6_N2", "C3phi_N2")[0]
    w6 = np.mean([gw[(f, "C3phi6_N2")]["moving"][1] for f in UCY])
    w5 = np.mean([gw[(f, "C3phi_N2")]["moving"][1] for f in UCY])
    ok = fz["univ"][0] >= UCY_GAIN_MIN and fz["univ"][1] >= Z and lo_univ > 0 and fz["hotel"][0] >= HOTEL_KEEP
    harm = fz["univ"][0] <= -UCY_GAIN_MIN and fz["univ"][1] <= -Z
    v = "SUPPORTED" if ok else ("REVERSED" if harm else "INCONCLUSIVE")
    overall = _folds(ss, "C3phi6_N2", "C3phi")
    overall_ok = (overall["hotel"][0] >= HOTEL_MIN and overall["hotel"][1] >= 2.24
                  and all(overall[f][0] >= -UCY_MAX_LOSS for f in UCY))
    return dict(verdict=v, folds=fz, univ_boot_lo=lo_univ, mech_wlast_ucy_moving=(w6, w5),
                mech_pass=(w6 - w5) >= SEL_W_MIN, overall_vs_C3phi=overall, overall_pass=overall_ok)


def H_S2_prior_path(ss, win, a="C3phi6_N2p", b="C3phi6_N2"):
    fz = _folds(ss, a, b)
    ok = fz["univ"][0] >= UCY_GAIN_MIN and fz["univ"][1] >= Z and fz["hotel"][0] >= HOTEL_KEEP
    return dict(verdict="ENCODER_COST_REMOVED" if ok else "NOT_SHOWN", folds=fz,
                univ_ci=boot_fold_gain(win, "univ", a, b))


def H_S3_feature_alone(ss):
    g5 = gain(macro(ss, "C3phi6"), macro(ss, "C3phi"))
    fz = _folds(ss, "C3phi6", "C3phi")
    eq = abs(g5) < EQ_MACRO and all(abs(g) < EQ_FOLD for g, _ in fz.values())
    return dict(verdict="EQUIVALENT" if eq else "DIFFERENT", macro5=g5, folds=fz)


def H_S4_dose(ss):
    return dict(N3_vs_N2=_folds(ss, "C3phi6_N3", "C3phi6_N2"))


def H_I1_increments(ss, a="C3phi_inc", b="C3phi"):
    g5 = gain(macro(ss, a), macro(ss, b))
    fz = _folds(ss, a, b)
    helps = g5 >= INC_MACRO or any(g >= INC_FOLD and z >= Z for g, z in fz.values())
    harms = any(g <= INC_HARM and z <= -Z for g, z in fz.values())
    v = "SUPPORTED" if helps and not harms else ("MIXED" if helps else ("HARMFUL" if harms else "NOT_SHOWN"))
    return dict(verdict=v, macro5=g5, folds=fz)


def H_D_init(ss):
    fz = {f: gain_z(ss, "C1_inc", "C1_init2", f) for f in ("univ", "eth")}
    if all(abs(g) < D_EQ for g, _ in fz.values()):
        v = "INIT_SCALE_SUFFICES"
    elif all(g >= D_MIN and z >= Z for g, z in fz.values()):
        v = "CONDITIONING_BEYOND_INIT"
    else:
        v = "MIXED"
    return dict(verdict=v, C1_inc_over_C1_init2=fz)


def H_A1_prior_on_art(ss):
    fz = _folds(ss, "A0_last", "A0")
    v = "PRIOR_TRANSFERS" if fz["zara02"][0] >= A_PRIOR_ZARA02 and fz["zara02"][1] >= Z else "NOT_SHOWN"
    return dict(verdict=v, folds=fz)


def H_A2_bezier_specific(ss, win, bz="C3phi6_N2", art="A0_phi6_N2"):
    g5 = gain(macro(ss, bz), macro(ss, art))
    fz = _folds(ss, bz, art)
    ci = boot_macro_gain(win, bz, art)
    if abs(g5) < A_EQ_MACRO and all(abs(g) < A_EQ_FOLD for g, _ in fz.values()):
        v = "DECODER_AGNOSTIC"
    elif g5 >= A_EQ_MACRO and ci[0] > 0:
        v = "BEZIER_ADDS_ACCURACY"
    elif g5 <= -A_EQ_MACRO and ci[1] < 0:
        v = "ART_BETTER"
    else:
        v = "UNCLEAR"
    return dict(verdict=v, macro5=g5, ci=ci, folds=fz)


def E_robustness(rob, arms, sigmas=(0.010, 0.020)):
    """Descriptive: % degradation of minFDE under test-time noise, per fold (positive = worse)."""
    return {a: {s: {f: 100.0 * (rob[(f, a, s)] / rob[(f, a, 0.0)] - 1.0) for f in FOLDS} for s in sigmas} for a in arms}


def final_selection(ss, candidates, ref="A0"):
    """Pre-registered: max macro5 among candidates with no fold worse than the in-batch ART by more than 3%
    at z <= -2; ties within 0.5% go to the earlier (simpler) candidate in the given order."""
    ok = []
    for a in candidates:
        fz = _folds(ss, a, ref)
        if not any(g <= FINAL_HARM and z <= -Z for g, z in fz.values()):
            ok.append((a, macro(ss, a)))
    if not ok:
        return dict(choice=None, eligible=[])
    best = min(m for _, m in ok)
    for a, m in ok:                       # first in order within the tie band
        if gain(m, best) > -FINAL_TIE:
            return dict(choice=a, macro5=m, eligible=ok)


def MC_repro(ss, rel_macro=2.0, rel_fold=5.0):
    out = {}
    for arm, ref in P54.items():
        dm = abs(gain(macro(ss, arm), np.mean(list(ref.values()))))
        df = {f: abs(gain(seeds(ss, f, arm).mean(), ref[f])) for f in FOLDS}
        fails = [f for f, d in df.items() if d > rel_fold]
        out[arm] = dict(pass_=dm <= rel_macro and not fails, pass_except_eth=dm <= rel_macro and fails in ([], ["eth"]),
                        macro_absdiff=dm, fold_absdiff=df)
    return out

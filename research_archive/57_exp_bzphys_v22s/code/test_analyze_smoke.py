"""Smoke test for analyze_bzphys.py on synthetic runs with planted effects (no data, no model).

    python test_analyze_smoke.py

Planted (multiplicative on per-window minFDE, by speed group static/slow/moving):
  C1inc_P2  0.70 / 0.90 / 1.01 vs C1_inc  -> H-P1 bezier SUPPORTED, H-P2 LOW_SPEED_LOCUS
  A0_P2     1.03 everywhere vs A0         -> H-P1 art HARMFUL
  C1inc_P3 = C1inc_P2, C1_inc_noIB = C1_inc -> H-P7 / H-IB no difference
  C1inc_P2_N2 = C1inc_P2 x 0.99 on eth/hotel -> H-P4 NOISE_COMPATIBLE; final choice C1inc_P2 (tie band)
  Phase 55 twins of the controls with the same effects -> H-CONF not REVERSED
Then one RESULT.json gets a wrong dec_params -> MC-P3 must fail.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bzphys as A  # noqa: E402

NW = {"eth": 300, "hotel": 600, "univ": 1500, "zara01": 500, "zara02": 800}
BASE = {0: 0.10, 1: 0.30, 2: 0.45}
EFF = {  # arm -> (static, slow, moving) multiplier relative to C1_inc (A0 family relative to A0)
    "C1_inc": (1, 1, 1), "C1_inc_noIB": (1, 1, 1), "C1inc_K18": (1.01, 1.01, 1.01),
    "C1inc_P2": (0.70, 0.90, 1.01), "C1inc_P3": (0.70, 0.90, 1.01), "C1inc_P2_N2": (0.70, 0.90, 1.01),
    "C3phi_inc_N2": (0.85, 0.95, 1.0), "C3phi6_N3": (0.85, 0.95, 1.0),
    "A0": (0.98, 0.98, 0.98), "A0_N2": (0.97, 0.97, 0.97), "A0_P2": (1.0094, 1.0094, 1.0094),
    "A0_P2_N2": (1.0094, 1.0094, 1.0094),
}


def fold_struct(fold, rng):
    n = NW[fold]
    ntr = max(n // 15, 12)
    track = np.sort(rng.integers(0, ntr, size=n))
    grp_of_track = rng.choice(3, size=ntr, p=[0.35, 0.2, 0.45])
    group = grp_of_track[track].astype(np.int8)
    rec = (track % 2).astype(np.int8) if fold == "univ" else np.zeros(n, np.int8)
    teff = np.exp(0.15 * rng.standard_normal(ntr))[track]
    base = np.array([BASE[g] for g in group]) * teff * np.exp(0.3 * rng.standard_normal(n))
    keys = np.arange(n, dtype=np.int64)
    return dict(track=track, group=group, rec=rec, base=base, keys=keys)


def write_run(d: Path, fold, arm, seed, st, rng, phase57=True):
    eff = np.array(EFF[arm])[st["group"]]
    if arm in ("C1inc_P2_N2", "A0_P2_N2", "A0_N2") and fold in ("eth", "hotel"):
        eff = eff * 0.99
    e = st["base"] * eff * (1 + 0.004 * rng.standard_normal()) * np.exp(0.02 * rng.standard_normal(len(eff)))
    d.mkdir(parents=True, exist_ok=True)
    npz = {"window_keys": st["keys"], "tracks": st["track"], "recordings": st["rec"], "speed_group": st["group"],
           "minFDE": e, "minADE": 0.55 * e}
    nl = A.EXPECTED_NL.get(arm, 20)
    k = A.EXPECTED_K.get(arm, 20)
    if phase57 and arm in A.PHYS_ARMS:
        p_win = np.where(st["group"] == 0, 0.6, np.where(st["group"] == 1, 0.2, 0.03))
        won = rng.random(len(e)) < p_win
        npz["winner_fde"] = np.where(won, nl, rng.integers(0, nl, len(e))).astype(np.int16)
        npz["minFDE_learned"] = np.where(won, e * 2.0, e)
        npz["minFDE_phys"] = np.where(won, e, e * 1.6)
        npz["top1_is_phys"] = rng.random(len(e)) < 0.8 * p_win
    np.savez_compressed(d / "METRICS.npz", **npz)
    m = float(e.mean())
    deg = 1.06 if arm in A.PHYS_ARMS else 1.05
    r = {"status": "PASS", "fold": fold, "arm": arm, "seed": seed, "sigma": A.SIGMA.get(arm, 0.0),
         "dec_params": A.EXPECTED_DEC_PARAMS.get(arm, 0),
         "test_summary": {"minFDE": m, "minADE": 0.55 * m, "Top1_FDE": 2.5 * m, "brier_minFDE": 2.9 * m},
         "robust_eval": {"0.010": {"minFDE": 1.02 * m}, "0.020": {"minFDE": deg * m}},
         "bz_checks": {"n_learned": nl, "k_total": k, "lat_v5_ms": 1.0 + 0.1 * (arm in A.PHYS_ARMS),
                       "phys_exact_maxabs_m": 0.0 if arm in A.PHYS_ARMS else None},
         "history": [{"epoch": 1, "ib_phys_masked_frac": 0.3 if (arm in A.PHYS_ARMS and arm.startswith("C1")) else 0.0}]}
    (d / "RESULT.json").write_text(json.dumps(r))


def main() -> None:
    rng = np.random.default_rng(5)
    tmp = Path(tempfile.mkdtemp(prefix="bzphys_smoke_"))
    runs, runs55 = tmp / "runs", tmp / "runs55"
    st = {f: fold_struct(f, rng) for f in A.FOLDS}
    for f in A.FOLDS:
        for a in A.ARMS:
            for s in A.SEEDS:
                write_run(runs / f"{f}_{a}_s{s}", f, a, s, st[f], rng)
        for a in A.P55_MEANS:
            for s in A.SEEDS55:
                write_run(runs55 / f"{f}_{a}_s{s}", f, a, s, st[f], rng, phase57=False)
        for a in ("C1_inc", "C1inc_P2"):
            for s in A.SEEDS_T2:
                write_run(runs / f"{f}_{a}_s{s}", f, a, s, st[f], rng)
    S = A.analyze(runs, tmp / "out", runs55, boot=400)
    iso = S["H_P1_iso"]
    conf = S["H_CONF"]
    checks = {
        "H_P1_bezier_SUPPORTED": S["flags"]["H_P1_bezier"] == "SUPPORTED",
        "H_P1_art_HARMFUL": S["flags"]["H_P1_art"] == "HARMFUL",
        "H_P2_bezier_LOW_SPEED_LOCUS": S["flags"]["H_P2_bezier"] == "LOW_SPEED_LOCUS",
        "H_P1_iso_additive": abs(iso["total_gain_pct"] - iso["physics_added_gain_pct"] - iso["learned_removed_gain_pct"]) < 1e-9,
        "H_P7_no_difference": S["flags"]["H_P7"] == "NO_DIFFERENCE_SHOWN",
        "H_IB_inconclusive": S["flags"]["H_IB"] == "INCONCLUSIVE",
        "H_P4_noise_compatible": S["flags"]["H_P4_bezier"] == "NOISE_COMPATIBLE",
        "final_choice_simplest_in_tie": S["flags"]["final_choice"] == "C1inc_P2",
        "MC_all_pass": S["flags"]["mc_all_pass"],
        "H_CONF_no_reversal": all(v["verdict"] != "REVERSED" for v in conf.values()),
        "M_DIV_static_negative": S["M_DIV"]["hotel|static"]["gain_learned_only"] < 0,
        "H_P1_T2_ran_and_SUPPORTED": S["flags"]["H_P1_T2"] == "SUPPORTED",
        "sup_verdict_DIRECTIONAL": A.sup_verdict({"macro4": 1.2, "macro4_ci": [0.2, 2.0], "macro4_z": 1.5,
                                                  "n_pos_primary": 4, "harm_folds": []}) == "DIRECTIONAL",
        "sup_verdict_blocked_by_harm_fold": A.sup_verdict({"macro4": 3.0, "macro4_ci": [1.0, 5.0], "macro4_z": 5.0,
                                                           "n_pos_primary": 4, "harm_folds": ["eth"]}) == "INCONCLUSIVE",
    }
    # subset stages chosen by Stage 0 (same run folder, fewer arms)
    SR = A.analyze(runs, tmp / "out_reduced", None, boot=200, stage="REDUCED")
    SS = A.analyze(runs, tmp / "out_stop", None, boot=200, stage="STOP")
    checks["stage_REDUCED_runs_H_P1_and_no_selection"] = (SR["flags"]["H_P1_bezier"] == "SUPPORTED"
                                                          and SR["flags"]["final_choice"] is None and SR["H_P3"] is None)
    checks["stage_STOP_selects_among_controls"] = (SS["flags"]["H_P1_bezier"] is None
                                                   and SS["flags"]["final_choice"] in ("C3phi_inc_N2", "C3phi6_N3")
                                                   and SS["flags"]["H_IB"] == "INCONCLUSIVE")
    # planted failure: wrong decoder size on one run must fail MC-P3
    p = runs / "univ_C1inc_P2_s47" / "RESULT.json"
    r = json.loads(p.read_text()); r["dec_params"] += 128; p.write_text(json.dumps(r))
    mc = A.manipulation_checks(A.load_runs(runs))
    checks["MC_P3_catches_wrong_params"] = (mc["pass"]["MC-P3"] is False) and ("univ_C1inc_P2_s47" in mc["MC-P3"])
    for k, v in checks.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    hp1 = S["H_P1"]["bezier_primary"]
    print(f"  H-P1 bezier macro4 {hp1['macro4']:.2f}% z {hp1['macro4_z']:.1f} CI {np.round(hp1['macro4_ci'], 2).tolist()}"
          f" | iso total {iso['total_gain_pct']:.2f} = physics {iso['physics_added_gain_pct']:.2f}"
          f" + removed {iso['learned_removed_gain_pct']:.2f}")
    print(f"  H-P1 art macro4 {S['H_P1']['art_secondary']['macro4']:.2f}% | final {S['final_selection']['choice']}"
          f" eligible {[(a, round(m, 4)) for a, m in S['final_selection']['eligible']]}")
    print("ALL_PASS" if all(checks.values()) else "SOME_FAIL", f"{sum(checks.values())}/{len(checks)}")


if __name__ == "__main__":
    main()

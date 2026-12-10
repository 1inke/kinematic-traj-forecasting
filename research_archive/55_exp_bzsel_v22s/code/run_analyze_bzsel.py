"""Full analysis runner for EXP-BZ-SEL (Phase 55).

Loads all 375 (5 folds x 15 arms x 5 seeds) RESULT.json + METRICS.npz files,
runs analyze_bzsel decision logic (MC_repro, H_S1..H_S4, H_I1, H_D_init, H_A1, H_A2,
E_robustness, final_selection), §8(3) 3 sensitivities, hotel group table,
manipulation checks (MC-N, MC-G, MC-I, MC-E, MC-H, MC-L), and writes BZSEL_SUMMARY.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import analyze_bzn as AB  # noqa: E402
import analyze_bzsel as AS  # noqa: E402
import bzsel_train_utils as S  # noqa: E402

ALL_ARMS = tuple(S.ARMS.keys())
FINAL_CANDIDATES = [
    "C1_inc", "C3phi", "C3phi_inc", "C3phi6_N2p", "C3phi6_N2",
    "C3phi6_inc_N2p", "C3phi6_inc_N2", "C3phi6_N3",
]


def _to_py(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_py(v) for v in obj]
    return obj


def load_runs(runs_dir: Path):
    ss: dict[tuple[str, str, int], float] = {}
    results: dict[tuple[str, str, int], dict] = {}
    win: dict[tuple[str, str], dict] = {}
    gw: dict[tuple[str, str], dict] = {}
    rob: dict[tuple[str, str, float], float] = {}
    missing: list[str] = []

    for fold in AS.FOLDS:
        for arm in ALL_ARMS:
            errs = []
            track_ref = group_ref = rec_ref = wkey_ref = None
            gw_by_g: dict[str, list] = {"static": [], "slow": [], "moving": []}
            rob_vals: dict[float, list] = {0.0: [], 0.010: [], 0.020: []}
            for seed in S.SEEDS:
                tag = f"{fold}_{arm}_s{seed}"
                rpath = runs_dir / tag / "RESULT.json"
                mpath = runs_dir / tag / "METRICS.npz"
                if not (rpath.is_file() and mpath.is_file()):
                    missing.append(tag)
                    continue
                res = json.loads(rpath.read_bytes())
                if res.get("status") != "PASS":
                    missing.append(f"{tag}(status={res.get('status')})")
                    continue
                results[(fold, arm, seed)] = res
                mfde = float(res["test_summary"]["minFDE"])
                ss[(fold, arm, seed)] = mfde
                rob_vals[0.0].append(mfde)
                for sk, sv in ((0.010, "0.010"), (0.020, "0.020")):
                    rob_vals[sk].append(float(res["robust_eval"][sv]["minFDE"]))
                gdict = res["bz_checks"].get("gate_w_mean_by_group")
                if gdict:
                    for g in ("static", "slow", "moving"):
                        if g in gdict:
                            gw_by_g[g].append(gdict[g])
                with np.load(mpath, allow_pickle=False) as d:
                    errs.append(d["minFDE"].astype(np.float64))
                    trk, grp, rec, wky = d["tracks"], d["speed_group"], d["recordings"], d["window_keys"]
                    if track_ref is None:
                        track_ref, group_ref, rec_ref, wkey_ref = trk, grp, rec, wky
                    else:
                        assert np.array_equal(wky, wkey_ref), f"wkey mismatch {tag}"
            if len(errs) == len(S.SEEDS):
                win[(fold, arm)] = {
                    "err": np.mean(errs, axis=0),
                    "track": track_ref,
                    "group": group_ref,
                    "recording": rec_ref,
                    "window_key": wkey_ref,
                }
                for sk, lst in rob_vals.items():
                    rob[(fold, arm, sk)] = float(np.mean(lst))
                if gw_by_g["moving"]:
                    gw[(fold, arm)] = {g: np.mean(v, axis=0).tolist() for g, v in gw_by_g.items() if v}
    if missing:
        raise RuntimeError(f"Missing or failed runs ({len(missing)}): {missing[:10]}")
    return ss, results, win, gw, rob


def compute_secondary_tables(results: dict) -> dict:
    keys = ("minADE", "minFDE", "J_cov", "J_cont", "eff_good_clusters", "acc_p95", "jerk_p95")
    out = {}
    for arm in ALL_ARMS:
        per_fold = {}
        for f in AS.FOLDS:
            per_fold[f] = {
                k: {
                    "mean": float(np.mean([results[(f, arm, s)]["test_summary"][k] for s in S.SEEDS])),
                    "std": float(np.std([results[(f, arm, s)]["test_summary"][k] for s in S.SEEDS], ddof=1)),
                }
                for k in keys
            }
        macro5 = {k: float(np.mean([per_fold[f][k]["mean"] for f in AS.FOLDS])) for k in keys}
        macro4 = {k: float(np.mean([per_fold[f][k]["mean"] for f in AS.FOLDS if f != "eth"])) for k in keys}
        out[arm] = {"macro5": macro5, "macro4_no_eth": macro4, "folds": per_fold}
    return out


def compute_sensitivities(ss: dict, win: dict) -> dict:
    ref = win[("hotel", "C3phi")]
    ss_mask = (ref["group"] == 0) | (ref["group"] == 1)
    trks, counts = np.unique(ref["track"][ss_mask], return_counts=True)
    order = np.argsort(-counts)
    top3_tracks = trks[order[:3]].tolist()
    top3_counts = counts[order[:3]].tolist()
    keep = ~np.isin(ref["track"], top3_tracks)
    hotel_drop3 = {
        "dropped_tracks": [{"track": t, "static_slow_windows": int(c)} for t, c in zip(top3_tracks, top3_counts)],
        "kept_windows": int(keep.sum()),
        "total_windows": int(len(keep)),
        "arm_minFDE": {a: float(win[("hotel", a)]["err"][keep].mean()) for a in ALL_ARMS},
        "gains_vs_C3phi_pct": {
            a: float(AS.gain(win[("hotel", a)]["err"][keep].mean(), win[("hotel", "C3phi")]["err"][keep].mean()))
            for a in ALL_ARMS if a != "C3phi"
        },
    }

    uref = win[("univ", "C3phi")]
    recs = sorted(set(uref["recording"].tolist()))
    univ_by_rec = {}
    for rec in recs:
        m = uref["recording"] == rec
        univ_by_rec[rec] = {
            "n_windows": int(m.sum()),
            "n_tracks": int(len(np.unique(uref["track"][m]))),
            "arm_minFDE": {a: float(win[("univ", a)]["err"][m].mean()) for a in ALL_ARMS},
            "gains_vs_C3phi_pct": {
                a: float(AS.gain(win[("univ", a)]["err"][m].mean(), win[("univ", "C3phi")]["err"][m].mean()))
                for a in ALL_ARMS if a != "C3phi"
            },
        }

    folds4 = ("hotel", "univ", "zara01", "zara02")
    macro4 = {
        "arm_macro4": {a: float(AS.macro(ss, a, folds=folds4)) for a in ALL_ARMS},
        "gains_vs_A0_pct": {
            a: float(AS.gain(AS.macro(ss, a, folds=folds4), AS.macro(ss, "A0", folds=folds4)))
            for a in ALL_ARMS if a != "A0"
        },
    }
    return {"hotel_drop_top3_static_slow": hotel_drop3, "univ_per_recording": univ_by_rec, "macro4_no_eth": macro4}


def compute_mc_audit(results: dict, gw: dict) -> dict:
    # MC-E: clean & noisy 1cm/2cm SHA-256 unique per fold
    mc_e = {}
    for f in AS.FOLDS:
        c_shas = sorted({results[(f, a, s)]["bz_checks"]["eval_first10_sha256"] for a in ALL_ARMS for s in S.SEEDS})
        r1_shas = sorted({results[(f, a, s)]["robust_eval"]["0.010"]["first10_sha256"] for a in ALL_ARMS for s in S.SEEDS})
        r2_shas = sorted({results[(f, a, s)]["robust_eval"]["0.020"]["first10_sha256"] for a in ALL_ARMS for s in S.SEEDS})
        mc_e[f] = {
            "clean_unique": len(c_shas), "rob_1cm_unique": len(r1_shas), "rob_2cm_unique": len(r2_shas),
            "clean_sha": c_shas[0] if len(c_shas) == 1 else c_shas,
        }

    # MC-N
    mc_n = {}
    for arm, sp in S.ARMS.items():
        if sp.get("sigma", 0.0) <= 0.0:
            continue
        recs = [results[(f, arm, s)]["bz_checks"]["mc_n"] for f in AS.FOLDS for s in S.SEEDS]
        fracs = [r["frac_mean"] for r in recs]
        rp = [r["rms_prior_mean"] for r in recs if r["rms_prior_mean"] is not None]
        re_ = [r["rms_expected_mean"] for r in recs if r["rms_expected_mean"] is not None]
        ec = [r["enc_is_clean_all"] for r in recs if r["enc_is_clean_all"] is not None]
        mc_n[arm] = {
            "path": sp.get("path", "full"),
            "frac_mean": float(np.mean(fracs)),
            "rms_prior_mean": float(np.mean(rp)) if rp else None,
            "rms_expected_mean": float(np.mean(re_)) if re_ else None,
            "rel_err": float(abs(np.mean(rp) - np.mean(re_)) / np.mean(re_)) if (rp and re_) else None,
            "enc_is_clean_all": bool(all(ec)) if ec else None,
        }

    # MC-G: gate w_last summary
    mc_g = {
        "ucy_moving_w_last": {
            a: float(np.mean([gw[(f, a)]["moving"][1] for f in AS.UCY]))
            for a in ("C3phi", "C3phi_N2", "C3phi6", "C3phi6_N2", "C3phi6_N2p", "C3phi6_N3", "C3phi_inc", "C3phi6_inc_N2", "C3phi6_inc_N2p", "A0_phi6_N2")
            if ("univ", a) in gw
        },
        "hotel_slow_w_last": {
            a: float(gw[("hotel", a)]["slow"][1])
            for a in ("C3phi", "C3phi_N2", "C3phi6", "C3phi6_N2", "C3phi6_N2p", "C3phi6_N3", "C3phi_inc", "C3phi6_inc_N2", "C3phi6_inc_N2p", "A0_phi6_N2")
            if ("hotel", a) in gw
        },
        "hotel_static_w_last": {
            a: float(gw[("hotel", a)]["static"][1])
            for a in ("C3phi", "C3phi_N2", "C3phi6", "C3phi6_N2", "C3phi6_N2p", "C3phi6_N3", "C3phi_inc", "C3phi6_inc_N2", "C3phi6_inc_N2p", "A0_phi6_N2")
            if ("hotel", a) in gw
        },
    }

    # MC-I: C1_init2 vs C1_inc init_out_rms median across all 25 runs
    rms_inc = [results[(f, "C1_inc", s)]["bz_checks"]["init_out_rms"] for f in AS.FOLDS for s in S.SEEDS]
    rms_i2 = [results[(f, "C1_init2", s)]["bz_checks"]["init_out_rms"] for f in AS.FOLDS for s in S.SEEDS]
    mc_i = {
        "C1_inc_median": float(np.median(rms_inc)),
        "C1_init2_median": float(np.median(rms_i2)),
        "ratio_init2_over_inc": float(np.median(rms_i2) / np.median(rms_inc)),
        "pass": abs(float(np.median(rms_i2) / np.median(rms_inc)) - 1.0) <= 0.20,
    }

    # MC-H / MC-L
    mc_hl = {}
    for arm in ALL_ARMS:
        chks = [results[(f, arm, s)]["bz_checks"] for f in AS.FOLDS for s in S.SEEDS]
        row = {
            "dec_params": int(results[("eth", arm, 42)]["dec_params"]),
            "n_params": int(results[("eth", arm, 42)]["n_params"]),
            "modes_ever_winner_min": int(min(c["modes_ever_winner"] for c in chks)),
            "winner_entropy_min": float(min(c["winner_entropy_bits"] for c in chks)),
            "lat_unfolded_ms_mean": float(np.mean([c["lat_unfolded_ms"] for c in chks])),
        }
        if "lat_folded_ms" in chks[0]:
            row["lat_folded_ms_mean"] = float(np.mean([c["lat_folded_ms"] for c in chks]))
            row["lat_folded_fastvb_ms_mean"] = float(np.mean([c["lat_folded_fastvb_ms"] for c in chks]))
            row["fold_equiv_maxabs_max"] = float(np.max([c["fold_equiv_maxabs"] for c in chks]))
        if "init_out_rms" in chks[0]:
            row["init_out_rms_median"] = float(np.median([c["init_out_rms"] for c in chks]))
        mc_hl[arm] = row

    return {"mc_e": mc_e, "mc_n": mc_n, "mc_g": mc_g, "mc_i": mc_i, "mc_hl": mc_hl}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ss, results, win, gw, rob = load_runs(Path(args.runs))
    mc_r = AS.MC_repro(ss)
    h_s1 = AS.H_S1_selective(ss, win, gw)
    h_s2 = AS.H_S2_prior_path(ss, win, "C3phi6_N2p", "C3phi6_N2")
    h_s2_inc = AS.H_S2_prior_path(ss, win, "C3phi6_inc_N2p", "C3phi6_inc_N2")
    h_s3 = AS.H_S3_feature_alone(ss)
    h_s4 = AS.H_S4_dose(ss)
    h_i1 = AS.H_I1_increments(ss, "C3phi_inc", "C3phi")
    h_i1_n2 = AS.H_I1_increments(ss, "C3phi6_inc_N2", "C3phi6_N2")
    h_i1_n2p = AS.H_I1_increments(ss, "C3phi6_inc_N2p", "C3phi6_N2p")
    h_d = AS.H_D_init(ss)
    h_a1 = AS.H_A1_prior_on_art(ss)
    h_a2 = AS.H_A2_bezier_specific(ss, win, "C3phi6_N2", "A0_phi6_N2")
    e_rob = AS.E_robustness(rob, ALL_ARMS)
    final_sel = AS.final_selection(ss, FINAL_CANDIDATES, ref="A0")

    summary = _to_py({
        "study": "EXP-BZ-SEL-V22S",
        "total_runs": len(results),
        "mc_repro": mc_r,
        "hypotheses": {
            "H_S1_selective": h_s1,
            "H_S2_prior_path": h_s2,
            "H_S2_prior_path_inc": h_s2_inc,
            "H_S3_feature_alone": h_s3,
            "H_S4_dose": h_s4,
            "H_I1_increments": h_i1,
            "H_I1_inc_N2": h_i1_n2,
            "H_I1_inc_N2p": h_i1_n2p,
            "H_D_init": h_d,
            "H_A1_prior_on_art": h_a1,
            "H_A2_bezier_specific": h_a2,
        },
        "final_selection": final_sel,
        "E_robustness_pct_degrad": e_rob,
        "hotel_group_table": AB.group_table(win, "hotel", ALL_ARMS),
        "sensitivities": compute_sensitivities(ss, win),
        "secondary_metrics": compute_secondary_tables(results),
        "mc_audit": compute_mc_audit(results, gw),
    })

    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"BZSEL_SUMMARY_WRITTEN={out_file} runs={len(results)}")
    print("  MC-R: " + ", ".join(f"{k}={v['pass_']}(no_eth={v['pass_except_eth']})" for k, v in mc_r.items()))
    print(f"  H-S1={h_s1['verdict']} (mech={h_s1['mech_pass']}, overall={h_s1['overall_pass']}) | H-S2={h_s2['verdict']} | H-S3={h_s3['verdict']}")
    print(f"  H-I1={h_i1['verdict']} | H-D={h_d['verdict']} | H-A1={h_a1['verdict']} | H-A2={h_a2['verdict']}")
    print(f"  FINAL_SELECTION={final_sel['choice']} (macro5={final_sel.get('macro5')})")


if __name__ == "__main__":
    main()

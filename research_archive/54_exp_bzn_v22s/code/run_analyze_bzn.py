"""Full analysis runner for EXP-BZ-NOISE (Phase 54).

Loads all 375 (5 folds x 15 arms x 5 seeds) RESULT.json + METRICS.npz files,
runs analyze_bzn decision logic, §8(3) 3 sensitivities, manipulation checks
(MC-N1, MC-N2, MC-W, MC-H, MC-L, MC-R), secondary metrics, and writes BZN_SUMMARY.json.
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

ALL_ARMS = (
    "A0", "A0_N1", "A0_N2", "C0", "C0_N1", "C3", "C3_N1", "C3_N2",
    "A0_W15", "C3_W15", "C3phi", "C3phi_N1",
    "C1", "C1_inc", "C1_noIB",
)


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
    seedsumm: dict[tuple[str, str, int], float] = {}
    results: dict[tuple[str, str, int], dict] = {}
    win: dict[tuple[str, str], dict] = {}
    missing: list[str] = []

    for fold in AB.FOLDS:
        for arm in ALL_ARMS:
            errs = []
            track_ref = None
            group_ref = None
            rec_ref = None
            wkey_ref = None
            for seed in AB.SEEDS:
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
                seedsumm[(fold, arm, seed)] = float(res["test_summary"]["minFDE"])
                with np.load(mpath, allow_pickle=False) as d:
                    errs.append(d["minFDE"].astype(np.float64))
                    trk = d["tracks"]
                    grp = d["speed_group"]
                    rec = d["recordings"]
                    wky = d["window_keys"]
                    if track_ref is None:
                        track_ref, group_ref, rec_ref, wkey_ref = trk, grp, rec, wky
                    else:
                        assert np.array_equal(wky, wkey_ref), f"wkey mismatch {tag}"
            if len(errs) == len(AB.SEEDS):
                win[(fold, arm)] = {
                    "err": np.mean(errs, axis=0),
                    "track": track_ref,
                    "group": group_ref,
                    "recording": rec_ref,
                    "window_key": wkey_ref,
                }
    if missing:
        raise RuntimeError(f"Missing or failed runs ({len(missing)}): {missing[:10]}")
    return seedsumm, results, win


def compute_secondary_tables(results: dict) -> dict:
    keys = ("minADE", "minFDE", "J_cov", "J_cont", "eff_good_clusters", "acc_p95", "jerk_p95")
    out = {}
    for arm in ALL_ARMS:
        per_fold = {}
        for f in AB.FOLDS:
            per_fold[f] = {
                k: {
                    "mean": float(np.mean([results[(f, arm, s)]["test_summary"][k] for s in AB.SEEDS])),
                    "std": float(np.std([results[(f, arm, s)]["test_summary"][k] for s in AB.SEEDS], ddof=1)),
                }
                for k in keys
            }
        macro5 = {k: float(np.mean([per_fold[f][k]["mean"] for f in AB.FOLDS])) for k in keys}
        macro4 = {k: float(np.mean([per_fold[f][k]["mean"] for f in AB.FOLDS if f != "eth"])) for k in keys}
        out[arm] = {"macro5": macro5, "macro4_no_eth": macro4, "folds": per_fold}
    return out


def compute_sensitivities(seedsumm: dict, win: dict) -> dict:
    # 1) hotel dropping top-3 static+slow tracks
    ref = win[("hotel", "C3")]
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
        "gains_vs_C3_pct": {
            a: float(AB.gain(win[("hotel", a)]["err"][keep].mean(), win[("hotel", "C3")]["err"][keep].mean()))
            for a in ("C3_N1", "C3_N2", "C3_W15", "C3phi", "C3phi_N1", "A0", "A0_N1", "A0_N2", "A0_W15")
        },
    }

    # 2) univ per-recording (students001 vs students003)
    uref = win[("univ", "C3")]
    recs = sorted(set(uref["recording"].tolist()))
    univ_by_rec = {}
    for rec in recs:
        m = uref["recording"] == rec
        univ_by_rec[rec] = {
            "n_windows": int(m.sum()),
            "n_tracks": int(len(np.unique(uref["track"][m]))),
            "arm_minFDE": {a: float(win[("univ", a)]["err"][m].mean()) for a in ALL_ARMS},
            "gains_vs_C3_pct": {
                a: float(AB.gain(win[("univ", a)]["err"][m].mean(), win[("univ", "C3")]["err"][m].mean()))
                for a in ("C3_N1", "C3_N2", "C3_W15", "C3phi", "C3phi_N1", "A0", "A0_N1", "C1", "C1_inc", "C1_noIB")
            },
        }

    # 3) macro4 (excluding eth)
    folds4 = ("hotel", "univ", "zara01", "zara02")
    macro4 = {
        "arm_macro4": {a: float(AB.macro(seedsumm, a, folds=folds4)) for a in ALL_ARMS},
        "gains_vs_A0_pct": {
            a: float(AB.gain(AB.macro(seedsumm, a, folds=folds4), AB.macro(seedsumm, "A0", folds=folds4)))
            for a in ALL_ARMS if a != "A0"
        },
        "gains_vs_C3_pct": {
            a: float(AB.gain(AB.macro(seedsumm, a, folds=folds4), AB.macro(seedsumm, "C3", folds=folds4)))
            for a in ALL_ARMS if a != "C3"
        },
    }
    return {"hotel_drop_top3_static_slow": hotel_drop3, "univ_per_recording": univ_by_rec, "macro4_no_eth": macro4}


def compute_mc_audit(results: dict) -> dict:
    # Eval SHA-256 consistency per fold across ALL arms and seeds
    eval_sha_by_fold = {}
    for f in AB.FOLDS:
        shas = sorted({results[(f, a, s)]["bz_checks"]["eval_first10_sha256"] for a in ALL_ARMS for s in AB.SEEDS})
        eval_sha_by_fold[f] = {"unique_count": len(shas), "sha256": shas[0] if len(shas) == 1 else shas}

    # MC-N1
    mc_n1 = {}
    for arm in ("A0_N1", "A0_N2", "C0_N1", "C3_N1", "C3_N2", "C3phi_N1"):
        recs = [results[(f, arm, s)]["bz_checks"]["mc_n1"] for f in AB.FOLDS for s in AB.SEEDS]
        fracs = [r["frac_mean"] for r in recs]
        rs = [r["rms_sel_mean"] for r in recs if r["rms_sel_mean"] is not None]
        re_ = [r["rms_expected_mean"] for r in recs if r["rms_expected_mean"] is not None]
        ru = [r["rms_unsel_mean"] for r in recs if r["rms_unsel_mean"] is not None]
        rb = [r["rms_base_mean"] for r in recs if r["rms_base_mean"] is not None]
        mc_n1[arm] = {
            "frac_mean": float(np.mean(fracs)),
            "rms_sel_mean": float(np.mean(rs)) if rs else None,
            "rms_expected_mean": float(np.mean(re_)) if re_ else None,
            "rms_unsel_mean": float(np.mean(ru)) if ru else None,
            "rms_base_mean": float(np.mean(rb)) if rb else None,
            "rel_err_sel_vs_exp": float(abs(np.mean(rs) - np.mean(re_)) / np.mean(re_)) if (rs and re_) else None,
        }

    # MC-N2: gate_w_mean_by_group on hotel (and macro across folds)
    mc_n2 = {}
    for arm in ("C3", "C3_N1", "C3_N2", "C3_W15", "C3phi", "C3phi_N1"):
        hotel_grps = {}
        for g in ("static", "slow", "moving", "static_plus_slow"):
            vals = [results[("hotel", arm, s)]["bz_checks"]["gate_w_mean_by_group"][g] for s in AB.SEEDS]
            hotel_grps[g] = np.mean(vals, axis=0).tolist()
        mc_n2[arm] = {
            "hotel_by_group": hotel_grps,
            "hotel_w_mean": np.mean([results[("hotel", arm, s)]["bz_checks"]["gate_w_mean"] for s in AB.SEEDS], axis=0).tolist(),
            "hotel_gate_entropy": float(np.mean([results[("hotel", arm, s)]["bz_checks"]["gate_entropy_mean"] for s in AB.SEEDS])),
        }

    # MC-W
    mc_w = {}
    for arm in ("A0_W15", "C3_W15"):
        mc_w[arm] = {
            f: {
                "share_mean": float(np.mean([results[(f, arm, s)]["bz_checks"]["mc_w_share"]["mean"] for s in AB.SEEDS])),
                "share_min": float(np.min([results[(f, arm, s)]["bz_checks"]["mc_w_share"]["min"] for s in AB.SEEDS])),
                "share_max": float(np.max([results[(f, arm, s)]["bz_checks"]["mc_w_share"]["max"] for s in AB.SEEDS])),
                "steps_per_epoch": int(results[(f, arm, 42)]["bz_checks"]["mc_w_share"]["steps_per_epoch"]),
            }
            for f in AB.FOLDS
        }

    # MC-H / MC-L / init_out_rms
    mc_hl = {}
    for arm in ALL_ARMS:
        chks = [results[(f, arm, s)]["bz_checks"] for f in AB.FOLDS for s in AB.SEEDS]
        row = {
            "enc_params": int(results[("eth", arm, 42)]["enc_params"]),
            "dec_params": int(results[("eth", arm, 42)]["dec_params"]),
            "n_params": int(results[("eth", arm, 42)]["n_params"]),
            "lat_unfolded_ms_mean": float(np.mean([c["lat_unfolded_ms"] for c in chks])),
        }
        if "lat_folded_ms" in chks[0]:
            row["lat_folded_ms_mean"] = float(np.mean([c["lat_folded_ms"] for c in chks]))
            row["fold_equiv_maxabs_max"] = float(np.max([c["fold_equiv_maxabs"] for c in chks]))
            row["fold_equiv_logits_maxabs_max"] = float(np.max([c["fold_equiv_logits_maxabs"] for c in chks]))
        if "init_out_rms" in chks[0]:
            row["init_out_rms_mean"] = float(np.mean([c["init_out_rms"] for c in chks]))
        mc_hl[arm] = row

    return {
        "eval_first10_sha256_by_fold": eval_sha_by_fold,
        "mc_n1": mc_n1,
        "mc_n2": mc_n2,
        "mc_w": mc_w,
        "mc_hl": mc_hl,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    runs_dir = Path(args.runs)
    out_file = Path(args.out)
    ss, results, win = load_runs(runs_dir)

    mc_r = AB.MC_repro(ss)
    h_n1 = AB.H_N1(ss, win)
    h_n3 = AB.H_N3_specificity(ss, win)
    h_n4 = AB.H_N4_gate_needed(ss, win)
    h_n5 = AB.H_N5_final(ss, win, h_n1)
    h_r1 = AB.H_R1_real_noise(ss, win)
    h_r2 = AB.H_R2_phi_gate(ss, win)
    h_d_inc = AB.H_D(ss, "C1_inc")
    h_d_noib = AB.H_D(ss, "C1_noIB")

    hotel_groups = AB.group_table(win, "hotel", ALL_ARMS)
    all_groups = {f: AB.group_table(win, f, ALL_ARMS) for f in AB.FOLDS}

    summary = _to_py({
        "study": "EXP-BZ-NOISE-V22S",
        "total_runs": len(results),
        "mc_repro": mc_r,
        "hypotheses": {
            "H_N1": h_n1,
            "H_N3_specificity": h_n3,
            "H_N4_gate_needed": h_n4,
            "H_N5_final": h_n5,
            "H_R1_real_noise": h_r1,
            "H_R2_phi_gate": h_r2,
            "H_D_C1_inc": h_d_inc,
            "H_D_C1_noIB": h_d_noib,
        },
        "hotel_group_table": hotel_groups,
        "all_folds_group_table": all_groups,
        "sensitivities": compute_sensitivities(ss, win),
        "secondary_metrics": compute_secondary_tables(results),
        "mc_audit": compute_mc_audit(results),
    })

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"BZN_SUMMARY_WRITTEN={out_file} runs={len(results)}")
    print(f"  MC-R: " + ", ".join(f"{k}={v['pass_']}" for k, v in mc_r.items()))
    print(f"  H-N1={h_n1['verdict']} (passing={h_n1['passing_doses']})")
    print(f"  H-N3: N1={h_n3['N1']['verdict']} (did={h_n3['N1']['did']:+.2f}%), N2={h_n3['N2']['verdict']} (did={h_n3['N2']['did']:+.2f}%)")
    print(f"  H-N4={h_n4['verdict']} (did={h_n4['did']:+.2f}%)")
    print(f"  H-N5: bz={h_n5['bezier_arm']} vs {h_n5['same_recipe_ref']}={h_n5[h_n5['same_recipe_ref']]['verdict']} ({h_n5[h_n5['same_recipe_ref']]['macro5']:+.2f}%) | vs A0={h_n5['A0']['verdict']} ({h_n5['A0']['macro5']:+.2f}%)")
    print(f"  H-R1={h_r1['verdict']} | H-R2={h_r2['verdict']} | H-D(inc)={h_d_inc['verdict']} | H-D(noIB)={h_d_noib['verdict']}")


if __name__ == "__main__":
    main()

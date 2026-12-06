"""Run A4 same-place different-time (I3) GPU inference (48 tasks + 5 MC-I3-9 checks) and produce A4_SAME_PLACE.json."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from typing import Any

from common_audit2 import (  # noqa: E402  (ensures Windows torch DLL path & load order)
    A4_P42_ARMS,
    BOOT_SEED,
    DATA_ROOT,
    FOLDS,
    OUT_ROOT,
    P43_A0_ARM,
    P44_OUT,
    ROOT,
    boot_macro_rf,
    boot_pair_delta,
    boot_rf,
    build_i3_dataset_and_mc,
    canonical_split_meta,
    compute_obs_features_and_masks,
    disable_win_throttling,
    load_arm_fold_cache,
    reconstruct_i2_with_futures,
    threat_bin_masks,
    verdict_a4,
)
import numpy as np
import torch
from eth_ucy_untruncated import UntruncatedETHUCYDataset

SA_DIR = ROOT / "EXP_SELF_AUDIT_20261206"
if str(SA_DIR) not in sys.path:
    sys.path.insert(0, str(SA_DIR))

from run_self_audit import build_task_list, infer_dataset_metrics, load_p42_model, load_p43_model  # noqa: E402


def select_a4_tasks() -> list[dict[str, Any]]:
    all_tasks = build_task_list()
    wanted = []
    for t in all_tasks:
        if t["suite"] == "p42" and t["arm"] in A4_P42_ARMS:
            wanted.append(t)
        elif t["suite"] == "p43_S_U" and t["arm"] == P43_A0_ARM:
            wanted.append(t)
    assert len(wanted) == 48, f"Expected 48 A4 tasks, got {len(wanted)}"
    return wanted


def main() -> None:
    disable_win_throttling()
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    args = p.parse_args()

    t_start = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    i3_cache_dir = OUT_ROOT / "i3_cache"
    i3_cache_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tasks = select_a4_tasks()

    # Load test splits, reconstruct I2a heading hist + I3 datasets + obs masks
    fold_bundles: dict[str, dict[str, Any]] = {}
    mc_i3_all: dict[str, Any] = {}
    for f in FOLDS:
        t_ds = UntruncatedETHUCYDataset(DATA_ROOT, f, "test")
        canon = canonical_split_meta(t_ds.scenes)
        obs = compute_obs_features_and_masks(t_ds.scenes, canon)
        _, _, _, h_i2a = reconstruct_i2_with_futures(t_ds.scenes, t_ds.scenes, canon, mode="I2a", seed=2026)
        i3_ds, i3_feat, mc_i3 = build_i3_dataset_and_mc(t_ds.scenes, canon, i2a_heading_hist=h_i2a, seed=2027)

        assert mc_i3["mc_i3_1_pass"], f"MC-I3-1 failed on {f}"
        assert mc_i3["mc_i3_5_pass"], f"MC-I3-5 failed on {f}"
        assert mc_i3["mc_i3_6_pass"], f"MC-I3-6 failed on {f}"
        if not mc_i3["mc_i3_7_pass"]:
            print(
                f"WARN MC-I3-7 failed on {f}: js_i3={mc_i3['mc_i3_7_js_i3']:.5f} >= js_i2a={mc_i3['mc_i3_7_js_i2a']:.5f} -> fold verdict will be marked INVALID_MC_I3_7",
                flush=True,
            )

        fold_bundles[f] = {
            "i0_ds": t_ds,
            "i3_ds": i3_ds,
            "canon": canon,
            "obs": obs,
            "i3_feat": i3_feat,
            "mc_i3": mc_i3,
        }
        mc_i3_all[f] = mc_i3
        print(
            f"Prepared I3 {f}: exact={mc_i3['mc_i3_2_exact_pct']:.1f}% ({mc_i3['mc_i3_2_flag']}) "
            f"ks={mc_i3['mc_i3_4_ks_stat']:.4f} js_i3={mc_i3['mc_i3_7_js_i3']:.5f} < js_i2a={mc_i3['mc_i3_7_js_i2a']:.5f} "
            f"conf={mc_i3['mc_i3_8_conflict_lt03m_pct']:.2f}%",
            flush=True,
        )

    if not args.aggregate_only:
        mc9_path = OUT_ROOT / "MC_I3_9_SPOTCHECK.json"
        if args.resume and mc9_path.is_file():
            mc9_res = json.loads(mc9_path.read_text(encoding="utf-8"))
        else:
            mc9_res = {}
            for f in FOLDS:
                spot_tid = f"p42_{f}_full_tsa_L1_s42"
                spot_task = [t for t in tasks if t["task_id"] == spot_tid][0]
                model = load_p42_model(spot_task["arm"], spot_task["ckpt_path"], device)
                i0_chk = infer_dataset_metrics(model, fold_bundles[f]["i0_ds"], fold_bundles[f]["canon"], device, batch_size=32)
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                with np.load(P44_OUT / "per_run_cache" / f"{spot_tid}.npz") as ref_z:
                    ref_ade = float(ref_z["I0_minADE"].mean())
                    ref_fde = float(ref_z["I0_minFDE"].mean())
                    max_win_fde_diff = float(np.max(np.abs(i0_chk["minFDE"].astype(np.float64) - ref_z["I0_minFDE"].astype(np.float64))))
                obs_ade = float(i0_chk["minADE"].mean())
                obs_fde = float(i0_chk["minFDE"].mean())
                rel_ade = abs(obs_ade - ref_ade) / max(abs(ref_ade), 1e-8)
                rel_fde = abs(obs_fde - ref_fde) / max(abs(ref_fde), 1e-8)
                passed = (rel_ade < 1e-5) and (rel_fde < 1e-5)
                assert passed, f"MC-I3-9 failed on {spot_tid}: rel_ade={rel_ade}, rel_fde={rel_fde}"
                mc9_res[f] = {
                    "task_id": spot_tid,
                    "rel_err_minADE": rel_ade,
                    "rel_err_minFDE": rel_fde,
                    "max_window_abs_diff_minFDE": max_win_fde_diff,
                    "pass": passed,
                }
                print(f"MC-I3-9 {spot_tid}: relADE={rel_ade:.2e} relFDE={rel_fde:.2e} PASS", flush=True)
            mc9_path.write_text(json.dumps(mc9_res, indent=2) + "\n", encoding="utf-8")

        # Run I3 inference for all 48 tasks
        for idx, t in enumerate(tasks, 1):
            tid = t["task_id"]
            c_npz = i3_cache_dir / f"{tid}.npz"
            c_json = i3_cache_dir / f"{tid}.json"
            if args.resume and c_npz.is_file() and c_json.is_file():
                meta = json.loads(c_json.read_text(encoding="utf-8"))
                print(f"[{idx:02d}/{len(tasks)}] CACHED {tid} I3_minFDE={meta['i3_ns_minFDE']:.4f}", flush=True)
            else:
                t_one = time.perf_counter()
                f = t["fold"]
                fb = fold_bundles[f]
                if t["suite"] == "p42":
                    model = load_p42_model(t["arm"], t["ckpt_path"], device)
                else:
                    model = load_p43_model(t["arm"], t["ckpt_path"], device)

                max_n = int(fb["canon"]["n_other"].max())
                bs = 16 if (max_n > 32 and t["arm"] == "full_tsa_L1") else 32
                i3_res = infer_dataset_metrics(model, fb["i3_ds"], fb["canon"], device, batch_size=bs, decoder_target_only=True)
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Verify solo targets have zero diff vs cached I0 (extra safety check)
                solo = fb["canon"]["n_other"] == 0
                solo_diff = 0.0
                if np.any(solo):
                    with np.load(P44_OUT / "per_run_cache" / f"{tid}.npz") as ref_z:
                        solo_diff = float(np.max(np.abs(i3_res["minFDE"][solo] - ref_z["I0_minFDE"][solo])))
                    assert solo_diff < 1e-5, f"I3 solo target mismatch on {tid}: {solo_diff}"

                np.savez_compressed(
                    c_npz,
                    I3_minADE=i3_res["minADE"].astype(np.float32),
                    I3_minFDE=i3_res["minFDE"].astype(np.float32),
                    I3_Top1_FDE=i3_res["Top1_FDE"].astype(np.float32),
                    I3_J_cov=i3_res["J_cov"].astype(np.float32),
                    I3_eff=i3_res["eff_good_clusters"].astype(np.float32),
                )
                ns = fb["obs"]["ns"]
                elap = float(time.perf_counter() - t_one)
                meta = {
                    "task_id": tid,
                    "fold": f,
                    "arm": t["arm"],
                    "seed": t["seed"],
                    "batch_size": bs,
                    "solo_max_diff": solo_diff,
                    "i3_ns_minFDE": float(i3_res["minFDE"][ns].mean()),
                    "elapsed_sec": elap,
                }
                c_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                print(f"[{idx:02d}/{len(tasks)}] {tid}: I3_ns_minFDE={meta['i3_ns_minFDE']:.4f} ({elap:.1f}s)", flush=True)

            (OUT_ROOT / "I3_STATUS.json").write_text(
                json.dumps(
                    {
                        "status": "RUNNING" if idx < len(tasks) else "COMPLETE",
                        "completed": idx,
                        "total": len(tasks),
                        "last_task": tid,
                        "elapsed_sec": float(time.perf_counter() - t_start),
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
    else:
        mc9_res = json.loads((OUT_ROOT / "MC_I3_9_SPOTCHECK.json").read_text(encoding="utf-8"))

    # Aggregate A4_SAME_PLACE.json
    for f in FOLDS:
        mc_i3_all[f]["mc_i3_9_spotcheck"] = mc9_res[f]

    reliable_mc2 = [f for f in FOLDS if mc_i3_all[f]["mc_i3_2_reliable_ge80"]]
    reliable_folds = [f for f in FOLDS if mc_i3_all[f]["mc_i3_2_reliable_ge80"] and mc_i3_all[f]["mc_i3_7_pass"]]
    out: dict[str, Any] = {
        "mc_i3_1_to_9": mc_i3_all,
        "reliable_folds_mc_i3_2_ge80": reliable_mc2,
        "reliable_folds_mc_i3_2_ge80_and_mc7": reliable_folds,
        "unreliable_or_invalid_folds": [f for f in FOLDS if f not in reliable_folds],
        "zara02_mc_i3_7_root_cause": (
            "zara02 has a 4-way symmetric corridor (h_orig moving 71.6%, bins 0/5/6/11), so I2a relative rotation lands back on the 4 axes "
            "(js_i2a=0.01461, moving 79.0%). In I3, ped_ids.isdisjoint(orig_pids) excludes the long-lived stationary/slow E-W group, leaving "
            "mostly N-S through-passers (moving 95.5%, bins 5/11 = 42.6%/27.0%, js_i3=0.03812 >= js_i2a) alongside MC-I3-2 exact=78.2% (<80%)."
        ),
        "p42": {},
        "p43_S_U_A0": {},
        "macro": {},
    }

    p42_caches: dict[tuple[str, str], dict[str, Any]] = {}
    arm_specs: list[tuple[str, str, tuple[str, ...]]] = [("p42", a, FOLDS) for a in A4_P42_ARMS] + [("p43_S_U", P43_A0_ARM, ("univ",))]

    for suite, arm, f_list in arm_specs:
        arm_res: dict[str, Any] = {}
        for f in f_list:
            fb = fold_bundles[f]
            tracks = fb["canon"]["tracks"]
            obs = fb["obs"]
            i3f = fb["i3_feat"]
            mc7_ok = bool(mc_i3_all[f]["mc_i3_7_pass"])
            cache = load_arm_fold_cache(suite, f, arm, include_i3=True)
            if suite == "p42":
                p42_caches[(arm, f)] = cache

            m0, m1, m2a, m3 = cache["mean"]["I0_minFDE"], cache["mean"]["I1_minFDE"], cache["mean"]["I2a_minFDE"], cache["mean"]["I3_minFDE"]
            s0, s1, s2a, s3 = cache["seeds"]["I0_minFDE"], cache["seeds"]["I1_minFDE"], cache["seeds"]["I2a_minFDE"], cache["seeds"]["I3_minFDE"]

            # Overall ns I1 - I0 check
            ns_i1 = boot_pair_delta(tracks, m0, m1, s0, s1, obs["ns"])
            ns_sig_pos = bool(ns_i1["ci95_delta"][0] > 0.0)

            rf_hard = boot_rf(tracks, m0, m1, m3, obs["hard_yes"])
            rf_ns = boot_rf(tracks, m0, m1, m3, obs["ns"])
            rf_app = boot_rf(tracks, m0, m1, m3, obs["enc_approach_gt15"])
            rf_app_hard = boot_rf(tracks, m0, m1, m3, obs["enc_approach_and_hard"])

            # hard_no comparison: I3 vs I2a vs I1
            hn = obs["hard_no"]
            hn_cmp = {
                "I1_minus_I0": boot_pair_delta(tracks, m0, m1, s0, s1, hn),
                "I2a_minus_I0": boot_pair_delta(tracks, m0, m2a, s0, s2a, hn),
                "I3_minus_I0": boot_pair_delta(tracks, m0, m3, s0, s3, hn),
            }

            # Threat tau_i3 H/M/L stratification (both hard_yes RF and hard_no Delta_I3)
            bins_hy = threat_bin_masks(i3f["tau_i3"], obs["hard_yes"])
            bins_hn = threat_bin_masks(i3f["tau_i3"], obs["hard_no"])
            tau_i3_strat = {
                "hard_yes_RF_by_tau_i3": {bk: boot_rf(tracks, m0, m1, m3, bins_hy[bk]) for bk in ("H", "M", "L")},
                "hard_no_Delta_I3_by_tau_i3": {bk: boot_pair_delta(tracks, m0, m3, s0, s3, bins_hn[bk]) for bk in ("H", "M", "L")},
            }

            # Nearest-neighbor distance d_nn_i3 stratification (median split on ns)
            med_dnn = float(np.median(i3f["d_nn_i3"][obs["ns"]]))
            near_m = i3f["d_nn_i3"] <= med_dnn
            far_m = i3f["d_nn_i3"] > med_dnn
            dnn_strat = {
                "median_d_nn_i3_m": med_dnn,
                "hard_yes_RF_near": boot_rf(tracks, m0, m1, m3, obs["hard_yes"] & near_m),
                "hard_yes_RF_far": boot_rf(tracks, m0, m1, m3, obs["hard_yes"] & far_m),
                "hard_no_Delta_I3_near": boot_pair_delta(tracks, m0, m3, s0, s3, obs["hard_no"] & near_m),
                "hard_no_Delta_I3_far": boot_pair_delta(tracks, m0, m3, s0, s3, obs["hard_no"] & far_m),
            }

            # Sensitivities (§8 + MC-I3-2 exact match only + MC-I3-8 conflict excluded)
            ex_m = i3f["exact_match"]
            noconf_m = ~i3f["conflict"]
            sens = {
                "exact_match_only_hard_yes_RF": boot_rf(tracks, m0, m1, m3, obs["hard_yes"] & ex_m),
                "exact_match_only_ns_RF": boot_rf(tracks, m0, m1, m3, obs["ns"] & ex_m),
                "exact_match_only_hard_no_Delta_I3": boot_pair_delta(tracks, m0, m3, s0, s3, obs["hard_no"] & ex_m),
                "no_conflict_triggered_by_gt5": bool(mc_i3_all[f]["mc_i3_8_needs_sensitivity_gt5"]),
                "no_conflict_hard_yes_RF": boot_rf(tracks, m0, m1, m3, obs["hard_yes"] & noconf_m),
                "no_conflict_ns_RF": boot_rf(tracks, m0, m1, m3, obs["ns"] & noconf_m),
                "no_conflict_hard_no_Delta_I3": boot_pair_delta(tracks, m0, m3, s0, s3, obs["hard_no"] & noconf_m),
            }

            arm_res[f] = {
                "fold_reliable_mc_i3_2": bool(mc_i3_all[f]["mc_i3_2_reliable_ge80"]),
                "fold_mc_i3_2_flag": mc_i3_all[f]["mc_i3_2_flag"],
                "ns_I1_minus_I0_sig_pos": ns_sig_pos,
                "ns_I1_minus_I0": ns_i1,
                "primary_hard_yes_RF": rf_hard,
                "verdict_hard_yes": verdict_a4(rf_hard, mc7_ok),
                "ns_RF": rf_ns,
                "verdict_ns_if_sig_pos": verdict_a4(rf_ns, mc7_ok) if ns_sig_pos else "NOT_APPLICABLE_NS_CI_SPANS_ZERO",
                "enc_approach_gt15_RF": rf_app,
                "enc_approach_and_hard_RF": rf_app_hard,
                "hard_no_comparison": hn_cmp,
                "tau_i3_strat": tau_i3_strat,
                "d_nn_i3_strat": dnn_strat,
                "sensitivities": sens,
            }

        if suite == "p42":
            out["p42"][arm] = arm_res
        else:
            out["p43_S_U_A0"] = arm_res["univ"]

    # Macro averages (Reliable folds >= 80% ONLY vs All 5 folds reference)
    for arm in A4_P42_ARMS:
        macro_arm = {}
        for lbl, f_sub in (("reliable_folds_only", reliable_folds), ("all_5_folds_ref", list(FOLDS))):
            e_hy = [(f, fold_bundles[f]["canon"]["tracks"], p42_caches[(arm, f)]["mean"]["I0_minFDE"], p42_caches[(arm, f)]["mean"]["I1_minFDE"], p42_caches[(arm, f)]["mean"]["I3_minFDE"], fold_bundles[f]["obs"]["hard_yes"]) for f in f_sub]
            e_ns = [(f, fold_bundles[f]["canon"]["tracks"], p42_caches[(arm, f)]["mean"]["I0_minFDE"], p42_caches[(arm, f)]["mean"]["I1_minFDE"], p42_caches[(arm, f)]["mean"]["I3_minFDE"], fold_bundles[f]["obs"]["ns"]) for f in f_sub]
            e_ap = [(f, fold_bundles[f]["canon"]["tracks"], p42_caches[(arm, f)]["mean"]["I0_minFDE"], p42_caches[(arm, f)]["mean"]["I1_minFDE"], p42_caches[(arm, f)]["mean"]["I3_minFDE"], fold_bundles[f]["obs"]["enc_approach_gt15"]) for f in f_sub]
            rf_hy = boot_macro_rf(e_hy)
            rf_ns = boot_macro_rf(e_ns)
            rf_ap = boot_macro_rf(e_ap)
            mc7_all = all(bool(mc_i3_all[f]["mc_i3_7_pass"]) for f in f_sub)
            macro_arm[lbl] = {
                "hard_yes_RF": rf_hy,
                "verdict_hard_yes": verdict_a4(rf_hy, mc7_all),
                "ns_RF": rf_ns,
                "enc_approach_gt15_RF": rf_ap,
            }
        out["macro"][arm] = macro_arm

    (OUT_ROOT / "A4_SAME_PLACE.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved A4_SAME_PLACE.json in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

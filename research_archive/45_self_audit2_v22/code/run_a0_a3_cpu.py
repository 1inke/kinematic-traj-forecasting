"""Run A0 manipulation checks, per_window_features.npz, A1 threat strata, A2 subgroup power, and A3 gate bounds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from common_audit2 import (  # noqa: E402  (also ensures torch loads before numpy on Windows)
    BOOT_SEED,
    BOOT_SEED,
    DATA_ROOT,
    FOLDS,
    OUT_ROOT,
    P42_ARMS,
    P43_A0_ARM,
    P44_OUT,
    boot_macro_delta,
    boot_pair_delta,
    build_i3_dataset_and_mc,
    canonical_split_meta,
    compute_obs_features_and_masks,
    disable_win_throttling,
    load_arm_fold_cache,
    moving_heading_hist12,
    reconstruct_i2_with_futures,
    threat_bin_masks,
    verify_mc_a1_3,
    verdict_a1,
    verdict_a3,
)
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from eth_ucy_untruncated import UntruncatedETHUCYDataset

A2_SUBGROUP_LIST = (
    "enc_yes",
    "enc_no",
    "enc_near_only",
    "enc_approach_gt15",
    "enc_approach_and_hard",
    "hard_yes",
    "hard_no",
    "slow_le05",
    "fast_gt13",
)
A3_FEATURES = ("v_mean", "v_last", "curv", "acc", "n_other", "d_nn", "tau_orig", "t_cpa_orig", "n_2m", "rv_k3")


def prepare_fold_bundle(fold: str, split_mc_ref: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct features, I2a/I2b futures, I3 scenes/features, and verify MC0 + MC-A1-1/2."""
    t_ds = UntruncatedETHUCYDataset(DATA_ROOT, fold, "test")
    tr_ds = UntruncatedETHUCYDataset(DATA_ROOT, fold, "train")
    va_ds = UntruncatedETHUCYDataset(DATA_ROOT, fold, "val")

    canon = canonical_split_meta(t_ds.scenes)
    obs = compute_obs_features_and_masks(t_ds.scenes, canon)

    with np.load(P44_OUT / "split_meta" / f"{fold}.npz") as sm:
        sm_wkeys = sm["wkeys"]
        sm_n_other = sm["n_other"]
        sm_has_enc = sm["has_encounter"]
        sm_conf_a = sm["conflict_i2a"]
        sm_conf_b = sm["conflict_i2b"]
        sm_tracks = sm["tracks"]
        sm_recs = sm["recordings"]
        sm_peds = sm["ped_ids"]
        sm_t0 = sm["t0"]

    wkey_eq = bool(np.array_equal(canon["wkeys"], sm_wkeys))
    nother_eq = bool(np.array_equal(obs["n_other_check"], sm_n_other))
    enc_eq = bool(np.array_equal(obs["enc_all"], sm_has_enc))
    assert wkey_eq and nother_eq and enc_eq, f"MC0 failed on {fold}: wkey={wkey_eq} nother={nother_eq} enc={enc_eq}"

    feat_a, conf_a, mc_a, h_i2a = reconstruct_i2_with_futures(t_ds.scenes, t_ds.scenes, canon, mode="I2a", seed=2026)
    donor_b = tr_ds.scenes + va_ds.scenes + (t_ds.scenes if fold == "univ" else [])
    feat_b, conf_b, mc_b, _ = reconstruct_i2_with_futures(t_ds.scenes, donor_b, canon, mode="I2b", seed=2026)

    conf_a_eq = bool(np.array_equal(conf_a, sm_conf_a))
    conf_b_eq = bool(np.array_equal(conf_b, sm_conf_b))
    assert conf_a_eq and conf_b_eq, f"MC-A1-1 failed on {fold}: conf_a={conf_a_eq} conf_b={conf_b_eq}"

    ref_f = split_mc_ref[fold]
    mc_cmp = {}
    max_rel = 0.0
    for mode, obs_mc in (("I2a", mc_a), ("I2b", mc_b)):
        ref_mc = ref_f[mode]
        diffs = {}
        for k, rv in ref_mc.items():
            if isinstance(rv, (int, float)) and not isinstance(rv, bool):
                ov = float(obs_mc[k])
                rel = abs(ov - float(rv)) / max(abs(float(rv)), 1.0)
                diffs[k] = rel
                max_rel = max(max_rel, rel)
        mc_cmp[mode] = {"max_rel_diff": max(diffs.values()), "pass": max(diffs.values()) < 1e-6}
    assert max_rel < 1e-6, f"MC-A1-2 failed on {fold}: max_rel={max_rel}"

    _, feat_i3, mc_i3 = build_i3_dataset_and_mc(t_ds.scenes, canon, i2a_heading_hist=h_i2a, seed=2027)

    # Original moving neighbor heading hist for completeness
    h_orig_tot = np.zeros((12,), dtype=np.float64)
    for sc in t_ds.scenes:
        if sc["n_agents"] > 1 and sc["target_mask"].any():
            for i in np.where(sc["target_mask"])[0].tolist():
                hh, _, _ = moving_heading_hist12(np.delete(sc["past"], i, axis=0))
                h_orig_tot += hh

    return {
        "fold": fold,
        "canon": canon,
        "tracks": sm_tracks,
        "recordings": sm_recs,
        "ped_ids": sm_peds,
        "t0": sm_t0,
        "obs": obs,
        "i2a": feat_a,
        "conf_a": conf_a,
        "i2b": feat_b,
        "conf_b": conf_b,
        "i3": feat_i3,
        "mc0": {"pass": True, "windows": int(len(sm_wkeys)), "wkeys_match": wkey_eq, "n_other_match": nother_eq, "has_encounter_match": enc_eq},
        "mc_a1_1": {"pass": True, "conflict_i2a_match": conf_a_eq, "conflict_i2b_match": conf_b_eq},
        "mc_a1_2": {"pass": True, "max_rel_diff": max_rel, "modes": mc_cmp},
        "mc_i3_preview": mc_i3,
    }


def save_per_window_features(bundles: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Save unified per_window_features.npz across all folds in canonical order."""
    cols: dict[str, list[np.ndarray]] = {}

    def _add(k: str, arr: np.ndarray) -> None:
        cols.setdefault(k, []).append(arr)

    for fold, b in bundles.items():
        n = len(b["tracks"])
        _add("fold", np.array([fold] * n))
        _add("wkeys", b["canon"]["wkeys"])
        _add("tracks", b["tracks"])
        _add("recordings", b["recordings"])
        _add("ped_ids", b["ped_ids"])
        _add("t0", b["t0"])
        for mk in ("ns", *A2_SUBGROUP_LIST):
            _add(f"mask_{mk}", b["obs"][mk].astype(bool))
        for fk in ("v_mean", "v_last", "curv", "acc", "n_other", "d_nn", "tau_orig", "t_cpa_orig", "tau_orig_rob3", "t_cpa_orig_rob3", "n_2m", "rv_k3"):
            _add(fk, b["obs"][fk].astype(np.float32))
        for pfx, dct in (("i2a", b["i2a"]), ("i2b", b["i2b"])):
            for fk, arr in dct.items():
                dtype = bool if arr.dtype == bool else np.float32
                _add(f"{pfx}_{fk}", arr.astype(dtype))
        _add("conflict_i2a", b["conf_a"].astype(bool))
        _add("conflict_i2b", b["conf_b"].astype(bool))
        for fk, arr in b["i3"].items():
            dtype = bool if arr.dtype == bool else np.float32
            _add(f"i3_{fk}", arr.astype(dtype))

    merged = {k: np.concatenate(v, axis=0) for k, v in cols.items()}
    np.savez_compressed(out_path, **merged)


def _single_track_drop_sensitivity(tracks: np.ndarray, v0: np.ndarray, vx: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    if int(mask.sum()) == 0:
        return {"windows": 0}
    tr = tracks[mask]
    diff = (vx[mask] - v0[mask]).astype(np.float64)
    orig_delta = float(diff.mean())
    units, inv = np.unique(tr, return_inverse=True)
    if len(units) <= 1:
        return {"windows": int(mask.sum()), "tracks": int(len(units)), "orig_delta_m": orig_delta, "sign_flipped": False, "note": "single_track"}
    sum_d = np.bincount(inv, weights=diff, minlength=len(units))
    cnt_d = np.bincount(inv, minlength=len(units))
    drop_idx = int(np.argmax(np.abs(sum_d)))
    keep = inv != drop_idx
    new_delta = float(diff[keep].mean())
    flipped = (orig_delta > 0 and new_delta < 0) or (orig_delta < 0 and new_delta > 0)
    return {
        "orig_delta_m": orig_delta,
        "dropped_track": str(units[drop_idx]),
        "dropped_windows": int(cnt_d[drop_idx]),
        "dropped_sum_delta_m": float(sum_d[drop_idx]),
        "new_delta_m": new_delta,
        "sign_flipped": bool(flipped),
    }


def run_a2_power(bundles: dict[str, dict[str, Any]], folds_run: tuple[str, ...]) -> dict[str, Any]:
    """A2: Sample sizes, clustered 95% CIs, top-10 concentration, single-track drop & univ recording splits."""
    out: dict[str, Any] = {"p42": {}, "p43_S_U_A0": {}, "macro_5fold_vs_4fold_no_eth": {}}

    arm_specs: list[tuple[str, str, tuple[str, ...]]] = [("p42", a, folds_run) for a in P42_ARMS]
    if "univ" in folds_run:
        arm_specs.append(("p43_S_U", P43_A0_ARM, ("univ",)))

    # Collect per-arm per-fold data for macro summary
    p42_caches: dict[tuple[str, str], dict[str, Any]] = {}

    for suite, arm, f_list in arm_specs:
        arm_res: dict[str, Any] = {}
        for fold in f_list:
            b = bundles[fold]
            tracks = b["tracks"]
            obs = b["obs"]
            cache = load_arm_fold_cache(suite, fold, arm, include_i3=False)
            if suite == "p42":
                p42_caches[(arm, fold)] = cache

            ns = obs["ns"]
            sub_masks: dict[str, np.ndarray] = {k: obs[k] for k in ("ns", *A2_SUBGROUP_LIST)}
            for bk, bm in threat_bin_masks(obs["tau_orig"], ns).items():
                sub_masks[f"tau_orig_{bk}"] = bm
            for bk, bm in threat_bin_masks(b["i2a"]["tau"], ns).items():
                sub_masks[f"tau_swap_i2a_{bk}"] = bm
            for bk, bm in threat_bin_masks(b["i2b"]["tau"], ns).items():
                sub_masks[f"tau_swap_i2b_{bk}"] = bm
            for bk, bm in threat_bin_masks(b["i2a"]["tau"], obs["hard_no"]).items():
                sub_masks[f"hard_no_x_tau_i2a_{bk}"] = bm

            fold_entry: dict[str, Any] = {"subgroups": {}, "univ_recording_split": None}
            v0_m = cache["mean"]["I0_minFDE"]
            v0_s = cache["seeds"]["I0_minFDE"]

            for sk, smask in sub_masks.items():
                sg_obj: dict[str, Any] = {}
                for iv in ("I1", "I2a", "I2b"):
                    vx_m = cache["mean"][f"{iv}_minFDE"]
                    vx_s = cache["seeds"][f"{iv}_minFDE"]
                    st = boot_pair_delta(tracks, v0_m, vx_m, v0_s, vx_s, smask, is_pp=False, boot_seed=BOOT_SEED)
                    if iv in ("I1", "I2a") and int(smask.sum()) > 0:
                        st["drop_max_track_sens"] = _single_track_drop_sensitivity(tracks, v0_m, vx_m, smask)
                    sg_obj[iv] = st
                fold_entry["subgroups"][sk] = sg_obj

            if fold == "univ":
                rec_split = {}
                for rec_name in ("students001", "students003"):
                    rm = b["recordings"] == rec_name
                    rec_entry = {}
                    for sk in ("ns", "hard_yes", "hard_no", "enc_approach_gt15", "enc_approach_and_hard", "fast_gt13"):
                        mk = sub_masks[sk] & rm
                        rec_entry[sk] = {
                            iv: boot_pair_delta(tracks, v0_m, cache["mean"][f"{iv}_minFDE"], v0_s, cache["seeds"][f"{iv}_minFDE"], mk)
                            for iv in ("I1", "I2a", "I2b")
                        }
                    rec_split[rec_name] = rec_entry
                fold_entry["univ_recording_split"] = rec_split

            arm_res[fold] = fold_entry

        if suite == "p42":
            out["p42"][arm] = arm_res
        else:
            out["p43_S_U_A0"] = arm_res["univ"]

    if len(folds_run) == 5:
        for arm in P42_ARMS:
            macro_arm = {}
            for sk in ("ns", "hard_yes", "hard_no", "enc_approach_gt15", "enc_approach_and_hard", "fast_gt13"):
                entries_5 = []
                entries_4 = []
                for f in FOLDS:
                    b = bundles[f]
                    c = p42_caches[(arm, f)]
                    e = (f, b["tracks"], c["mean"]["I0_minFDE"], c["mean"]["I1_minFDE"], c["seeds"]["I0_minFDE"], c["seeds"]["I1_minFDE"], b["obs"][sk])
                    entries_5.append(e)
                    if f != "eth":
                        entries_4.append(e)
                macro_arm[sk] = {
                    "macro_5fold_with_eth": boot_macro_delta(entries_5, is_pp=False),
                    "macro_4fold_no_eth": boot_macro_delta(entries_4, is_pp=False),
                }
            out["macro_5fold_vs_4fold_no_eth"][arm] = macro_arm
    return out


def _a1_bins_and_verdict(
    tracks: np.ndarray,
    cache: dict[str, Any],
    base_mask: np.ndarray,
    tau_swap: np.ndarray,
    intv: str,
) -> dict[str, Any]:
    bins = threat_bin_masks(tau_swap, base_mask)
    v0_m, v0_s = cache["mean"]["I0_minFDE"], cache["seeds"]["I0_minFDE"]
    vx_m, vx_s = cache["mean"][f"{intv}_minFDE"], cache["seeds"][f"{intv}_minFDE"]
    v1_m, v1_s = cache["mean"]["I1_minFDE"], cache["seeds"]["I1_minFDE"]
    res_i2 = {}
    res_i1 = {}
    for bk in ("H", "M", "L"):
        res_i2[bk] = boot_pair_delta(tracks, v0_m, vx_m, v0_s, vx_s, bins[bk])
        res_i1[bk] = boot_pair_delta(tracks, v0_m, v1_m, v0_s, v1_s, bins[bk])
    v = verdict_a1(res_i2["L"], res_i2["H"], res_i1["L"])
    return {"bins_I2": res_i2, "bins_I1": res_i1, "verdict": v}


def run_a1_threat_strata(bundles: dict[str, dict[str, Any]], folds_run: tuple[str, ...]) -> dict[str, Any]:
    """A1: Stratify I2 error by incoming threat tau_swap (H/M/L), crosstab, d0, density, and donor true future."""
    out: dict[str, Any] = {"p42": {}, "p43_S_U_A0": {}, "macro_primary_hard_no_i2a": {}}

    arm_specs: list[tuple[str, str, tuple[str, ...]]] = [("p42", a, folds_run) for a in P42_ARMS]
    if "univ" in folds_run:
        arm_specs.append(("p43_S_U", P43_A0_ARM, ("univ",)))

    p42_caches: dict[tuple[str, str], dict[str, Any]] = {}

    for suite, arm, f_list in arm_specs:
        arm_res: dict[str, Any] = {}
        for fold in f_list:
            b = bundles[fold]
            tracks = b["tracks"]
            obs = b["obs"]
            cache = load_arm_fold_cache(suite, fold, arm, include_i3=False)
            if suite == "p42":
                p42_caches[(arm, fold)] = cache

            v0_m, v0_s = cache["mean"]["I0_minFDE"], cache["seeds"]["I0_minFDE"]
            v1_m, v1_s = cache["mean"]["I1_minFDE"], cache["seeds"]["I1_minFDE"]

            fold_obj: dict[str, Any] = {"by_mode": {}, "crosstab_i2a": {}, "d0_strat_i2a_hard_no": {}, "density_confound_i2a_hard_no": {}, "donor_true_future_check": {}}

            # Main + companion threat bins
            for intv, feat_k, tau_k, lbl in (
                ("I2a", "i2a", "tau", "I2a_v_last"),
                ("I2b", "i2b", "tau", "I2b_v_last"),
                ("I2a", "i2a", "tau_rob3", "I2a_v_rob3"),
            ):
                tau_arr = b[feat_k][tau_k]
                fold_obj["by_mode"][lbl] = {
                    "hard_no": _a1_bins_and_verdict(tracks, cache, obs["hard_no"], tau_arr, intv),
                    "hard_yes": _a1_bins_and_verdict(tracks, cache, obs["hard_yes"], tau_arr, intv),
                }

            # Crosstab tau_orig x tau_swap (I2a, v_last) on hard_no and hard_yes
            for sub_lbl in ("hard_no", "hard_yes"):
                base_m = obs[sub_lbl]
                b_orig = threat_bin_masks(obs["tau_orig"], base_m)
                b_swap = threat_bin_masks(b["i2a"]["tau"], base_m)
                v2_m, v2_s = cache["mean"]["I2a_minFDE"], cache["seeds"]["I2a_minFDE"]

                cells_3x3 = {}
                for ko in ("H", "M", "L"):
                    for ks in ("H", "M", "L"):
                        cm = b_orig[ko] & b_swap[ks]
                        cells_3x3[f"{ko}_to_{ks}"] = {
                            "I2a": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, cm),
                            "I1": boot_pair_delta(tracks, v0_m, v1_m, v0_s, v1_s, cm),
                        }
                new_th = (b_orig["M"] | b_orig["L"]) & b_swap["H"]
                same_th = (b_orig["H"] & b_swap["H"]) | (b_orig["M"] & b_swap["M"]) | (b_orig["L"] & b_swap["L"])
                rem_th = b_orig["H"] & (b_swap["M"] | b_swap["L"])
                summary_3 = {}
                for sk, mk in (("new_threat", new_th), ("same_threat", same_th), ("threat_removed", rem_th)):
                    summary_3[sk] = {
                        "I2a": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, mk),
                        "I1": boot_pair_delta(tracks, v0_m, v1_m, v0_s, v1_s, mk),
                    }
                fold_obj["crosstab_i2a"][sub_lbl] = {"cells_3x3": cells_3x3, "summary_3": summary_3}

            # §2.3 d0 stratification on hard_no (I2a): d0_min < 1m vs >= 1m, plus within H & L threat bins
            v2_m, v2_s = cache["mean"]["I2a_minFDE"], cache["seeds"]["I2a_minFDE"]
            hn = obs["hard_no"]
            d0_min = b["i2a"]["d0_min"]
            d0_jstar = b["i2a"]["d0_jstar"]
            bins_hn = threat_bin_masks(b["i2a"]["tau"], hn)
            fold_obj["d0_strat_i2a_hard_no"] = {
                "d0_min_lt1": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, hn & (d0_min < 1.0)),
                "d0_min_ge1": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, hn & (d0_min >= 1.0)),
                "d0_min_lt1_in_H": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, bins_hn["H"] & (d0_min < 1.0)),
                "d0_min_ge1_in_H": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, bins_hn["H"] & (d0_min >= 1.0)),
                "d0_min_lt1_in_L": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, bins_hn["L"] & (d0_min < 1.0)),
                "d0_min_ge1_in_L": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, bins_hn["L"] & (d0_min >= 1.0)),
                "d0_jstar_lt1": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, hn & (d0_jstar < 1.0)),
                "d0_jstar_ge1": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, hn & (d0_jstar >= 1.0)),
            }

            # §7.4 Density confounding check inside threat bins (split by fold median n_other on ns)
            med_no = float(np.median(obs["n_other"][obs["ns"]]))
            lo_dens = obs["n_other"] <= med_no
            hi_dens = obs["n_other"] > med_no
            split_rule = f"<= {med_no:.1f} vs > {med_no:.1f}"
            if int((hn & hi_dens).sum()) == 0:
                lo_dens = obs["n_other"] < med_no
                hi_dens = obs["n_other"] >= med_no
                split_rule = f"< {med_no:.1f} vs >= {med_no:.1f}"
            dens_obj: dict[str, Any] = {"median_n_other_ns": med_no, "split_rule": split_rule, "bins": {}}
            for bk in ("H", "M", "L"):
                dens_obj["bins"][bk] = {
                    "low_density": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, bins_hn[bk] & lo_dens),
                    "high_density": boot_pair_delta(tracks, v0_m, v2_m, v0_s, v2_s, bins_hn[bk] & hi_dens),
                }
            fold_obj["density_confound_i2a_hard_no"] = dens_obj

            # §8 Row 1: donor true future check (hybrid + valid-fut-only coverage)
            hn_vf_frac = float(b["i2a"]["valid_fut_frac"][hn].mean())
            hn_has_vf = hn & b["i2a"]["has_valid_fut"]
            fold_obj["donor_true_future_check"] = {
                "mean_donor_valid_fut_nb_frac": hn_vf_frac,
                "windows_with_ge1_valid_fut_pct": float(hn_has_vf.sum() / max(int(hn.sum()), 1) * 100.0),
                "I2a_hard_no_gtfut_hybrid": _a1_bins_and_verdict(tracks, cache, hn, b["i2a"]["tau_gtfut_hyb"], "I2a"),
                "I2b_hard_no_gtfut_hybrid": _a1_bins_and_verdict(tracks, cache, hn, b["i2b"]["tau_gtfut_hyb"], "I2b"),
                "I2a_hard_no_gtfut_valid_only": _a1_bins_and_verdict(tracks, cache, hn_has_vf, b["i2a"]["tau_gtfut_val"], "I2a"),
            }

            arm_res[fold] = fold_obj

        if suite == "p42":
            out["p42"][arm] = arm_res
        else:
            out["p43_S_U_A0"] = arm_res["univ"]

    if len(folds_run) == 5:
        for arm in P42_ARMS:
            macro_obj = {}
            for subset_name, use_folds in (("macro_5fold_with_eth", FOLDS), ("macro_4fold_no_eth", ("hotel", "univ", "zara01", "zara02"))):
                b_i2 = {}
                b_i1 = {}
                for bk in ("H", "M", "L"):
                    e_i2, e_i1 = [], []
                    for f in use_folds:
                        b = bundles[f]
                        c = p42_caches[(arm, f)]
                        mk = threat_bin_masks(b["i2a"]["tau"], b["obs"]["hard_no"])[bk]
                        e_i2.append((f, b["tracks"], c["mean"]["I0_minFDE"], c["mean"]["I2a_minFDE"], c["seeds"]["I0_minFDE"], c["seeds"]["I2a_minFDE"], mk))
                        e_i1.append((f, b["tracks"], c["mean"]["I0_minFDE"], c["mean"]["I1_minFDE"], c["seeds"]["I0_minFDE"], c["seeds"]["I1_minFDE"], mk))
                    b_i2[bk] = boot_macro_delta(e_i2)
                    b_i1[bk] = boot_macro_delta(e_i1)
                macro_obj[subset_name] = {
                    "bins_I2a": b_i2,
                    "bins_I1": b_i1,
                    "verdict": verdict_a1(b_i2["L"], b_i2["H"], b_i1["L"]),
                }
            out["macro_primary_hard_no_i2a"][arm] = macro_obj
    return out


def _gate_eval_vector(
    tracks: np.ndarray,
    cache: dict[str, Any],
    mask_eval: np.ndarray,
    g_open: np.ndarray,  # bool: True => I0 (gate ON), False => I1 (gate OFF)
) -> dict[str, Any]:
    """Evaluate combined predictor g*I0 + (1-g)*I1 relative to I0 on mask_eval."""
    res: dict[str, Any] = {"off_rate_pct": float((~g_open[mask_eval]).mean() * 100.0)}
    for m_k, is_pp in (("minFDE", False), ("minADE", False), ("J_cov", True)):
        v0_m = cache["mean"][f"I0_{m_k}"]
        v1_m = cache["mean"][f"I1_{m_k}"]
        vg_m = np.where(g_open, v0_m, v1_m)
        v0_s = cache["seeds"][f"I0_{m_k}"]
        v1_s = cache["seeds"][f"I1_{m_k}"]
        vg_s = [np.where(g_open, a0, a1) for a0, a1 in zip(v0_s, v1_s)]
        res[m_k] = boot_pair_delta(tracks, v0_m, vg_m, v0_s, vg_s, mask_eval, is_pp=is_pp)
    return res


def _fit_r1_rule(X: np.ndarray, delta: np.ndarray, w: np.ndarray, min_leaf: int = 200) -> dict[str, Any]:
    """Exact optimal 1D threshold minimizing weighted sum of delta_off."""
    n = len(delta)
    best = {"feat_idx": 0, "dir": "<=", "thresh": 0.0, "obj": 0.0}
    for j in range(X.shape[1]):
        col = X[:, j]
        order = np.argsort(col, kind="mergesort")
        s_x = col[order]
        s_wd = w[order] * delta[order]
        # Candidate splits strictly between distinct feature values with >= min_leaf samples on each side
        uniq_breaks = np.where(s_x[:-1] < s_x[1:])[0]
        uniq_breaks = uniq_breaks[(uniq_breaks + 1 >= min_leaf) & (n - (uniq_breaks + 1) >= min_leaf)]
        if len(uniq_breaks) == 0:
            continue
        pref = np.cumsum(s_wd)
        tot = float(pref[-1])
        left_obj = pref[uniq_breaks]
        right_obj = tot - left_obj

        il = int(np.argmin(left_obj))
        if left_obj[il] < best["obj"]:
            idx = int(uniq_breaks[il])
            best = {"feat_idx": j, "dir": "<=", "thresh": float(0.5 * (s_x[idx] + s_x[idx + 1])), "obj": float(left_obj[il])}
        ir = int(np.argmin(right_obj))
        if right_obj[ir] < best["obj"]:
            idx = int(uniq_breaks[ir])
            best = {"feat_idx": j, "dir": ">", "thresh": float(0.5 * (s_x[idx] + s_x[idx + 1])), "obj": float(right_obj[ir])}
    return best


def _apply_r1_rule(X: np.ndarray, rule: dict[str, Any]) -> np.ndarray:
    """Return g_open (True => keep interaction I0, False => gate OFF use I1)."""
    if rule["obj"] >= 0.0:
        return np.ones((X.shape[0],), dtype=bool)
    col = X[:, rule["feat_idx"]]
    if rule["dir"] == "<=":
        gate_off = col <= rule["thresh"]
    else:
        gate_off = col > rule["thresh"]
    return ~gate_off


def _fit_and_eval_loocv(
    folds_list: list[str],
    fold_X: dict[str, np.ndarray],
    fold_tracks: dict[str, np.ndarray],
    fold_caches: dict[str, dict[str, Any]],
    fold_eval_masks: dict[str, np.ndarray],
    fold_vmean: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Run leave-one-fold-out (or split CV) for G0, G1, G2-R1, G2-R2, and LogisticRegression AUROC."""
    per_fold: dict[str, Any] = {}
    held_g = {gk: {} for gk in ("G0", "G1", "G2_R1", "G2_R2")}

    for ho_fold in folds_list:
        tr_folds = [f for f in folds_list if f != ho_fold]
        X_tr = np.concatenate([fold_X[f] for f in tr_folds], axis=0)
        delta_tr = np.concatenate([fold_caches[f]["mean"]["I1_minFDE"] - fold_caches[f]["mean"]["I0_minFDE"] for f in tr_folds], axis=0)
        mask_tr = np.concatenate([fold_eval_masks[f] for f in tr_folds], axis=0)

        # Equal weight per training fold on evaluation (non-solo) windows
        w_parts = []
        for f in tr_folds:
            m_f = fold_eval_masks[f]
            n_f = max(int(m_f.sum()), 1)
            w_f = np.where(m_f, 1.0 / (len(tr_folds) * n_f), 0.0)
            w_parts.append(w_f)
        w_tr = np.concatenate(w_parts, axis=0)

        X_tr_ns = X_tr[mask_tr]
        d_tr_ns = delta_tr[mask_tr]
        w_tr_ns = w_tr[mask_tr]
        w_tr_ns = w_tr_ns / w_tr_ns.sum()

        # Fit R1
        r1_rule = _fit_r1_rule(X_tr_ns, d_tr_ns, w_tr_ns, min_leaf=200)
        r1_desc = "ALWAYS_ON (no improving split)" if r1_rule["obj"] >= 0.0 else f"{A3_FEATURES[r1_rule['feat_idx']]} {r1_rule['dir']} {r1_rule['thresh']:.4f}"

        # Fit R2 regressor (depth <= 2, max_leaf_nodes=4, min_samples_leaf=200)
        tree_reg = DecisionTreeRegressor(max_depth=2, max_leaf_nodes=4, min_samples_leaf=200, random_state=2026)
        tree_reg.fit(X_tr_ns, d_tr_ns, sample_weight=w_tr_ns)
        tree_text = export_text(tree_reg, feature_names=list(A3_FEATURES))

        # Fit R2 classifier sanity check
        y_tr_bin = (d_tr_ns < 0.0).astype(np.int32)
        tree_cls = DecisionTreeClassifier(max_depth=2, max_leaf_nodes=4, min_samples_leaf=200, random_state=2026)
        tree_cls.fit(X_tr_ns, y_tr_bin, sample_weight=w_tr_ns * np.abs(d_tr_ns))

        # Logistic regression for y = 1[I1 < I0 - 0.01]
        y_lr_tr = (d_tr_ns < -0.01).astype(np.int32)
        scaler = StandardScaler()
        X_tr_std = scaler.fit_transform(X_tr_ns)
        lr_w = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=2026)
        lr_w.fit(X_tr_std, y_lr_tr, sample_weight=w_tr_ns * len(d_tr_ns))
        lr_unw = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=2026)
        lr_unw.fit(X_tr_std, y_lr_tr)

        # Evaluate on held-out fold (only evaluate non-solo finite rows m_ho)
        X_ho = fold_X[ho_fold]
        c_ho = fold_caches[ho_fold]
        m_ho = fold_eval_masks[ho_fold]
        tr_ho = fold_tracks[ho_fold]
        d_ho = c_ho["mean"]["I1_minFDE"] - c_ho["mean"]["I0_minFDE"]
        assert np.isfinite(X_tr_ns).all(), "Non-finite X_tr_ns"
        assert np.isfinite(X_ho[m_ho]).all(), f"Non-finite X_ho[m_ho] on {ho_fold}"

        g0_open = ~(d_ho < 0.0)
        g2_r1_open = np.ones((len(X_ho),), dtype=bool)
        g2_r1_open[m_ho] = _apply_r1_rule(X_ho[m_ho], r1_rule)
        g2_r2_open = np.ones((len(X_ho),), dtype=bool)
        g2_r2_open[m_ho] = ~(tree_reg.predict(X_ho[m_ho]) < 0.0)
        g2_cls_open = np.ones((len(X_ho),), dtype=bool)
        g2_cls_open[m_ho] = ~(tree_cls.predict(X_ho[m_ho]) == 1)

        held_g["G0"][ho_fold] = g0_open
        held_g["G2_R1"][ho_fold] = g2_r1_open
        held_g["G2_R2"][ho_fold] = g2_r2_open

        # AUROC on held-out ns
        y_lr_ho = (d_ho[m_ho] < -0.01).astype(np.int32)
        X_ho_std = scaler.transform(X_ho[m_ho])
        auc_w = float(roc_auc_score(y_lr_ho, lr_w.predict_proba(X_ho_std)[:, 1])) if len(np.unique(y_lr_ho)) > 1 else float("nan")
        auc_unw = float(roc_auc_score(y_lr_ho, lr_unw.predict_proba(X_ho_std)[:, 1])) if len(np.unique(y_lr_ho)) > 1 else float("nan")

        # §8 Row 5 diagnostic on gated-off windows
        r1_diag = _gated_off_diag(d_ho, fold_vmean[ho_fold], m_ho, g2_r1_open)
        r2_diag = _gated_off_diag(d_ho, fold_vmean[ho_fold], m_ho, g2_r2_open)

        per_fold[ho_fold] = {
            "G0_oracle": _gate_eval_vector(tr_ho, c_ho, m_ho, g0_open),
            "G2_R1": {**_gate_eval_vector(tr_ho, c_ho, m_ho, g2_r1_open), "rule": r1_desc, "off_diag": r1_diag},
            "G2_R2_reg": {**_gate_eval_vector(tr_ho, c_ho, m_ho, g2_r2_open), "tree": tree_text, "off_diag": r2_diag},
            "G2_R2_cls_diag": _gate_eval_vector(tr_ho, c_ho, m_ho, g2_cls_open),
            "auroc_y_lt_neg001": {
                "pos_rate_pct": float(y_lr_ho.mean() * 100.0),
                "auc_fold_weighted": auc_w,
                "auc_unweighted": auc_unw,
                "top_coef_weighted": {A3_FEATURES[k]: float(lr_w.coef_[0, k]) for k in range(len(A3_FEATURES))},
            },
        }
    return {"per_fold": per_fold, "held_g": held_g}


def _gated_off_diag(delta: np.ndarray, vmean: np.ndarray, mask_eval: np.ndarray, g_open: np.ndarray) -> dict[str, Any]:
    off_m = mask_eval & (~g_open)
    on_m = mask_eval & g_open
    if int(off_m.sum()) == 0:
        return {"off_windows": 0, "on_windows": int(on_m.sum()), "note": "never_gated_off"}
    v_off = vmean[off_m]
    return {
        "off_windows": int(off_m.sum()),
        "on_windows": int(on_m.sum()),
        "off_mean_delta_m": float(delta[off_m].mean()),
        "on_mean_delta_m": float(delta[on_m].mean()) if int(on_m.sum()) > 0 else float("nan"),
        "off_slow_le05_pct": float((v_off <= 0.5).mean() * 100.0),
        "off_vmean_q25_q50_q75": [float(x) for x in np.quantile(v_off, [0.25, 0.5, 0.75])],
    }


def run_a3_gate_bounds(bundles: dict[str, dict[str, Any]], folds_run: tuple[str, ...]) -> dict[str, Any]:
    """A3: Gate upper bounds (G0, G1, LOOCV G2-R1/R2) + LogReg AUROC vs CSRS1."""
    out: dict[str, Any] = {"p42": {}, "p43_S_U_A0_within_univ_recording_cv": {}}

    fold_X: dict[str, np.ndarray] = {}
    fold_tracks: dict[str, np.ndarray] = {}
    fold_ns: dict[str, np.ndarray] = {}
    fold_vmean: dict[str, np.ndarray] = {}
    fold_hard: dict[str, np.ndarray] = {}

    for f in folds_run:
        b = bundles[f]
        obs = b["obs"]
        fold_X[f] = np.column_stack([obs[k] for k in A3_FEATURES])
        fold_tracks[f] = b["tracks"]
        fold_ns[f] = obs["ns"]
        fold_vmean[f] = obs["v_mean"]
        fold_hard[f] = obs["hard_yes"]

    # Helper to compute G1 and macro across folds
    for arm in P42_ARMS:
        fold_caches = {f: load_arm_fold_cache("p42", f, arm, include_i3=False) for f in folds_run}
        if len(folds_run) < 2:
            # Pilot mode (only hotel): just compute G0 & G1 on hotel
            f = folds_run[0]
            c = fold_caches[f]
            d = c["mean"]["I1_minFDE"] - c["mean"]["I0_minFDE"]
            out["p42"][arm] = {
                f: {
                    "G0_oracle": _gate_eval_vector(fold_tracks[f], c, fold_ns[f], ~(d < 0.0)),
                    "G1_subgroup": _gate_eval_vector(fold_tracks[f], c, fold_ns[f], fold_hard[f]),
                }
            }
            continue

        loocv = _fit_and_eval_loocv(list(folds_run), fold_X, fold_tracks, fold_caches, fold_ns, fold_vmean)
        per_fold = loocv["per_fold"]
        held_g = loocv["held_g"]
        for f in folds_run:
            held_g["G1"][f] = fold_hard[f]
            per_fold[f]["G1_subgroup"] = _gate_eval_vector(fold_tracks[f], fold_caches[f], fold_ns[f], fold_hard[f])

        macro = {}
        for gk in ("G0", "G1", "G2_R1", "G2_R2"):
            macro_m = {}
            for mk, is_pp in (("minFDE", False), ("minADE", False), ("J_cov", True)):
                entries = []
                for f in folds_run:
                    c = fold_caches[f]
                    g_open = held_g[gk][f]
                    v0_m = c["mean"][f"I0_{mk}"]
                    v1_m = c["mean"][f"I1_{mk}"]
                    vg_m = np.where(g_open, v0_m, v1_m)
                    v0_s = c["seeds"][f"I0_{mk}"]
                    v1_s = c["seeds"][f"I1_{mk}"]
                    vg_s = [np.where(g_open, a0, a1) for a0, a1 in zip(v0_s, v1_s)]
                    entries.append((f, fold_tracks[f], v0_m, vg_m, v0_s, vg_s, fold_ns[f]))
                macro_m[mk] = boot_macro_delta(entries, is_pp=is_pp)
            macro[gk] = macro_m

        g1_gain_m = macro["G1"]["minFDE"]["delta"]
        g2_r1_sv = macro["G2_R1"]["minFDE"]["sv_pct"]
        g2_r1_ci = macro["G2_R1"]["minFDE"]["ci95_sv_pct"]
        g2_r2_sv = macro["G2_R2"]["minFDE"]["sv_pct"]
        g2_r2_ci = macro["G2_R2"]["minFDE"]["ci95_sv_pct"]

        aucs_w = [per_fold[f]["auroc_y_lt_neg001"]["auc_fold_weighted"] for f in folds_run]
        aucs_u = [per_fold[f]["auroc_y_lt_neg001"]["auc_unweighted"] for f in folds_run]
        r1_improved_folds = sum(1 for f in folds_run if per_fold[f]["G2_R1"]["minFDE"]["delta"] < 0.0)
        r2_improved_folds = sum(1 for f in folds_run if per_fold[f]["G2_R2_reg"]["minFDE"]["delta"] < 0.0)

        out["p42"][arm] = {
            "per_fold": per_fold,
            "macro": macro,
            "summary": {
                "auroc_macro_weighted": float(np.mean(aucs_w)),
                "auroc_macro_unweighted": float(np.mean(aucs_u)),
                "G2_R1_over_G1_ratio": float(macro["G2_R1"]["minFDE"]["delta"] / g1_gain_m) if abs(g1_gain_m) > 1e-9 else float("nan"),
                "G2_R2_over_G1_ratio": float(macro["G2_R2"]["minFDE"]["delta"] / g1_gain_m) if abs(g1_gain_m) > 1e-9 else float("nan"),
                "G2_R1_folds_improved": int(r1_improved_folds),
                "G2_R2_folds_improved": int(r2_improved_folds),
                "verdict_R1": verdict_a3(g2_r1_sv, g2_r1_ci[1]),
                "verdict_R2": verdict_a3(g2_r2_sv, g2_r2_ci[1]),
            },
        }

    # P43 A0 on univ: G0, G1 + within-univ 2-recording CV (students001 <-> students003)
    if "univ" in folds_run:
        b_u = bundles["univ"]
        c_u = load_arm_fold_cache("p43_S_U", "univ", P43_A0_ARM, include_i3=False)
        d_u = c_u["mean"]["I1_minFDE"] - c_u["mean"]["I0_minFDE"]
        r0 = _gate_eval_vector(fold_tracks["univ"], c_u, fold_ns["univ"], ~(d_u < 0.0))
        r1 = _gate_eval_vector(fold_tracks["univ"], c_u, fold_ns["univ"], fold_hard["univ"])

        # Slice into 2 recording splits for 2-fold recording CV
        rec_masks = {rn: (b_u["recordings"] == rn) for rn in ("students001", "students003")}
        rec_X = {rn: fold_X["univ"][m] for rn, m in rec_masks.items()}
        rec_tr = {rn: fold_tracks["univ"][m] for rn, m in rec_masks.items()}
        rec_ns = {rn: fold_ns["univ"][m] for rn, m in rec_masks.items()}
        rec_vm = {rn: fold_vmean["univ"][m] for rn, m in rec_masks.items()}
        rec_c = {}
        for rn, m in rec_masks.items():
            rec_c[rn] = {
                "mean": {k: v[m] for k, v in c_u["mean"].items()},
                "seeds": {k: [sv[m] for sv in sl] for k, sl in c_u["seeds"].items()},
            }
        rec_cv = _fit_and_eval_loocv(["students001", "students003"], rec_X, rec_tr, rec_c, rec_ns, rec_vm)
        for rn in ("students001", "students003"):
            rec_cv["per_fold"][rn]["G1_subgroup"] = _gate_eval_vector(rec_tr[rn], rec_c[rn], rec_ns[rn], fold_hard["univ"][rec_masks[rn]])
        out["p43_S_U_A0_within_univ_recording_cv"] = {
            "overall_G0_oracle": r0,
            "overall_G1_subgroup": r1,
            "recording_2fold_cv": rec_cv["per_fold"],
        }
    return out


def main() -> None:
    disable_win_throttling()
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-hotel", action="store_true")
    args = p.parse_args()

    t0 = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    folds_run = ("hotel",) if args.pilot_hotel else FOLDS

    mc_a1_3 = verify_mc_a1_3()
    split_mc_ref = json.loads((P44_OUT / "SPLIT_MC5_MC8.json").read_text(encoding="utf-8"))

    bundles: dict[str, dict[str, Any]] = {}
    a0_report: dict[str, Any] = {"MC_A1_3_cpa_analytic": mc_a1_3, "folds": {}}
    for f in folds_run:
        tf = time.perf_counter()
        b = prepare_fold_bundle(f, split_mc_ref)
        bundles[f] = b
        a0_report["folds"][f] = {
            "MC0_alignment": b["mc0"],
            "MC_A1_1_conflict_match": b["mc_a1_1"],
            "MC_A1_2_split_mc5_mc8": b["mc_a1_2"],
            "I3_cpu_mc_preview": b["mc_i3_preview"],
        }
        print(f"Prepared {f} in {time.perf_counter()-tf:.2f}s (MC0/A1-1/A1-2 PASS)", flush=True)

    (OUT_ROOT / "A0_ALIGN_MC.json").write_text(json.dumps(a0_report, indent=2) + "\n", encoding="utf-8")

    if not args.pilot_hotel:
        save_per_window_features(bundles, OUT_ROOT / "per_window_features.npz")
        print("Saved per_window_features.npz", flush=True)

    t_a2 = time.perf_counter()
    a2_res = run_a2_power(bundles, folds_run)
    if not args.pilot_hotel:
        (OUT_ROOT / "A2_SUBGROUP_POWER.json").write_text(json.dumps(a2_res, indent=2) + "\n", encoding="utf-8")
    print(f"Finished A2 in {time.perf_counter()-t_a2:.2f}s", flush=True)

    t_a1 = time.perf_counter()
    a1_res = run_a1_threat_strata(bundles, folds_run)
    if not args.pilot_hotel:
        (OUT_ROOT / "A1_THREAT_STRATA.json").write_text(json.dumps(a1_res, indent=2) + "\n", encoding="utf-8")
    print(f"Finished A1 in {time.perf_counter()-t_a1:.2f}s", flush=True)

    t_a3 = time.perf_counter()
    a3_res = run_a3_gate_bounds(bundles, folds_run)
    if not args.pilot_hotel:
        (OUT_ROOT / "A3_GATE_BOUNDS.json").write_text(json.dumps(a3_res, indent=2) + "\n", encoding="utf-8")
    else:
        (OUT_ROOT / "PILOT_HOTEL_A1_A3.json").write_text(
            json.dumps({"a0": a0_report, "a1": a1_res, "a2": a2_res, "a3": a3_res}, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"Finished A3 in {time.perf_counter()-t_a3:.2f}s (Total elapsed={time.perf_counter()-t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()

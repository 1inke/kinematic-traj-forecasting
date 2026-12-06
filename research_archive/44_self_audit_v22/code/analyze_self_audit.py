"""Aggregate all 87 cached EXP-SELF-AUDIT tasks into SELF_AUDIT_MC.json, SELF_AUDIT_SUMMARY.json, self_audit_paired.csv, and README.md."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P42_ROOT = ROOT / "EXP_ENC_REF_TOPP_20261203"
OUT_ROOT = ROOT / "EXP_SELF_AUDIT_20261206" / "outputs"
CACHE_DIR = OUT_ROOT / "per_run_cache"
META_DIR = OUT_ROOT / "split_meta"

BOOT_DRAWS = 2000
BOOT_SEED = 20261206
CORE_P42_ARMS = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_free_ste", "R_mirror_prior")
UNIV_EXTRA_ARMS = ("A_mirror_ste", "A_free_prior")
FOLDS_5 = ("eth", "hotel", "univ", "zara01", "zara02")


def _cluster_counts(tracks: np.ndarray, n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    units, inv = np.unique(tracks, return_inverse=True)
    rng = np.random.default_rng(seed)
    sel = rng.integers(len(units), size=(n_boot, len(units)), dtype=np.int32)
    counts = np.zeros((n_boot, len(units)), dtype=np.int32)
    np.add.at(counts, (np.arange(n_boot)[:, None], sel), 1)
    return units, inv, counts


def _sv_from_vectors(i0: np.ndarray, ix: np.ndarray, is_pp: bool) -> float:
    m0 = float(i0.mean())
    mx = float(ix.mean())
    if is_pp:
        return (mx - m0) * 100.0
    return (mx - m0) / max(m0, 1e-12) * 100.0


def _boot_sv_ci(
    tracks: np.ndarray,
    i0_vec: np.ndarray,
    ix_vec: np.ndarray,
    *,
    is_pp: bool,
    boot_seed: int = BOOT_SEED,
) -> tuple[float, list[float]]:
    if len(i0_vec) == 0:
        return float("nan"), [float("nan"), float("nan")]
    _, inv, counts = _cluster_counts(tracks, n_boot=BOOT_DRAWS, seed=boot_seed)
    n_u = counts.shape[1]
    c_i0 = np.bincount(inv, weights=i0_vec, minlength=n_u)
    c_ix = np.bincount(inv, weights=ix_vec, minlength=n_u)
    c_n = np.bincount(inv, minlength=n_u).astype(np.float64)

    tot_n = np.maximum(counts @ c_n, 1.0)
    m0_b = (counts @ c_i0) / tot_n
    mx_b = (counts @ c_ix) / tot_n
    if is_pp:
        sv_b = (mx_b - m0_b) * 100.0
    else:
        sv_b = (mx_b - m0_b) / np.maximum(m0_b, 1e-12) * 100.0
    point = _sv_from_vectors(i0_vec, ix_vec, is_pp=is_pp)
    lo, hi = np.quantile(sv_b, [0.025, 0.975])
    return float(point), [float(lo), float(hi)]


def _group_sv_metrics(
    tracks: np.ndarray,
    vecs_by_seed: list[dict[str, np.ndarray]],  # length S (usually 3), each has I0_*, Ix_*
    mask: np.ndarray,
    intv: str,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    if not np.any(mask):
        return {"windows": 0}
    tr_sub = tracks[mask]
    metrics_spec = (
        ("minFDE", "minFDE", False),
        ("minADE", "minADE", False),
        ("Top1_FDE", "Top1_FDE", False),
        ("J_cov_pp", "J_cov", True),
        ("eff_good_clusters", "eff", False),
    )
    out: dict[str, Any] = {
        "windows": int(mask.sum()),
        "tracks": int(len(np.unique(tr_sub))),
    }
    for out_k, arr_k, is_pp in metrics_spec:
        by_seed_sv = []
        i0_seed_stack = []
        ix_seed_stack = []
        for s_dict in vecs_by_seed:
            v0 = s_dict[f"I0_{arr_k}"][mask].astype(np.float64)
            vx = s_dict[f"{intv}_{arr_k}"][mask].astype(np.float64)
            by_seed_sv.append(_sv_from_vectors(v0, vx, is_pp=is_pp))
            i0_seed_stack.append(v0)
            ix_seed_stack.append(vx)
        # Paired seed-averaged per-target vectors for clustered bootstrap
        v0_mean = np.mean(np.stack(i0_seed_stack, axis=0), axis=0)
        vx_mean = np.mean(np.stack(ix_seed_stack, axis=0), axis=0)
        # Note: mean of per-seed ratios vs ratio of seed-means — report both exact seed mean and clustered CI
        _, ci95 = _boot_sv_ci(tr_sub, v0_mean, vx_mean, is_pp=is_pp, boot_seed=boot_seed)
        seed_mean = float(np.mean(by_seed_sv))
        out[out_k] = {
            "sv_pct": seed_mean,
            "ci95_pct": ci95,
            "by_seed_pct": [float(x) for x in by_seed_sv],
            "base_mean": float(v0_mean.mean()),
            "intv_mean": float(vx_mean.mean()),
        }
    return out


def _macro_5fold_boot(
    fold_data: dict[str, tuple[np.ndarray, list[dict[str, np.ndarray]], np.ndarray]],  # fold -> (tracks, vecs_by_seed, mask)
    intv: str,
) -> dict[str, Any]:
    metrics_spec = (
        ("minFDE", "minFDE", False),
        ("minADE", "minADE", False),
        ("Top1_FDE", "Top1_FDE", False),
        ("J_cov_pp", "J_cov", True),
        ("eff_good_clusters", "eff", False),
    )
    out: dict[str, Any] = {}
    for out_k, arr_k, is_pp in metrics_spec:
        fold_seed_vals = []  # [5, S]
        boot_folds = np.zeros((5, BOOT_DRAWS), dtype=np.float64)
        for fi, f in enumerate(FOLDS_5):
            tracks, vecs_by_seed, mask = fold_data[f]
            tr_sub = tracks[mask]
            s_vals = []
            v0_l, vx_l = [], []
            for s_dict in vecs_by_seed:
                v0 = s_dict[f"I0_{arr_k}"][mask].astype(np.float64)
                vx = s_dict[f"{intv}_{arr_k}"][mask].astype(np.float64)
                s_vals.append(_sv_from_vectors(v0, vx, is_pp=is_pp))
                v0_l.append(v0)
                vx_l.append(vx)
            fold_seed_vals.append(s_vals)
            v0_m = np.mean(np.stack(v0_l, axis=0), axis=0)
            vx_m = np.mean(np.stack(vx_l, axis=0), axis=0)
            _, inv, counts = _cluster_counts(tr_sub, n_boot=BOOT_DRAWS, seed=BOOT_SEED + fi * 131)
            n_u = counts.shape[1]
            c_i0 = np.bincount(inv, weights=v0_m, minlength=n_u)
            c_ix = np.bincount(inv, weights=vx_m, minlength=n_u)
            c_n = np.bincount(inv, minlength=n_u).astype(np.float64)
            tot_n = np.maximum(counts @ c_n, 1.0)
            m0_b = (counts @ c_i0) / tot_n
            mx_b = (counts @ c_ix) / tot_n
            if is_pp:
                boot_folds[fi] = (mx_b - m0_b) * 100.0
            else:
                boot_folds[fi] = (mx_b - m0_b) / np.maximum(m0_b, 1e-12) * 100.0

        arr_fs = np.asarray(fold_seed_vals, dtype=np.float64)  # [5, S]
        by_seed_macro = arr_fs.mean(axis=0)
        macro_mean = float(by_seed_macro.mean())
        macro_boot = boot_folds.mean(axis=0)
        lo, hi = np.quantile(macro_boot, [0.025, 0.975])
        out[out_k] = {
            "sv_pct": macro_mean,
            "ci95_pct": [float(lo), float(hi)],
            "by_seed_pct": [float(x) for x in by_seed_macro.tolist()],
        }
    return out


def preregistered_verdict(macro_i1: dict[str, Any], macro_i2: dict[str, Any]) -> dict[str, Any]:
    """Evaluate pre-registered §4 verdict rules on 5-fold macro minFDE + minADE + >=2/3 seeds."""
    f1 = macro_i1["minFDE"]
    a1 = macro_i1["minADE"]
    f2 = macro_i2["minFDE"]
    a2 = macro_i2["minADE"]

    f1_sv, f1_lo, f1_hi = f1["sv_pct"], f1["ci95_pct"][0], f1["ci95_pct"][1]
    f2_sv, f2_lo, f2_hi = f2["sv_pct"], f2["ci95_pct"][0], f2["ci95_pct"][1]
    a1_sv = a1["sv_pct"]
    a2_sv = a2["sv_pct"]

    s1_pos = sum(1 for x in f1["by_seed_pct"] if x > 0)
    s1_neg = sum(1 for x in f1["by_seed_pct"] if x < 0)
    s2_pos = sum(1 for x in f2["by_seed_pct"] if x > 0)

    i1_ge2 = (f1_sv >= 2.0) and (f1_lo >= 2.0) and (a1_sv > 0.0) and (s1_pos >= 2)
    i2_ge1 = (f2_sv >= 1.0) and (f2_lo >= 1.0) and (a2_sv > 0.0) and (s2_pos >= 2)
    i1_abs_lt1 = (abs(f1_sv) < 1.0) and (max(abs(f1_lo), abs(f1_hi)) < 1.0)
    i2_abs_lt1 = (abs(f2_sv) < 1.0) and (max(abs(f2_lo), abs(f2_hi)) < 1.0)
    i1_le_m1 = (f1_sv <= -1.0) and (f1_hi <= -1.0) and (a1_sv < 0.0) and (s1_neg >= 2)

    if i1_ge2 and i2_ge1:
        code = "A_INTERACTION_USED"
    elif i1_abs_lt1 and i2_abs_lt1:
        code = "B_INTERACTION_BYPASSED"
    elif i1_ge2 and not i2_ge1:
        code = "C_OOD_ARTIFACT_SUSPECTED"
    elif i1_le_m1:
        code = "D_INTERACTION_HARMFUL"
    else:
        code = "INCONCLUSIVE_BETWEEN_THRESHOLDS"

    return {
        "verdict": code,
        "checks": {
            "I1_minFDE_sv_pct": f1_sv,
            "I1_minFDE_ci95": f1["ci95_pct"],
            "I1_minADE_sv_pct": a1_sv,
            "I1_seeds_pos": s1_pos,
            "I1_seeds_neg": s1_neg,
            "I1_clears_ge2pct": i1_ge2,
            "I1_abs_lt1pct": i1_abs_lt1,
            "I1_clears_le_minus1pct": i1_le_m1,
            "I2_minFDE_sv_pct": f2_sv,
            "I2_minFDE_ci95": f2["ci95_pct"],
            "I2_minADE_sv_pct": a2_sv,
            "I2_seeds_pos": s2_pos,
            "I2_clears_ge1pct": i2_ge1,
            "I2_abs_lt1pct": i2_abs_lt1,
        },
    }


def load_er3_comparison() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rel in ("univ_ref_abl/enc_ref_univ_results/E_R3_COUNTERFACTUAL.json", "other4_ref_core/enc_ref_other4_results/E_R3_COUNTERFACTUAL.json"):
        j = json.loads((P42_ROOT / "outputs" / rel).read_text(encoding="utf-8"))
        for fold, fobj in j.items():
            if not isinstance(fobj, dict):
                continue
            out.setdefault(fold, {})
            for ref_name in ("full_tsa_L1",):
                if ref_name in fobj and isinstance(fobj[ref_name], dict):
                    for arm, aobj in fobj[ref_name].items():
                        if isinstance(aobj, dict) and "mean_impact_admitted" in aobj:
                            out[fold][arm] = {
                                "sampled_targets": fobj.get("sampled_targets"),
                                "mean_single_neighbor_impact_admitted_m": float(aobj["mean_impact_admitted"]),
                                "mean_single_neighbor_impact_rejected_m": float(aobj["mean_impact_rejected"]),
                                "auroc_margin_vs_005m": float(aobj["auroc_margin_vs_005m"]),
                            }
    return out


def main() -> None:
    metas_files = sorted(CACHE_DIR.glob("*.json"))
    assert len(metas_files) == 87, f"Expected 87 cached tasks, found {len(metas_files)}"
    task_metas = [json.loads(p.read_text(encoding="utf-8")) for p in metas_files]

    split_meta_cache: dict[str, dict[str, np.ndarray]] = {}
    for p in sorted(META_DIR.glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            split_meta_cache[p.stem] = {k: z[k] for k in z.files}

    split_mc5_8 = json.loads((OUT_ROOT / "SPLIT_MC5_MC8.json").read_text(encoding="utf-8"))

    # 1. Build SELF_AUDIT_MC.json
    mc1_max_rel_ade = max(m["mc1"]["rel_err_minADE"] for m in task_metas)
    mc1_max_rel_fde = max(m["mc1"]["rel_err_minFDE"] for m in task_metas)
    mc1_all_pass = all(m["mc1"]["pass"] for m in task_metas)
    mc3_max_solo = max(m["mc3_solo_max_diff"] for m in task_metas)
    mc2_4_pilots = {m["task_id"]: m["mc2_mc4"] for m in task_metas if m.get("mc2_mc4") is not None}

    mc_doc = {
        "tasks_verified": len(task_metas),
        "MC1_reproduce_RESULT_json": {
            "threshold_rel_err": 1e-5,
            "all_87_pass": mc1_all_pass,
            "max_rel_err_minADE": mc1_max_rel_ade,
            "max_rel_err_minFDE": mc1_max_rel_fde,
        },
        "MC2_MC3_MC4_model_isolation": {
            "pilots": mc2_4_pilots,
            "all_87_mc3_solo_max_diff": mc3_max_solo,
            "all_87_mc3_pass": mc3_max_solo < 1e-6,
        },
        "MC5_to_MC8_by_split": split_mc5_8,
        "per_task_mc1": {m["task_id"]: m["mc1"] for m in task_metas},
    }
    (OUT_ROOT / "SELF_AUDIT_MC.json").write_text(json.dumps(mc_doc, indent=2) + "\n", encoding="utf-8")

    assert mc1_all_pass, "MC1 failed in full run!"
    assert mc3_max_solo < 1e-6, f"MC3 failed in full run: {mc3_max_solo}"

    # 2. Export self_audit_paired.csv and organize groups
    grouped_runs: dict[tuple[str, str, str], list[tuple[dict[str, Any], dict[str, np.ndarray]]]] = {}
    csv_path = OUT_ROOT / "self_audit_paired.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f_csv:
        w = csv.writer(f_csv)
        w.writerow([
            "suite", "fold", "arm", "seed", "recording", "ped_id", "t0", "n_other",
            "has_encounter", "conflict_i2a_lt03", "conflict_i2b_lt03",
            "minADE_I0", "minFDE_I0", "Top1_FDE_I0", "J_cov_I0", "eff_good_I0",
            "minADE_I1", "minFDE_I1", "Top1_FDE_I1", "J_cov_I1", "eff_good_I1",
            "minADE_I2a", "minFDE_I2a", "Top1_FDE_I2a", "J_cov_I2a", "eff_good_I2a",
            "minADE_I2b", "minFDE_I2b", "Top1_FDE_I2b", "J_cov_I2b", "eff_good_I2b",
        ])
        for m in sorted(task_metas, key=lambda x: (x["suite"], x["fold"], x["arm"], x["seed"])):
            tid = m["task_id"]
            with np.load(CACHE_DIR / f"{tid}.npz", allow_pickle=False) as z:
                vecs = {k: z[k] for k in z.files}
            grouped_runs.setdefault((m["suite"], m["fold"], m["arm"]), []).append((m, vecs))

            smeta = split_meta_cache[m["split_key"]]
            recs = smeta["recordings"]
            pids = smeta["ped_ids"]
            t0s = smeta["t0"]
            no = smeta["n_other"]
            henc = smeta["has_encounter"]
            ca = smeta["conflict_i2a"]
            cb = smeta["conflict_i2b"]
            suite_s, fold_s, arm_s, seed_i = m["suite"], m["fold"], m["arm"], int(m["seed"])
            for i in range(len(pids)):
                w.writerow([
                    suite_s, fold_s, arm_s, seed_i, str(recs[i]), int(pids[i]), int(t0s[i]), int(no[i]),
                    int(bool(henc[i])), int(bool(ca[i])), int(bool(cb[i])),
                    f"{float(vecs['I0_minADE'][i]):.6f}", f"{float(vecs['I0_minFDE'][i]):.6f}", f"{float(vecs['I0_Top1_FDE'][i]):.6f}", int(round(float(vecs['I0_J_cov'][i]))), f"{float(vecs['I0_eff'][i]):.3f}",
                    f"{float(vecs['I1_minADE'][i]):.6f}", f"{float(vecs['I1_minFDE'][i]):.6f}", f"{float(vecs['I1_Top1_FDE'][i]):.6f}", int(round(float(vecs['I1_J_cov'][i]))), f"{float(vecs['I1_eff'][i]):.3f}",
                    f"{float(vecs['I2a_minADE'][i]):.6f}", f"{float(vecs['I2a_minFDE'][i]):.6f}", f"{float(vecs['I2a_Top1_FDE'][i]):.6f}", int(round(float(vecs['I2a_J_cov'][i]))), f"{float(vecs['I2a_eff'][i]):.3f}",
                    f"{float(vecs['I2b_minADE'][i]):.6f}", f"{float(vecs['I2b_minFDE'][i]):.6f}", f"{float(vecs['I2b_Top1_FDE'][i]):.6f}", int(round(float(vecs['I2b_J_cov'][i]))), f"{float(vecs['I2b_eff'][i]):.3f}",
                ])

    # 3. Compute detailed group summaries + subgroups + 5-fold macro + verdicts
    group_summaries: dict[str, Any] = {}
    p42_macro_data: dict[str, dict[str, tuple[np.ndarray, list[dict[str, np.ndarray]], np.ndarray]]] = {}

    for (suite, fold, arm), items in sorted(grouped_runs.items()):
        items.sort(key=lambda x: int(x[0]["seed"]))
        vecs_list = [x[1] for x in items]
        smeta = split_meta_cache[items[0][0]["split_key"]]
        tracks = smeta["tracks"]
        recs = smeta["recordings"]
        no = smeta["n_other"]
        henc = smeta["has_encounter"]
        ca = smeta["conflict_i2a"]
        cb = smeta["conflict_i2b"]
        ns_mask = no > 0

        if suite == "p42" and arm in CORE_P42_ARMS and fold in FOLDS_5:
            p42_macro_data.setdefault(arm, {})[fold] = (tracks, vecs_list, ns_mask)

        # Top-10 track contribution share to I0 minFDE error sum (on non-solo targets)
        fde_ns_mean = np.mean([v["I0_minFDE"][ns_mask].astype(np.float64) for v in vecs_list], axis=0)
        tr_ns = tracks[ns_mask]
        u_tr, inv_tr = np.unique(tr_ns, return_inverse=True)
        tr_err_sums = np.bincount(inv_tr, weights=fde_ns_mean, minlength=len(u_tr))
        top10_err_share = float(np.sort(tr_err_sums)[-10:].sum() / max(tr_err_sums.sum(), 1e-12))

        gkey = f"{suite}|{fold}|{arm}"
        rec_entry: dict[str, Any] = {
            "suite": suite,
            "fold": fold,
            "arm": arm,
            "seeds": [int(x[0]["seed"]) for x in items],
            "total_windows": int(len(no)),
            "non_solo_windows": int(ns_mask.sum()),
            "solo_windows": int((~ns_mask).sum()),
            "non_solo_tracks": int(len(u_tr)),
            "top10_track_I0_minFDE_err_share": top10_err_share,
            "interventions": {},
            "subgroups": {},
        }

        for intv in ("I1", "I2a", "I2b"):
            rec_entry["interventions"][intv] = _group_sv_metrics(tracks, vecs_list, ns_mask, intv)

        # Subgroups under I1, I2a, I2b
        sub_defs: list[tuple[str, np.ndarray]] = [
            ("density_1_3", (no >= 1) & (no <= 3)),
            ("density_4_8", (no >= 4) & (no <= 8)),
            ("density_9_16", (no >= 9) & (no <= 16)),
            ("density_gt16", no > 16),
            ("encounter_yes", ns_mask & henc),
            ("encounter_no", ns_mask & (~henc)),
            ("no_conflict_i2a", ns_mask & (~ca)),
            ("no_conflict_i2b", ns_mask & (~cb)),
        ]
        if np.any(~ns_mask):
            sub_defs.append(("solo_0", ~ns_mask))
        uniq_recs = sorted(set(recs.tolist()))
        for rname in uniq_recs:
            sub_defs.append((f"rec_{rname}", ns_mask & (recs == rname)))
        if len(uniq_recs) > 1:
            for rname in uniq_recs:
                sub_defs.append((f"leave_out_{rname}", ns_mask & (recs != rname)))

        for sname, smask in sub_defs:
            rec_entry["subgroups"][sname] = {}
            if sname == "no_conflict_i2a":
                rec_entry["subgroups"][sname]["I2a"] = _group_sv_metrics(tracks, vecs_list, smask, "I2a")
            elif sname == "no_conflict_i2b":
                rec_entry["subgroups"][sname]["I2b"] = _group_sv_metrics(tracks, vecs_list, smask, "I2b")
            else:
                for intv in ("I1", "I2a", "I2b"):
                    rec_entry["subgroups"][sname][intv] = _group_sv_metrics(tracks, vecs_list, smask, intv)

        group_summaries[gkey] = rec_entry

    # 4. Five-fold macro + pre-registered §4 verdicts for 4 Phase 42 core arms
    macro_5fold: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}
    for arm in CORE_P42_ARMS:
        assert set(p42_macro_data[arm].keys()) == set(FOLDS_5), f"Missing folds for {arm}"
        m_i1 = _macro_5fold_boot(p42_macro_data[arm], "I1")
        m_i2a = _macro_5fold_boot(p42_macro_data[arm], "I2a")
        m_i2b = _macro_5fold_boot(p42_macro_data[arm], "I2b")
        # Also encounter vs non-encounter 5-fold macro!
        enc_yes_data = {f: (tr, vl, (split_meta_cache[f]["n_other"] > 0) & split_meta_cache[f]["has_encounter"]) for f, (tr, vl, _) in p42_macro_data[arm].items()}
        enc_no_data = {f: (tr, vl, (split_meta_cache[f]["n_other"] > 0) & (~split_meta_cache[f]["has_encounter"])) for f, (tr, vl, _) in p42_macro_data[arm].items()}
        macro_5fold[arm] = {
            "I1": m_i1,
            "I2a": m_i2a,
            "I2b": m_i2b,
            "encounter_yes_I1": _macro_5fold_boot(enc_yes_data, "I1"),
            "encounter_no_I1": _macro_5fold_boot(enc_no_data, "I1"),
            "encounter_yes_I2a": _macro_5fold_boot(enc_yes_data, "I2a"),
            "encounter_no_I2a": _macro_5fold_boot(enc_no_data, "I2a"),
        }
        verdicts[arm] = {
            "primary_I1_with_I2a": preregistered_verdict(m_i1, m_i2a),
            "control_I1_with_I2b": preregistered_verdict(m_i1, m_i2b),
        }

    # 5. Secondary E-R3 comparison
    er3 = load_er3_comparison()

    summary_doc = {
        "study": "EXP-SELF-AUDIT",
        "total_tasks": len(task_metas),
        "total_checkpoints": 81,
        "boot_draws": BOOT_DRAWS,
        "fivefold_macro_p42_core": macro_5fold,
        "preregistered_verdicts_p42_core": verdicts,
        "groups": group_summaries,
        "secondary_er3_single_neighbor_comparison": er3,
    }
    (OUT_ROOT / "SELF_AUDIT_SUMMARY.json").write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")

    # 6. Write concise, honest README.md (MarkText/Muya compatible)
    lines = [
        "# EXP-SELF-AUDIT: Zero-Training Interaction Dependence Audit (`I0 / I1 / I2a / I2b`)",
        "",
        "## 1. Scope & Manipulation Checks (`MC1–MC8`)",
        "",
        f"- **Audited scope**: 81 checkpoints / 87 evaluation tasks across Phase 42 (66 ckpts: 5 folds × 4 core arms × 3 seeds + `univ` `A_mirror_ste` / `A_free_prior` × 3 seeds) and Phase 43 (15 ckpts: `S_U` 9 ckpts + `S_Z` 6 ckpts evaluated on `zara01/test` and `zara01/val[students]`).",
        f"- **`MC1` (`RESULT.json` exact reproduction, `<1e-5`)**: **{mc1_all_pass}** across all 87 tasks (`max_rel_minADE={mc1_max_rel_ade:.2e}`, `max_rel_minFDE={mc1_max_rel_fde:.2e}`).",
        f"- **`MC2–MC4` (`I1` isolation on pilot checks)**: `msg == w_out(v_self)` (`<1e-5`), `beta_nb == 0`, `h0 / z / s_nb` diffs `<1e-6`, solo (`N-1=0`) `max_diff={mc3_max_solo:.2e}` (`<1e-6`).",
        "- **`MC5–MC8` (`I2a` geometry-matched vs `I2b` cross-recording control)**:",
        "",
        "| Split | I2a exact / tol % | I2a med NN (orig->swap) | I2a KS | I2a diff_rec% | I2a <0.3m% | I2b diff_rec% | I2b med NN diff% | I2b KS | I2b <0.3m% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for skey in ("eth", "hotel", "univ", "zara01", "zara02", "zara01_val_students"):
        a = split_mc5_8[skey]["I2a"]
        b = split_mc5_8[skey]["I2b"]
        lines.append(
            f"| `{skey}` | {a['mc6_exact_pct']:.1f}% / {a['mc6_within_tol_pct']:.1f}% | "
            f"{a['mc7_orig_nn_median_m']:.2f}->{a['mc7_swap_nn_median_m']:.2f} ({a['mc7_nn_median_rel_diff_pct']:.1f}%) | "
            f"{a['mc7_ks_stat']:.3f} | {a['mc8_diff_recording_pct']:.1f}% | {a['conflict_lt_03m_pct']:.2f}% | "
            f"{b['mc8_diff_recording_pct']:.1f}% | {b['mc7_nn_median_rel_diff_pct']:.1f}% | {b['mc7_ks_stat']:.3f} | {b['conflict_lt_03m_pct']:.2f}% |"
        )

    lines += [
        "",
        "## 2. Phase 42 Five-Fold Macro `SV` & Pre-Registered §4 Verdict",
        "",
        "Social Vulnerability `SV = (metric_Ix - metric_I0) / metric_I0 * 100%` (computed on `N-1 >= 1`; `J_cov` reported in `pp`).",
        "",
        "| Arm | I1 minFDE SV [95% CI] | I1 minADE SV | I1 J_cov pp | I2a minFDE SV [95% CI] | I2b minFDE SV [95% CI] | Verdict (I1+I2a) | Verdict (I1+I2b) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for arm in CORE_P42_ARMS:
        m = macro_5fold[arm]
        f1 = m["I1"]["minFDE"]
        a1 = m["I1"]["minADE"]
        j1 = m["I1"]["J_cov_pp"]
        f2a = m["I2a"]["minFDE"]
        f2b = m["I2b"]["minFDE"]
        va = verdicts[arm]["primary_I1_with_I2a"]["verdict"]
        vb = verdicts[arm]["control_I1_with_I2b"]["verdict"]
        lines.append(
            f"| `{arm}` | {f1['sv_pct']:+.2f}% [{f1['ci95_pct'][0]:+.2f}, {f1['ci95_pct'][1]:+.2f}] | "
            f"{a1['sv_pct']:+.2f}% | {j1['sv_pct']:+.2f} | "
            f"{f2a['sv_pct']:+.2f}% [{f2a['ci95_pct'][0]:+.2f}, {f2a['ci95_pct'][1]:+.2f}] | "
            f"{f2b['sv_pct']:+.2f}% [{f2b['ci95_pct'][0]:+.2f}, {f2b['ci95_pct'][1]:+.2f}] | `{va}` | `{vb}` |"
        )

    lines += [
        "",
        "## 3. Encounter vs Non-Encounter Subgroup (`<=1.0m` in future 12 frames, 5-fold macro `minFDE` SV)",
        "",
        "| Arm | Encounter=True I1 SV [CI] | Encounter=False I1 SV [CI] | Encounter=True I2a SV [CI] | Encounter=False I2a SV [CI] |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in CORE_P42_ARMS:
        m = macro_5fold[arm]
        ey1 = m["encounter_yes_I1"]["minFDE"]
        en1 = m["encounter_no_I1"]["minFDE"]
        eya = m["encounter_yes_I2a"]["minFDE"]
        ena = m["encounter_no_I2a"]["minFDE"]
        lines.append(
            f"| `{arm}` | {ey1['sv_pct']:+.2f}% [{ey1['ci95_pct'][0]:+.2f}, {ey1['ci95_pct'][1]:+.2f}] | "
            f"{en1['sv_pct']:+.2f}% [{en1['ci95_pct'][0]:+.2f}, {en1['ci95_pct'][1]:+.2f}] | "
            f"{eya['sv_pct']:+.2f}% [{eya['ci95_pct'][0]:+.2f}, {eya['ci95_pct'][1]:+.2f}] | "
            f"{ena['sv_pct']:+.2f}% [{ena['ci95_pct'][0]:+.2f}, {ena['ci95_pct'][1]:+.2f}] |"
        )

    lines += [
        "",
        "## 4. Per-Fold (`Phase 42`) & Phase 43 (`S_U`, `S_Z`) `minFDE` SV Breakdown",
        "",
        "| Suite / Split | Arm | I0 minFDE | I1 minFDE SV [CI] | I2a minFDE SV [CI] | I2b minFDE SV [CI] | Encounter Yes/No I1 SV |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for gkey, g in sorted(group_summaries.items()):
        iv1 = g["interventions"]["I1"]["minFDE"]
        iv2a = g["interventions"]["I2a"]["minFDE"]
        iv2b = g["interventions"]["I2b"]["minFDE"]
        ey = g["subgroups"]["encounter_yes"]["I1"].get("minFDE", {})
        en = g["subgroups"]["encounter_no"]["I1"].get("minFDE", {})
        ey_s = f"{ey['sv_pct']:+.2f}%" if ey else "n/a"
        en_s = f"{en['sv_pct']:+.2f}%" if en else "n/a"
        lines.append(
            f"| `{g['suite']}/{g['fold']}` | `{g['arm']}` | {iv1['base_mean']:.4f} | "
            f"{iv1['sv_pct']:+.2f}% [{iv1['ci95_pct'][0]:+.2f}, {iv1['ci95_pct'][1]:+.2f}] | "
            f"{iv2a['sv_pct']:+.2f}% [{iv2a['ci95_pct'][0]:+.2f}, {iv2a['ci95_pct'][1]:+.2f}] | "
            f"{iv2b['sv_pct']:+.2f}% [{iv2b['ci95_pct'][0]:+.2f}, {iv2b['ci95_pct'][1]:+.2f}] | "
            f"{ey_s} / {en_s} |"
        )

    (OUT_ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"ANALYSIS_COMPLETE groups={len(group_summaries)} csv_rows={sum(g['total_windows'] * len(g['seeds']) for g in group_summaries.values())}", flush=True)


if __name__ == "__main__":
    main()

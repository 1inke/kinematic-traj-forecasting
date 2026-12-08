"""Summarise EXP-WHERE training experiments (E1 information ceiling, E2b data volume, E3 loss factors).

Usage:
  python -I analyze_where_train.py --repo <repo>/research_archive --runs <runs_root> --out WHERE_TRAIN_SUMMARY.json \
      [--strata univ=<dir>/E5_WINDOWS.npz --strata zara02=<dir>/E5_WINDOWS.npz ...] [--ref48-runs <phase48 runs root with METRICS.npz>]

Run folders (each with RESULT.json and METRICS.npz, as written by train_eval_where.py):
  <runs>/E1/{fold}_{E1_SELF|E1_BASE|E1_CV|E1_GT}_s{seed}
  <runs>/E2b/zara02sub_{R_ART|S_D0|S_D1}_s{seed}          (trained with --fold zara02 --subsample-targets 9874)
  <runs>/E3/{fold}_E3_{L_anc|F1_sl1|F2_ade|F3_anneal|F4_cls|L_v2b}_s{seed}
Conventions: seeds are averaged per window first; gain_pct(a over b) = (mean b - mean a) / mean b * 100 (positive: a is
better); 95% CI from 2000 cluster-bootstrap draws over tracks (recording|ped_id), seed 20261207.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
B, RNG_SEED = 2000, 20261207
METRICS = ("minFDE", "Top1_FDE")


def load_arm(run_dir_fmt: str, seeds=SEEDS) -> dict | None:
    """Seed-averaged per-window metrics for one arm; windows aligned by window_keys (intersection over seeds)."""
    per = []
    for s in seeds:
        f = Path(run_dir_fmt.format(seed=s)) / "METRICS.npz"
        if f.is_file():
            z = np.load(f, allow_pickle=False)
            per.append({k: z[k] for k in ("window_keys", "tracks", "recordings", *METRICS)})
    if not per:
        return None
    common = set(per[0]["window_keys"].tolist())
    for p in per[1:]:
        common &= set(p["window_keys"].tolist())
    keys = np.array(sorted(common))
    out = {"window_keys": keys, "n_seeds": len(per)}
    for p in per:
        p["_idx"] = {k: n for n, k in enumerate(p["window_keys"].tolist())}
    first = per[0]
    idx0 = np.array([first["_idx"][k] for k in keys], dtype=np.int64)
    out["tracks"], out["recordings"] = first["tracks"][idx0], first["recordings"][idx0]
    for m in METRICS:
        out[m] = np.mean([p[m][np.array([p["_idx"][k] for k in keys], dtype=np.int64)] for p in per], axis=0)
    return out


def align(a: dict, b: dict) -> tuple[dict, dict]:
    common = np.array(sorted(set(a["window_keys"].tolist()) & set(b["window_keys"].tolist())))
    def sub(d):
        ix = {k: n for n, k in enumerate(d["window_keys"].tolist())}
        sel = np.array([ix[k] for k in common], dtype=np.int64)
        return {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(d["window_keys"]) else v) for k, v in d.items()}
    return sub(a), sub(b)


def gain(a: np.ndarray, b: np.ndarray, tracks: np.ndarray, recs: np.ndarray) -> dict:
    """gain_pct of a over b with track-cluster bootstrap, top-10-track share and leave-one-recording-out."""
    uc, inv = np.unique(tracks, return_inverse=True)
    sa, sb = np.bincount(inv, a), np.bincount(inv, b)
    rng = np.random.default_rng(RNG_SEED)
    draws = np.empty(B)
    for n in range(B):
        w = np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc))
        draws[n] = ((w * sb).sum() - (w * sa).sum()) / max((w * sb).sum(), 1e-12) * 100
    pt = (b.sum() - a.sum()) / max(b.sum(), 1e-12) * 100
    diff_tr = sb - sa
    tot = np.abs(diff_tr).sum()
    top10 = float(np.sort(np.abs(diff_tr))[::-1][:10].sum() / tot) if tot > 0 else None
    loro = {}
    for r in np.unique(recs):
        k = recs != r
        if k.sum() >= 50:
            loro[str(r)] = float((b[k].sum() - a[k].sum()) / max(b[k].sum(), 1e-12) * 100)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"gain_pct": float(pt), "ci": [float(lo), float(hi)], "n_windows": int(len(a)), "n_tracks": int(len(uc)),
            "top10_track_share_abs": top10, "leave_one_recording_out": loro}


def strata_masks(strata_file: Path | None, keys: np.ndarray) -> dict:
    masks = {"all": np.ones(len(keys), bool)}
    if strata_file is None or not strata_file.is_file():
        return masks
    z = np.load(strata_file, allow_pickle=False)
    ix = {k: n for n, k in enumerate(z["keys"].tolist())}
    sel = np.array([ix.get(k, -1) for k in keys.tolist()])
    ok = sel >= 0
    def col(name):
        v = np.zeros(len(keys), dtype=z[f"strata_{name}"].dtype)
        v[ok] = z[f"strata_{name}"][sel[ok]]
        return v
    d_obs, threat, group = col("d_obs"), col("threat").astype(bool), col("group").astype(bool)
    masks.update({"close_lt1m": ok & (d_obs < 1.0), "threat": ok & threat, "group": ok & group, "nongroup": ok & ~group,
                  "isolated_ge4m_nothreat": ok & (d_obs >= 4.0) & ~threat})
    masks["_matched_share"] = float(ok.mean())
    return masks


def contrast_table(arms: dict, pairs, strata_file) -> dict:
    res = {}
    for a_name, b_name in pairs:
        if arms.get(a_name) is None or arms.get(b_name) is None:
            continue
        a, b = align(arms[a_name], arms[b_name])
        masks = strata_masks(strata_file, a["window_keys"])
        for sname, msk in masks.items():
            if sname.startswith("_") or msk.sum() < 50:
                continue
            for m in METRICS:
                res[f"{a_name}_over_{b_name}|{m}|{sname}"] = gain(a[m][msk], b[m][msk], a["tracks"][msk], a["recordings"][msk])
        res[f"{a_name}_over_{b_name}|strata_matched_share"] = masks.get("_matched_share")
    return res


def result_mean(path_fmt: str, key: str = "minFDE", seeds=SEEDS) -> tuple[float | None, list]:
    vals = []
    for s in seeds:
        f = Path(path_fmt.format(seed=s))
        if f.is_file():
            vals.append(json.loads(f.read_text())["test_summary"][key])
    return (float(np.mean(vals)) if vals else None), vals


def rel(a, b):
    return None if a is None or b is None else (a - b) / b * 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True, help="<repo>/research_archive")
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--strata", action="append", default=[], help="fold=path/to/E5_WINDOWS.npz")
    ap.add_argument("--ref48-runs", type=Path, default=None, help="Phase 48 run folders with METRICS.npz (for E2b CIs)")
    args = ap.parse_args()
    strata = {kv.split("=", 1)[0]: Path(kv.split("=", 1)[1]) for kv in args.strata}
    r47 = str(args.repo / "47_n2_paid_gate_v22s/results/stage2_runs/{fold}_{arm}_s{{seed}}/RESULT.json")
    r48 = str(args.repo / "48_demo_fair_v22s/results/runs/{fold}_{arm}_s{{seed}}/RESULT.json")
    summ: dict = {"E1": {}, "E2b": {}, "E3": {}, "MC": {}}

    # ---------------- E1 information ceiling ----------------
    for fold in sorted({p.name.split("_E1_")[0] for p in (args.runs / "E1").glob("*_E1_*")} if (args.runs / "E1").is_dir() else []):
        arms = {a: load_arm(str(args.runs / "E1" / f"{fold}_{a}_s{{seed}}")) for a in ("E1_SELF", "E1_BASE", "E1_CV", "E1_GT")}
        summ["E1"][fold] = contrast_table(arms, [("E1_BASE", "E1_SELF"), ("E1_CV", "E1_BASE"), ("E1_GT", "E1_BASE"),
                                                 ("E1_GT", "E1_CV"), ("E1_CV", "E1_SELF")], strata.get(fold))
        base_m, base_v = result_mean(str(args.runs / "E1" / f"{fold}_E1_BASE_s{{seed}}" / "RESULT.json"))
        ref_m, ref_v = result_mean(r48.format(fold=fold, arm="R_ART"))
        summ["MC"][f"MC-E1a_{fold}_E1_BASE_vs_P48_R_ART_rel_pct"] = {"E1_BASE": base_v, "R_ART": ref_v, "rel_pct": rel(base_m, ref_m),
                                                                    "pass_abs_le_2pct": None if rel(base_m, ref_m) is None else abs(rel(base_m, ref_m)) <= 2.0}
        for arm in ("E1_CV", "E1_GT"):
            rows = []
            for s in SEEDS:
                f = args.runs / "E1" / f"{fold}_{arm}_s{s}" / "RESULT.json"
                if f.is_file():
                    r = json.loads(f.read_text())
                    if r.get("e1_feat_zero_summary"):
                        rows.append(rel(r["e1_feat_zero_summary"]["minFDE"], r["test_summary"]["minFDE"]))
            summ["MC"][f"MC-E1b_{fold}_{arm}_feature_zero_minFDE_rel_pct"] = rows

    # ---------------- E2b data volume ----------------
    if (args.runs / "E2b").is_dir():
        arms = {a: load_arm(str(args.runs / "E2b" / f"zara02sub_{a}_s{{seed}}")) for a in ("R_ART", "S_D0", "S_D1")}
        summ["E2b"]["subsampled"] = contrast_table(arms, [("S_D1", "R_ART"), ("S_D0", "R_ART"), ("S_D1", "S_D0")], strata.get("zara02"))
        if args.ref48_runs is not None:
            full = {a: load_arm(str(args.ref48_runs / f"zara02_{a}_s{{seed}}")) for a in ("R_ART", "S_D0", "S_D1")}
            summ["E2b"]["full_reference_with_ci"] = contrast_table(full, [("S_D1", "R_ART"), ("S_D0", "R_ART"), ("S_D1", "S_D0")], strata.get("zara02"))
        means = {}
        for a in ("R_ART", "S_D0", "S_D1"):
            sub_m, sub_v = result_mean(str(args.runs / "E2b" / f"zara02sub_{a}_s{{seed}}" / "RESULT.json"))
            full_m, full_v = result_mean(r48.format(fold="zara02", arm=a))
            means[a] = {"sub": sub_m, "full": full_m, "sub_seeds": sub_v, "full_seeds": full_v}
        summ["E2b"]["means_minFDE"] = means
        tt = []
        for a in ("R_ART", "S_D0", "S_D1"):
            for s in SEEDS:
                f = args.runs / "E2b" / f"zara02sub_{a}_s{s}" / "RESULT.json"
                if f.is_file():
                    tt.append(json.loads(f.read_text())["train_targets"])
        summ["MC"]["MC-E2b_train_targets"] = {"values": tt, "pass_in_9874_10874": bool(tt) and all(9874 <= t <= 10874 for t in tt)}

    # ---------------- E3 loss factors ----------------
    if (args.runs / "E3").is_dir():
        for fold in sorted({p.name.split("_E3_")[0] for p in (args.runs / "E3").glob("*_E3_*")}):
            names = ("L_anc", "F1_sl1", "F2_ade", "F3_anneal", "F4_cls", "L_v2b")
            arms = {n: load_arm(str(args.runs / "E3" / f"{fold}_E3_{n}_s{{seed}}")) for n in names}
            summ["E3"][fold] = contrast_table(arms, [(n, "L_anc") for n in names[1:]], strata.get(fold))
            m = {n: result_mean(str(args.runs / "E3" / f"{fold}_E3_{n}_s{{seed}}" / "RESULT.json"))[0] for n in names}
            total = None if m["L_anc"] is None or m["L_v2b"] is None else m["L_anc"] - m["L_v2b"]
            summ["E3"][fold]["attribution_share_of_total_gap"] = {
                n: (None if total in (None, 0) or m[n] is None else (m["L_anc"] - m[n]) / total) for n in names[1:5]}
            summ["E3"][fold]["means_minFDE"] = m
            v2b_ref, v2b_ref_v = result_mean(r48.format(fold=fold, arm="R_ART"))
            anc_ref, anc_ref_v = result_mean(r47.format(fold=fold, arm="B0_A0"))
            summ["MC"][f"MC-E3a_{fold}_L_v2b_vs_P48_R_ART_rel_pct"] = {"rel_pct": rel(m["L_v2b"], v2b_ref), "ref_seeds": v2b_ref_v,
                                                                     "pass_abs_le_2pct": None if rel(m["L_v2b"], v2b_ref) is None else abs(rel(m["L_v2b"], v2b_ref)) <= 2.0}
            med = float(np.median(anc_ref_v)) if anc_ref_v else None
            summ["MC"][f"MC-E3b_{fold}_L_anc_vs_P47_B0_A0_rel_pct"] = {"rel_pct_mean": rel(m["L_anc"], anc_ref), "rel_pct_median": rel(m["L_anc"], med),
                                                                     "ref_seeds": anc_ref_v,
                                                                     "pass_abs_le_3pct_median": None if rel(m["L_anc"], med) is None else abs(rel(m["L_anc"], med)) <= 3.0}

    args.out.write_text(json.dumps(summ, indent=2, default=float) + "\n")
    print(json.dumps(summ["MC"], indent=1, default=float))


if __name__ == "__main__":
    main()

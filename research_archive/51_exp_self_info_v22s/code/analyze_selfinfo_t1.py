"""EXP-SELF-INFO T1 analysis: does history older than the last displacement help, judged by retraining (intervention)?

Usage:
  python -I analyze_selfinfo_t1.py --runs <out>/runs --repo <repo>/research_archive --out SELFINFO_T1_SUMMARY.json

Run folders: <runs>/{fold}_{arm}_s{seed} with RESULT.json, METRICS.npz, DUMP.json (train_eval_selfinfo.py).
Conventions: per window, seeds are averaged first; gain_pct(a over b) = (mean b - mean a) / mean b * 100 (positive: a
better); per-fold 95% CI from track-cluster bootstrap (tracks = recording|ped_id); macro CI from bootstrapping every
fold independently in the same draw; seed pairs: 9 (seed_a, seed_b) combinations of the two arms.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import selfinfo_lib as S

METRICS = ("minFDE", "Top1_FDE", "minADE")
CONTRASTS = (  # (a, b, role)
    ("T1_SELF_K8", "T1_SELF_K2", "PRIMARY: older self history (8 vs 2 frames), no neighbours"),
    ("T1_SELF_K8", "T1_SELF_K4", "secondary: frames 1-4 given frames 5-8"),
    ("T1_SELF_K4", "T1_SELF_K2", "secondary: frames 5-6 given frames 7-8"),
    ("T1_BASE_K8", "T1_BASE_K2", "secondary: older history with neighbours"),
    ("T1_BASE_K8", "T1_SELF_K8", "context: neighbour value at 8 frames"),
    ("T1_BASE_K2", "T1_SELF_K2", "context: neighbour value at 2 frames"),
)


def run_dir(runs: Path, fold: str, arm: str, seed: int) -> Path:
    return runs / f"{fold}_{arm}_s{seed}"


def load_seed(runs: Path, fold: str, arm: str, seed: int) -> dict | None:
    d = run_dir(runs, fold, arm, seed)
    if not (d / "METRICS.npz").is_file():
        return None
    z = np.load(d / "METRICS.npz", allow_pickle=False)
    order = np.argsort(z["window_keys"])
    out = {k: z[k][order] for k in ("window_keys", "tracks", "recordings", *METRICS)}
    out["result"] = json.loads((d / "RESULT.json").read_text())
    dj = d / "DUMP.json"
    out["dump"] = json.loads(dj.read_text()) if dj.is_file() else None
    return out


def load_arm(runs: Path, fold: str, arm: str) -> dict[int, dict]:
    return {s: r for s in S.SEEDS if (r := load_seed(runs, fold, arm, s)) is not None}


def fold_contrast(A: dict[int, dict], Bm: dict[int, dict], metric: str, rng_seed: int) -> dict | None:
    if not A or not Bm:
        return None
    ref = next(iter(A.values()))
    keys = ref["window_keys"]
    for d in list(A.values()) + list(Bm.values()):
        if not np.array_equal(d["window_keys"], keys):
            raise RuntimeError("window keys differ between runs of one fold (MC-T1c)")
    a = np.mean([d[metric] for d in A.values()], axis=0)
    b = np.mean([d[metric] for d in Bm.values()], axis=0)
    tracks, recs = ref["tracks"], ref["recordings"]
    g = (b.mean() - a.mean()) / b.mean() * 100.0
    uniq, inv = np.unique(tracks, return_inverse=True)
    sa, sb = np.bincount(inv, weights=a), np.bincount(inv, weights=b)
    cnt = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(rng_seed)
    u = len(uniq)
    draws = np.empty(S.BOOT_B)
    for i in range(S.BOOT_B):
        idx = rng.integers(0, u, size=u)
        mb, ma = sb[idx].sum() / cnt[idx].sum(), sa[idx].sum() / cnt[idx].sum()
        draws[i] = (mb - ma) / mb * 100.0
    diff = np.abs(sb - sa)
    loro = {}
    for r in np.unique(recs):
        m = recs != r
        if m.sum() and len(np.unique(recs)) > 1:
            loro[str(r)] = float((b[m].mean() - a[m].mean()) / b[m].mean() * 100.0)
    pairs = [float((Bm[sb_][metric].mean() - A[sa_][metric].mean()) / Bm[sb_][metric].mean() * 100.0)
             for sa_ in A for sb_ in Bm]
    return {
        "gain_pct": float(g), "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "mean_a": float(a.mean()), "mean_b": float(b.mean()), "n_windows": int(len(a)), "n_tracks": int(u),
        "top10_track_share_abs": float(np.sort(diff)[::-1][:10].sum() / diff.sum()) if diff.sum() > 0 else 0.0,
        "leave_one_recording_out": loro, "seed_pair_gains": pairs,
        "seed_pairs_a_better": int(sum(x > 0 for x in pairs)), "n_seed_pairs": len(pairs),
        "_boot_means": (sa, sb, cnt, u),
    }


def macro_contrast(per_fold: dict[str, dict], A_all: dict, B_all: dict, metric: str, folds) -> dict | None:
    fs = [f for f in folds if per_fold.get(f) is not None]
    if len(fs) != len(folds):
        return None
    ma = np.mean([per_fold[f]["mean_a"] for f in fs])
    mb = np.mean([per_fold[f]["mean_b"] for f in fs])
    rng = np.random.default_rng(S.BOOT_SEED + 7)
    draws = np.empty(S.BOOT_B)
    for i in range(S.BOOT_B):
        xa, xb = [], []
        for f in fs:
            sa, sb, cnt, u = per_fold[f]["_boot_means"]
            idx = rng.integers(0, u, size=u)
            c = cnt[idx].sum()
            xa.append(sa[idx].sum() / c)
            xb.append(sb[idx].sum() / c)
        draws[i] = (np.mean(xb) - np.mean(xa)) / np.mean(xb) * 100.0
    pairs = []
    for sa_ in S.SEEDS:
        for sb_ in S.SEEDS:
            if all(sa_ in A_all[f] and sb_ in B_all[f] for f in fs):
                xa = np.mean([A_all[f][sa_][metric].mean() for f in fs])
                xb = np.mean([B_all[f][sb_][metric].mean() for f in fs])
                pairs.append(float((xb - xa) / xb * 100.0))
    same_sign = sum(1 for f in fs if np.sign(per_fold[f]["gain_pct"]) == np.sign((mb - ma)))
    return {"gain_pct": float((mb - ma) / mb * 100.0),
            "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "folds": list(fs), "folds_same_sign_as_macro": int(same_sign),
            "seed_pair_gains": pairs, "seed_pairs_a_better": int(sum(x > 0 for x in pairs)), "n_seed_pairs": len(pairs)}


def classify_t1(mac: dict | None) -> str:
    if mac is None:
        return "INCOMPLETE"
    g, (lo, hi) = mac["gain_pct"], mac["ci"]
    if (g >= S.T1_INFORMATIVE_GAIN_PCT and lo > 0 and mac["folds_same_sign_as_macro"] >= S.T1_MIN_FOLDS_SAME_SIGN
            and mac["seed_pairs_a_better"] >= S.T1_MIN_SEED_PAIRS):
        return "INFORMATIVE"
    if abs(g) < S.T1_NULL_ABS_PCT and lo > -S.T1_NULL_CI_PCT and hi < S.T1_NULL_CI_PCT:
        return "NULL"
    if (g <= -S.T1_INFORMATIVE_GAIN_PCT and hi < 0 and mac["folds_same_sign_as_macro"] >= S.T1_MIN_FOLDS_SAME_SIGN
            and mac["n_seed_pairs"] - mac["seed_pairs_a_better"] >= S.T1_MIN_SEED_PAIRS):
        return "HARMFUL"
    return "PARTIAL"


def ref_mean(path_fmt: str, key: str = "minFDE") -> float | None:
    vals = []
    for s in S.SEEDS:
        f = Path(path_fmt.format(seed=s))
        if f.is_file():
            vals.append(json.loads(f.read_text())["test_summary"][key])
    return float(np.mean(vals)) if len(vals) == len(S.SEEDS) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=None, help="<repo>/research_archive, for MC-T1b reference results")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    data = {arm: {f: load_arm(args.runs, f, arm) for f in S.FOLDS} for arm in S.T1_ALL}
    summary: dict = {"thresholds": {k: getattr(S, k) for k in dir(S) if k.startswith(("T1_", "MC_")) and k.isupper()
                                    and isinstance(getattr(S, k), (int, float))},
                     "n_runs": {a: {f: len(v) for f, v in d.items()} for a, d in data.items()}}

    # ---- manipulation checks
    mc = {"T1a_truncation_invariance": {}, "T1b_pipeline": {}, "T1c_same_windows": {}, "T1d_parameters": {}}
    for arm in S.T1_ALL:
        for f in S.FOLDS:
            for s, r in data[arm][f].items():
                d = r["dump"]
                if d is not None:
                    mc["T1a_truncation_invariance"][f"{f}_{arm}_s{s}"] = bool(d["test"]["mc_t1a_pass"] and d["val"]["mc_t1a_pass"])
                mc["T1d_parameters"].setdefault(arm, set()).add(int(r["result"]["parameters"]))
    mc["T1d_parameters"] = {a: sorted(v) for a, v in mc["T1d_parameters"].items()}
    k8 = mc["T1d_parameters"].get("T1_SELF_K8", [None])[0]
    # every arm: one parameter count, = K8 count minus the (8-k) x d_model positional-encoding rows
    mc["T1d_pass"] = bool(k8 is not None and all(
        len(v) == 1 and v[0] == k8 - (S.FULL_OBS - S.parse_t1_arm(a)[1]) * 64 for a, v in mc["T1d_parameters"].items()))
    for f in S.FOLDS:
        tt = {a: sorted({int(r["result"]["test_targets"]) for r in data[a][f].values()}) for a in S.T1_ALL if data[a][f]}
        mc["T1c_same_windows"][f] = {"test_targets": tt, "pass": len({tuple(v) for v in tt.values()}) <= 1
                                     and all(len(v) == 1 for v in tt.values())}
    if args.repo is not None:
        for f in S.FOLDS:
            row = {}
            r48 = ref_mean(str(args.repo / "48_demo_fair_v22s" / "results" / "runs" / f"{f}_R_ART_s{{seed}}" / "RESULT.json"))
            r49 = ref_mean(str(args.repo / "49_exp_where_v22s" / "results" / "runs" / "E1" / f"{f}_E1_SELF_s{{seed}}" / "RESULT.json"))
            for arm, ref, name in (("T1_BASE_K8", r48, "P48_R_ART"), ("T1_SELF_K8", r49, "P49_E1_SELF")):
                cur = np.mean([r["result"]["test_summary"]["minFDE"] for r in data[arm][f].values()]) if len(data[arm][f]) == 3 else None
                if ref is not None and cur is not None:
                    rel = (cur - ref) / ref * 100.0
                    row[f"{arm}_vs_{name}"] = {"rel_pct": float(rel), "pass": bool(abs(rel) <= S.MC_PIPE_TOL_PCT)}
            mc["T1b_pipeline"][f] = row
    summary["manipulation_checks"] = mc

    # ---- contrasts
    res: dict = {}
    for a, b, role in CONTRASTS:
        for metric in ("minFDE", "Top1_FDE"):
            per_fold = {}
            for i, f in enumerate(S.FOLDS):
                per_fold[f] = fold_contrast(data[a][f], data[b][f], metric, S.BOOT_SEED + i)
            mac4 = macro_contrast(per_fold, data[a], data[b], metric, S.PRIMARY_FOLDS)
            mac5 = macro_contrast(per_fold, data[a], data[b], metric, S.FOLDS)
            clean = {f: ({k: v for k, v in c.items() if not k.startswith("_")} if c else None) for f, c in per_fold.items()}
            res[f"{a}_over_{b}|{metric}"] = {"role": role, "per_fold": clean, "macro_primary4": mac4, "macro_all5": mac5,
                                            "decision_primary4": classify_t1(mac4) if metric == "minFDE" else None}
    summary["contrasts"] = res
    prim = res["T1_SELF_K8_over_T1_SELF_K2|minFDE"]
    summary["T1_decision"] = {
        "rule": (f"INFORMATIVE if macro(4 primary folds) gain >= {S.T1_INFORMATIVE_GAIN_PCT}% with CI lower > 0, >= "
                 f"{S.T1_MIN_FOLDS_SAME_SIGN}/4 folds same sign and >= {S.T1_MIN_SEED_PAIRS}/9 seed pairs; NULL if |gain| < "
                 f"{S.T1_NULL_ABS_PCT}% and CI inside +-{S.T1_NULL_CI_PCT}%; otherwise PARTIAL"),
        "primary_contrast": "T1_SELF_K8_over_T1_SELF_K2|minFDE",
        "decision": prim["decision_primary4"],
        "macro_primary4": prim["macro_primary4"],
        "eth_sensitivity": prim["per_fold"].get("eth"),
    }
    args.out.write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    m = prim["macro_primary4"]
    print(f"T1 decision: {prim['decision_primary4']}  (SELF K8 over K2, 4-fold macro minFDE "
          f"{m['gain_pct']:+.2f}% CI [{m['ci'][0]:+.2f}, {m['ci'][1]:+.2f}], seed pairs {m['seed_pairs_a_better']}/{m['n_seed_pairs']})"
          if m else f"T1 decision: {prim['decision_primary4']}")


if __name__ == "__main__":
    main()

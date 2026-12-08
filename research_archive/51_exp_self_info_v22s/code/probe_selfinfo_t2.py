"""EXP-SELF-INFO T2 analysis: how much future information is in raw self history vs in the trained encoder output?

Usage:
  python -I probe_selfinfo_t2.py --runs <out>/runs --out SELFINFO_T2_SUMMARY.json [--t1 SELFINFO_T1_SUMMARY.json]
         [--folds hotel,univ,zara01,zara02,eth] [--quick]

Inputs: <runs>/{fold}_{arm}_s{seed}/EMB_test.npz and EMB_val.npz from train_eval_selfinfo.py for
T1_SELF_K8, T1_SELF_K2 and (optional) T1_BASE_K8.

Protocol P-A (primary): 5-fold cross-fitting on the TEST windows of each fold, folds grouped by track, the same folds
for every feature set; every probe is trained on 4/5 of the test tracks and scored on the remaining 1/5.
Protocol P-B (secondary): probe trained on the VALIDATION windows (training-domain scenes the model never fitted),
scored on all test windows.
Feature sets: R2 / R4 / R8 = raw self history of the last 2 / 4 / 8 frames (selfinfo_lib.raw_features);
E_SELF8, E_SELF2, E_BASE8 = encoder output of the corresponding T1 model (one per training seed); "+R8" = concatenation.
rel_pct(a over b) = (MSE_b - MSE_a) / MSE_b * 100, positive: a predicts better. CI: track-cluster bootstrap.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import selfinfo_lib as S


def load_emb(runs: Path, fold: str, arm: str, seed: int, split: str) -> dict | None:
    f = runs / f"{fold}_{arm}_s{seed}" / f"EMB_{split}.npz"
    if not f.is_file():
        return None
    z = np.load(f, allow_pickle=False)
    order = np.argsort(z["keys"])
    return {k: z[k][order] for k in z.files}


def base_arrays(d: dict) -> dict:
    R, fast = S.canonical_frame_np(d["past"])
    feats = {f"R{k}": S.raw_features(d["past"], R, k) for k in (2, 4, 8)}
    return {"keys": d["keys"], "tracks": d["tracks"], "R": R, "fast": fast, "feats": feats,
            "targets": S.probe_targets(d["past"], d["future"], R)}


def analyze_fold(test: dict, emb_test: dict[str, list[np.ndarray]], val: dict | None = None,
                 emb_val: dict[str, list[np.ndarray]] | None = None, quick: bool = False, log=print) -> dict:
    """test/val: outputs of base_arrays. emb_*: {'E_SELF8': [E_seed42, E_seed43, E_seed44], ...} aligned to keys."""
    tracks = test["tracks"]
    Y = test["targets"]
    out: dict = {"n_windows": int(len(tracks)), "n_tracks": int(len(np.unique(tracks))),
                 "fast_fraction": float(test["fast"].mean()), "P_A": {}, "P_B": {}}
    kinds = ("mlp",) if quick else ("mlp", "ridge")
    for tgt in S.TARGETS:
        y = Y[tgt]
        for kind in kinds:
            if tgt != S.PRIMARY_TARGET and kind != "mlp":
                continue
            t0 = time.perf_counter()
            se: dict[str, object] = {"mean": S.crossfit_se(None, y, tracks, "mean")}
            for name in ("R2", "R4", "R8"):
                se[name] = S.crossfit_se(test["feats"][name], y, tracks, kind)
            e_names = [n for n in emb_test if tgt == S.PRIMARY_TARGET or n == "E_SELF8"]
            for name in e_names:
                se[name] = [S.crossfit_se(E, y, tracks, kind) for E in emb_test[name]]
                if name in ("E_SELF8", "E_BASE8"):
                    se[name + "+R8"] = [S.crossfit_se(np.concatenate((E, test["feats"]["R8"]), axis=1), y, tracks, kind)
                                        for E in emb_test[name]]
            res = {"skill_pct": {}, "contrasts": {}}
            for n, v in se.items():
                if n != "mean":
                    vv = np.mean(v, axis=0) if isinstance(v, list) else v
                    res["skill_pct"][n] = S.skill_pct(vv, se["mean"])
            pairs = [("R8", "R2", "H2b: older raw history beyond velocity"), ("R4", "R2", "frames 5-6 beyond velocity"),
                     ("R8", "R4", "frames 1-4 beyond frames 5-8")]
            if "E_SELF8" in se:
                pairs += [("E_SELF8+R8", "E_SELF8", "H2a: information in raw history missing from E (incremental)"),
                          ("R8", "E_SELF8", "raw history vs encoder output (direct)")]
            if "E_SELF2" in se:
                pairs += [("E_SELF2", "R2", "MC-T2b leak check: E of a 2-frame model vs its own raw input")]
            if "E_BASE8" in se:
                pairs += [("E_BASE8+R8", "E_BASE8", "H2a with neighbours (incremental)")]
            for a, b, role in pairs:
                va, vb = se[a], se[b]
                row = {"role": role}
                ma = np.mean(va, axis=0) if isinstance(va, list) else va
                mb = np.mean(vb, axis=0) if isinstance(vb, list) else vb
                row.update(S.paired_rel(ma, mb, tracks))
                if isinstance(va, list) or isinstance(vb, list):
                    n = len(va) if isinstance(va, list) else len(vb)
                    row["per_seed"] = [S.paired_rel(va[i] if isinstance(va, list) else va,
                                                    vb[i] if isinstance(vb, list) else vb, tracks, B=500)
                                       for i in range(n)]
                res["contrasts"][f"{a}_over_{b}"] = row
            out["P_A"][f"{tgt}|{kind}"] = res
            log(f"    P-A {tgt}|{kind}: " + ", ".join(f"{k} {v['rel_pct']:+.2f}%" for k, v in res["contrasts"].items())
                + f"  ({time.perf_counter() - t0:.0f}s)")
    if not quick:  # MC-T2c: probe noise of the primary raw contrast under 3 different outer splits
        y = Y[S.PRIMARY_TARGET]
        rels = []
        for sp in (S.SPLIT_SEED + 11, S.SPLIT_SEED + 22, S.SPLIT_SEED + 33):
            r8 = S.crossfit_se(test["feats"]["R8"], y, tracks, "mlp", split_seed=sp)
            r2 = S.crossfit_se(test["feats"]["R2"], y, tracks, "mlp", split_seed=sp)
            rels.append(S.paired_rel(r8, r2, tracks, B=1)["rel_pct"])
        out["MC_T2c_split_noise"] = {"R8_over_R2_rel_pct_by_split": rels, "sd": float(np.std(rels, ddof=1))}
    if val is not None:  # protocol P-B, primary target, MLP
        y_tr, y_te = val["targets"][S.PRIMARY_TARGET], Y[S.PRIMARY_TARGET]
        se = {"mean": S.fit_on_predict_se(None, y_tr, val["tracks"], None, y_te, "mean")}
        for name in ("R2", "R8"):
            se[name] = S.fit_on_predict_se(val["feats"][name], y_tr, val["tracks"], test["feats"][name], y_te, "mlp")
        if emb_val and "E_SELF8" in emb_val:
            se["E_SELF8"] = [S.fit_on_predict_se(Ev, y_tr, val["tracks"], Et, y_te, "mlp")
                             for Ev, Et in zip(emb_val["E_SELF8"], emb_test["E_SELF8"])]
            se["E_SELF8+R8"] = [S.fit_on_predict_se(np.concatenate((Ev, val["feats"]["R8"]), 1), y_tr, val["tracks"],
                                                    np.concatenate((Et, test["feats"]["R8"]), 1), y_te, "mlp")
                                for Ev, Et in zip(emb_val["E_SELF8"], emb_test["E_SELF8"])]
        res = {"n_val_windows": int(len(y_tr)), "skill_pct": {}, "contrasts": {}}
        for n, v in se.items():
            if n != "mean":
                res["skill_pct"][n] = S.skill_pct(np.mean(v, axis=0) if isinstance(v, list) else v, se["mean"])
        for a, b in (("R8", "R2"), ("E_SELF8+R8", "E_SELF8"), ("R8", "E_SELF8")):
            if a in se and b in se:
                ma = np.mean(se[a], axis=0) if isinstance(se[a], list) else se[a]
                mb = np.mean(se[b], axis=0) if isinstance(se[b], list) else se[b]
                res["contrasts"][f"{a}_over_{b}"] = S.paired_rel(ma, mb, tracks)
        out["P_B"][f"{S.PRIMARY_TARGET}|mlp"] = res
        log("    P-B: " + ", ".join(f"{k} {v['rel_pct']:+.2f}%" for k, v in res["contrasts"].items()))
    return out


def decide(fold_res: dict[str, dict]) -> dict:
    key = f"{S.PRIMARY_TARGET}|mlp"
    get = lambda f, c: fold_res[f]["P_A"][key]["contrasts"].get(c) if f in fold_res else None
    dec = {}
    h2b = {f: get(f, "R8_over_R2") for f in S.PRIMARY_FOLDS if get(f, "R8_over_R2")}
    dec["T2a_raw_history_beyond_velocity"] = {"decision": S.classify_t2(h2b), "per_fold": {f: [v["rel_pct"], v["ci"]] for f, v in h2b.items()}}
    h2a = {f: get(f, "E_SELF8+R8_over_E_SELF8") for f in S.PRIMARY_FOLDS if get(f, "E_SELF8+R8_over_E_SELF8")}
    if h2a:
        overall = S.classify_t2(h2a)
        per_seed_cls = []
        for i in range(len(next(iter(h2a.values()))["per_seed"])):
            per_seed_cls.append(S.classify_t2({f: v["per_seed"][i] for f, v in h2a.items()}))
        n_inf = sum(c == "INFORMATIVE" for c in per_seed_cls)
        final = "INFORMATIVE" if overall == "INFORMATIVE" and n_inf >= S.T2_MIN_SEEDS else ("NULL" if overall == "NULL" else "PARTIAL")
        dec["T2b_encoder_loses_self_information"] = {"decision": final, "seed_averaged": overall, "per_seed": per_seed_cls,
                                                     "per_fold": {f: [v["rel_pct"], v["ci"]] for f, v in h2a.items()}}
    leak = {f: get(f, "E_SELF2_over_R2") for f in S.PRIMARY_FOLDS if get(f, "E_SELF2_over_R2")}
    if leak:
        dec["MC_T2b_leak_check"] = {"pass": all(v["rel_pct"] <= S.MC_PROBE_LEAK_PCT for v in leak.values()),
                                    "per_fold": {f: v["rel_pct"] for f, v in leak.items()}}
    return dec


INTERPRET = {
    ("NULL", "NULL"): "Older self history carries little beyond velocity, and the model behaves accordingly: the "
                      "individual encoder is not where accuracy is lost.",
    ("NULL", "INFORMATIVE"): "Raw older history does carry information, but training with it does not help: the "
                             "model fails to use it (encoder or training).",
    ("INFORMATIVE", "INFORMATIVE"): "Older history carries information and the model uses part of it; check T2b for "
                                    "how much stays unused.",
    ("INFORMATIVE", "NULL"): "Training with older history helps although raw probes see no extra conditional-mean "
                             "information: the gain is in distribution shape / denoising, not in the mean.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--t1", type=Path, default=None)
    ap.add_argument("--folds", default=",".join(S.PRIMARY_FOLDS + ("eth",)))
    ap.add_argument("--quick", action="store_true", help="MLP only, no split-noise check (smoke tests)")
    args = ap.parse_args()
    summary: dict = {"folds": {}, "mc_t2a_frame": {}}
    for fold in [f for f in args.folds.split(",") if f]:
        print(f"[T2] {fold}", flush=True)
        ref = None
        emb_t: dict[str, list] = {}
        emb_v: dict[str, list] = {}
        val_arr = None
        for arm, name in (("T1_SELF_K8", "E_SELF8"), ("T1_SELF_K2", "E_SELF2"), ("T1_BASE_K8", "E_BASE8")):
            for s in S.SEEDS:
                dt = load_emb(args.runs, fold, arm, s, "test")
                if dt is None:
                    continue
                if ref is None:
                    ref = dt
                elif not np.array_equal(dt["keys"], ref["keys"]):
                    raise RuntimeError(f"{fold}: test window keys differ between runs")
                emb_t.setdefault(name, []).append(dt["E"].astype(np.float64))
                if arm == "T1_SELF_K8":
                    Rn, fast = S.canonical_frame_np(dt["past"])
                    d = np.abs(Rn - dt["R"]).reshape(len(Rn), -1).max(axis=1)
                    summary["mc_t2a_frame"][f"{fold}_s{s}"] = {
                        "max_abs_diff_fast": float(d[fast].max()) if fast.any() else 0.0,
                        "slow_fraction": float(1 - fast.mean()),
                        "pass": bool((d[fast].max() if fast.any() else 0.0) <= S.MC_FRAME_TOL)}
                    dv = load_emb(args.runs, fold, arm, s, "val")
                    if dv is not None:
                        if val_arr is None:
                            val_arr = base_arrays(dv)
                        emb_v.setdefault(name, []).append(dv["E"].astype(np.float64))
        if ref is None:
            print(f"    no EMB files for {fold}; skipped")
            continue
        summary["folds"][fold] = analyze_fold(base_arrays(ref), emb_t, val_arr, emb_v or None, quick=args.quick)
    summary["decisions"] = decide(summary["folds"])
    if args.t1 is not None and args.t1.is_file():
        t1 = json.loads(args.t1.read_text())["T1_decision"]["decision"]
        t2 = summary["decisions"]["T2a_raw_history_beyond_velocity"]["decision"]
        summary["combined"] = {"T1": t1, "T2a": t2, "T2b": summary["decisions"].get("T2b_encoder_loses_self_information", {}).get("decision"),
                               "reading": INTERPRET.get((t1, t2), "PARTIAL on at least one side: report effect sizes, no single reading.")}
    args.out.write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps(summary["decisions"], indent=1, default=float))


if __name__ == "__main__":
    main()

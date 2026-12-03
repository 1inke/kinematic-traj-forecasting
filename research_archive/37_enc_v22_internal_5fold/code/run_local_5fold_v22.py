"""Local RTX 5070 5-fold runner for Encoder v2.2."""
from __future__ import annotations

import argparse
from collections import deque
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from arms_v22 import FIVEFOLD_ARMS
from metrics_v21 import paired_gain_stats

SEEDS = (42, 43, 44)
FOLDS_ALL = ("univ", "eth", "hotel", "zara01", "zara02")


def run_single(args, fold: str, arm: str, seed: int, rdir: Path) -> None:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    script = Path(__file__).with_name("train_eval_v22.py")
    cmd = [
        sys.executable, "-u", str(script),
        "--data", str(args.data),
        "--out", str(rdir),
        "--fold", fold,
        "--arm", arm,
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
    ]
    subprocess.run(cmd, env=env, check=True)


def summarize_fold(fold: str, arms: tuple[str, ...], runs_dir: Path) -> dict:
    # Also include legacy M1_v22_p09 on disk if all 3 seeds exist (e.g. univ)
    eval_arms = list(arms)
    if "M1_v22_p09" not in eval_arms and all((runs_dir / f"{fold}_M1_v22_p09_s{s}" / "RESULT.json").is_file() for s in SEEDS):
        eval_arms.append("M1_v22_p09")

    arrays: dict[str, list[dict[str, np.ndarray]]] = {}
    results: dict[str, list[dict]] = {}
    ref_keys = ref_tracks = ref_recs = ref_fast = ref_hard = ref_crowded = None

    for arm in eval_arms:
        arrays[arm] = []
        results[arm] = []
        for seed in SEEDS:
            rdir = runs_dir / f"{fold}_{arm}_s{seed}"
            res = json.loads((rdir / "RESULT.json").read_bytes())
            mpath = rdir / "METRICS.npz"
            assert res["status"] == "PASS" and sha256(mpath.read_bytes()).hexdigest() == res["metrics_sha256"], rdir
            with np.load(mpath, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            if ref_keys is None:
                ref_keys = d["window_keys"]
                ref_tracks = d["tracks"]
                ref_recs = d["recordings"]
                ref_fast = d["fast"]
                ref_hard = d["hard"]
                ref_crowded = d["crowded"]
            else:
                np.testing.assert_array_equal(ref_keys, d["window_keys"])
            results[arm].append(res)
            arrays[arm].append(d)

    arm_means = {}
    for arm in eval_arms:
        r5s = [r["test_summary"]["dense_audit_recall_top5"] for r in results[arm] if r["test_summary"]["dense_audit_recall_top5"] is not None]
        ep40_gp = [r["history"][-1]["grad_norm_pruned"] for r in results[arm]]
        ep40_gs = [r["history"][-1]["grad_norm_selected"] for r in results[arm]]
        ep40_anc = [r["history"][-1]["anc"] for r in results[arm]]
        row = {
            "parameters": results[arm][0]["parameters"],
            "dense_audit_recall_top5": float(np.mean(r5s)) if r5s else None,
            "mean_k_star": float(np.mean([r["test_summary"]["mean_k_star"] for r in results[arm]])),
            "zero_nb_rate": float(np.mean([r["test_summary"]["zero_nb_rate"] for r in results[arm]])),
            "mean_pi_self": float(np.mean([r["test_summary"]["mean_pi_self"] for r in results[arm]])),
            "ep40_grad_pruned": float(np.mean(ep40_gp)),
            "ep40_grad_selected": float(np.mean(ep40_gs)),
            "ep40_anc": float(np.mean(ep40_anc)),
        }
        for k in ("minADE", "minFDE", "Top1_ADE", "Top1_FDE", "J_cov", "J_cont", "eff_good_clusters", "brier_minFDE", "acc_p95", "jerk_p95"):
            vals = [float(d[k].mean()) for d in arrays[arm]]
            row[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "by_seed": vals}
        res_l, lost_l = [], []
        for da, db in zip(arrays[arm], arrays["full_elite_L1"]):
            ga, gb = da["J_cov"] > 0.5, db["J_cov"] > 0.5
            res_l.append(float((~gb & ga).mean()))
            lost_l.append(float((gb & ~ga).mean()))
        row["net_rescue_jcov_vs_full"] = {
            "rescue_mean": float(np.mean(res_l)),
            "lost_mean": float(np.mean(lost_l)),
            "net_pp": float(100.0 * (np.mean(res_l) - np.mean(lost_l))),
        }
        arm_means[arm] = row

    comparisons = {}
    cand_pairs = [
        ("M1_clean_vs_full", "M1_v22_clean_p09", "full_elite_L1"),
        ("M1_clean_vs_M0", "M1_v22_clean_p09", "M0_elite_L1_p09"),
        ("M1_clean_vs_noste", "M1_v22_clean_p09", "M1_v22_noste_p09"),
        ("M1_noste_vs_full", "M1_v22_noste_p09", "full_elite_L1"),
        ("M1_sp_vs_clean", "M1_v22_p09", "M1_v22_clean_p09"),
        ("M1_sp_vs_full", "M1_v22_p09", "full_elite_L1"),
    ]
    for cname, arm_a, arm_b in cand_pairs:
        if arm_a in arrays and arm_b in arrays:
            comparisons[cname] = {
                "minFDE": paired_gain_stats([d["minFDE"] for d in arrays[arm_a]], [d["minFDE"] for d in arrays[arm_b]], ref_tracks, ref_recs),
                "Top1_FDE": paired_gain_stats([d["Top1_FDE"] for d in arrays[arm_a]], [d["Top1_FDE"] for d in arrays[arm_b]], ref_tracks, ref_recs),
                "J_cov_pp": paired_gain_stats([d["J_cov"] for d in arrays[arm_a]], [d["J_cov"] for d in arrays[arm_b]], ref_tracks, ref_recs, higher_is_better=True),
                "hard_minFDE": paired_gain_stats([d["minFDE"] for d in arrays[arm_a]], [d["minFDE"] for d in arrays[arm_b]], ref_tracks, ref_recs, mask=ref_hard),
            }

    return {
        "fold": fold,
        "windows": int(len(ref_keys)),
        "tracks": int(len(np.unique(ref_tracks))),
        "crowded_windows": int(ref_crowded.sum()),
        "arm_means": arm_means,
        "comparisons": comparisons,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datasets/eth_ucy/labels")
    p.add_argument("--out", default="outputs")
    p.add_argument("--folds", default="univ,eth,hotel,zara01,zara02")
    p.add_argument("--arms", default=",".join(FIVEFOLD_ARMS))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs_dir = out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    folds = [f.strip() for f in args.folds.split(",") if f.strip()]
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    t0 = time.monotonic()

    fold_summaries = {}
    for fold in folds:
        jobs = deque(
            (fold, arm, seed)
            for arm in arms
            for seed in SEEDS
            if not (runs_dir / f"{fold}_{arm}_s{seed}" / "RESULT.json").is_file()
        )
        print(f"FOLD_START fold={fold} pending={len(jobs)} workers={args.workers}", flush=True)
        if jobs:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = [ex.submit(run_single, args, f, a, s, runs_dir / f"{f}_{a}_s{s}") for f, a, s in jobs]
                for fut in futs:
                    fut.result()
        fs = summarize_fold(fold, arms, runs_dir)
        fold_summaries[fold] = fs
        (out / f"{fold}_SUMMARY.json").write_text(json.dumps(fs, indent=2) + "\n", encoding="utf-8", newline="\n")
        if "M1_v22_clean_p09" in fs["arm_means"]:
            m1 = fs["arm_means"]["M1_v22_clean_p09"]
            cf = fs["comparisons"]["M1_clean_vs_full"]
            cn = fs["comparisons"]["M1_clean_vs_noste"]
            print(
                f"FOLD_DONE fold={fold} M1_clean k*={m1['mean_k_star']:.2f} z0={m1['zero_nb_rate']*100:.1f}% "
                f"gp={m1['ep40_grad_pruned']:.2e} anc={m1['ep40_anc']:.3f} rec5={m1['dense_audit_recall_top5']} | "
                f"vs_full minFDE={cf['minFDE']['gain_pct']:+.2f}% J_cov={cf['J_cov_pp']['gain_pct']:+.2f}pp Top1={cf['Top1_FDE']['gain_pct']:+.2f}% | "
                f"vs_noste minFDE={cn['minFDE']['gain_pct']:+.2f}% J_cov={cn['J_cov_pp']['gain_pct']:+.2f}pp",
                flush=True,
            )

    # Load any previously summarized folds for 5-fold macro if all 5 exist
    all_summaries = dict(fold_summaries)
    for f in FOLDS_ALL:
        p_sum = out / f"{f}_SUMMARY.json"
        if f not in all_summaries and p_sum.is_file():
            all_summaries[f] = json.loads(p_sum.read_bytes())

    macro = {}
    if all(f in all_summaries for f in FOLDS_ALL):
        for arm in arms:
            if all(arm in all_summaries[f]["arm_means"] for f in FOLDS_ALL):
                macro[arm] = {
                    m: float(np.mean([all_summaries[f]["arm_means"][arm][m]["mean"] for f in FOLDS_ALL]))
                    for m in ("minADE", "minFDE", "Top1_FDE", "J_cov", "J_cont", "eff_good_clusters", "brier_minFDE")
                }
                macro[arm]["mean_k_star"] = float(np.mean([all_summaries[f]["arm_means"][arm]["mean_k_star"] for f in FOLDS_ALL]))
                macro[arm]["zero_nb_rate"] = float(np.mean([all_summaries[f]["arm_means"][arm]["zero_nb_rate"] for f in FOLDS_ALL]))

    report = {
        "status": "COMPLETE",
        "elapsed_sec": float(time.monotonic() - t0),
        "folds": folds,
        "fold_summaries": all_summaries,
        "fivefold_macro": macro,
    }
    (out / "FIVEFOLD_SUMMARY.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "STATUS.json").write_text(
        json.dumps({"status": "COMPLETE", "folds": folds, "elapsed_sec": report["elapsed_sec"]}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"V22_SUITE_COMPLETE elapsed={report['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

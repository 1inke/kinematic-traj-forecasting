"""Dual-T4 parallel batch scheduler & summary analyzer for EXP-ANC-SUP (26 runs)."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

from arms_anc_sup import REF_SEED, SEEDS, SU_ARMS, SZ_ARMS
from metrics_v21 import paired_gain_stats


def _run_job_cli(
    args,
    gpu: str,
    setting: str,
    fold: str,
    arm: str,
    seed: int,
    out_dir: Path,
    ref_top5_path: Path | None = None,
    extract_ref_out: Path | None = None,
) -> None:
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    script = Path(__file__).with_name("train_eval_anc_sup.py")
    cmd = [
        sys.executable, "-u", str(script),
        "--data", str(args.data),
        "--out", str(out_dir),
        "--setting", setting,
        "--fold", fold,
        "--arm", arm,
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
    ]
    if ref_top5_path is not None:
        cmd.extend(["--ref-top5", str(ref_top5_path)])
    if extract_ref_out is not None:
        cmd.extend(["--extract-ref-out", str(extract_ref_out)])
    if getattr(args, "max_train_scenes", 0):
        cmd.extend(["--max-train-scenes", str(args.max_train_scenes)])
    if getattr(args, "max_val_scenes", 0):
        cmd.extend(["--max-val-scenes", str(args.max_val_scenes)])
    if getattr(args, "max_test_scenes", 0):
        cmd.extend(["--max-test-scenes", str(args.max_test_scenes)])
    subprocess.run(cmd, env=env, check=True)


def _load_arm_arrays(
    runs_dir: Path,
    setting: str,
    arm: str,
    seeds: tuple[int, ...] = SEEDS,
    val_dense: bool = False,
) -> tuple[list[dict], list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]] | None:
    res_l, traj_l, rec_l = [], [], []
    m_name = "METRICS_val_dense.npz" if val_dense else "METRICS.npz"
    r_name = "RECALL_val_dense.npz" if val_dense else "RECALL_METRICS.npz"
    m_key = "val_metrics_sha256" if val_dense else "metrics_sha256"
    r_key = "val_recall_sha256" if val_dense else "recall_sha256"
    for s in seeds:
        rdir = runs_dir / f"{setting}_{arm}_s{s}"
        rp = rdir / "RESULT.json"
        if not rp.is_file():
            return None
        res = json.loads(rp.read_bytes())
        mp, recp = rdir / m_name, rdir / r_name
        if not mp.is_file() or not recp.is_file():
            return None
        assert res["status"] == "PASS", rdir
        assert sha256(mp.read_bytes()).hexdigest() == res[m_key], mp
        assert sha256(recp.read_bytes()).hexdigest() == res[r_key], recp
        with np.load(mp, allow_pickle=False) as z:
            traj_l.append({k: z[k] for k in z.files})
        with np.load(recp, allow_pickle=False) as z:
            rec_l.append({k: z[k] for k in z.files})
        res_l.append(res)
    return res_l, traj_l, rec_l


def _summarize_arm(
    res_l: list[dict],
    traj_l: list[dict[str, np.ndarray]],
    rec_l: list[dict[str, np.ndarray]],
    summary_field: str = "test_summary",
) -> dict[str, Any]:
    ref_rec = rec_l[0]
    dense = ref_rec["dense"]
    row: dict[str, Any] = {
        "arm": res_l[0]["arm"],
        "alias": res_l[0]["alias"],
        "seeds": [int(r["seed"]) for r in res_l],
        "parameters": int(res_l[0]["parameters"]),
        "trainable_parameters": int(res_l[0]["trainable_parameters"]),
        "windows": int(len(ref_rec["window_keys"])),
        "dense_windows": int(dense.sum()),
        "ep1_step0_traj": [r["ep1_step0_detail"]["traj"] for r in res_l if r.get("ep1_step0_detail")],
    }
    for scope_name, mask in (
        ("overall", None),
        ("dense", dense),
        ("le_16", ref_rec["stratum_le16"]),
        ("17_to_32", ref_rec["stratum_17_32"]),
        ("gt_32", ref_rec["stratum_gt32"]),
    ):
        blk: dict[str, Any] = {}
        if mask is not None and not mask.any():
            blk["windows"] = 0
            row[scope_name] = blk
            continue
        blk["windows"] = int(len(ref_rec["window_keys"])) if mask is None else int(mask.sum())
        for mk in ("minADE", "minFDE", "J_cov", "Top1_FDE", "eff_good_clusters", "jerk_p95"):
            vals = [float(t[mk].mean()) if mask is None else float(t[mk][mask].mean()) for t in traj_l]
            blk[mk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "by_seed": vals}
        row[scope_name] = blk

    # Stage-1 recall + MC metrics
    rec_summary: dict[str, Any] = {}
    for k_val, k_v in (
        ("E1_recall", "e1_valid"),
        ("E2b_recall", "e2b_valid"),
        ("E2b_stage2_recall", "e2b_valid"),
        ("E2c_recall", "e2c_valid"),
        ("E2c_stage2_recall", "e2c_valid"),
        ("MC5_near_recall", "mc5_valid"),
    ):
        arr_key = k_val.lower()
        if arr_key == "mc5_near_recall":
            arr_key = "mc5_near_recall"
        v_mask = ref_rec[k_v]
        if v_mask.any():
            vals = [float(r[arr_key][v_mask].mean()) for r in rec_l]
            rec_summary[k_val] = {
                "valid_windows": int(v_mask.sum()),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "by_seed": vals,
            }
        else:
            rec_summary[k_val] = {"valid_windows": 0, "mean": None}

    mc1_vals = [float(r["mc1_disp_m"].mean()) for r in rec_l]
    mc4_vals = [float(r["mc4_pool_size"].mean()) for r in rec_l]
    mc4_dense_vals = [float(r["mc4_pool_size"][dense].mean()) for r in rec_l] if dense.any() else []
    row["recall_and_mc"] = {
        **rec_summary,
        "MC1_disp_m": {"mean": float(np.mean(mc1_vals)), "by_seed": mc1_vals},
        "MC4_pool_size_all": {"mean": float(np.mean(mc4_vals)), "by_seed": mc4_vals},
        "MC4_pool_size_dense": {"mean": float(np.mean(mc4_dense_vals)) if mc4_dense_vals else None, "by_seed": mc4_dense_vals},
        "mean_k_star": float(np.mean([r[summary_field]["mean_k_star"] for r in res_l])),
        "nonsolo_zero_nb_rate": float(np.mean([r[summary_field]["nonsolo_zero_nb_rate"] for r in res_l])),
    }
    return row


def _compare_pair(
    a_traj: list[dict[str, np.ndarray]],
    a_rec: list[dict[str, np.ndarray]],
    b_traj: list[dict[str, np.ndarray]],
    b_rec: list[dict[str, np.ndarray]],
    mask_override: np.ndarray | None = None,
) -> dict[str, Any]:
    ref_keys = a_rec[0]["window_keys"]
    for d in a_traj + b_traj + a_rec + b_rec:
        np.testing.assert_array_equal(ref_keys, d["window_keys"])
    rt, rr = a_rec[0]["tracks"], a_rec[0]["recordings"]
    dense = a_rec[0]["dense"] if mask_override is None else (a_rec[0]["dense"] & mask_override)
    overall = np.ones(len(ref_keys), dtype=bool) if mask_override is None else mask_override

    out: dict[str, Any] = {}
    # Stage-1 recall comparisons on identical dense valid masks
    for name, val_key, metric_key in (
        ("E1_recall_pp", "e1_valid", "e1_recall"),
        ("E2b_recall_pp", "e2b_valid", "e2b_recall"),
        ("E2b_stage2_pp", "e2b_valid", "e2b_stage2_recall"),
        ("E2c_recall_pp", "e2c_valid", "e2c_recall"),
        ("E2c_stage2_pp", "e2c_valid", "e2c_stage2_recall"),
        ("MC5_near_pp", "mc5_valid", "mc5_near_recall"),
    ):
        m = a_rec[0][val_key] & overall
        np.testing.assert_array_equal(a_rec[0][val_key], b_rec[0][val_key])
        out[name] = paired_gain_stats(
            [r[metric_key] for r in a_rec],
            [r[metric_key] for r in b_rec],
            rt, rr, mask=m, higher_is_better=True,
        )

    for scope, sm in (("dense", dense), ("overall", overall)):
        out[f"{scope}_minADE"] = paired_gain_stats([t["minADE"] for t in a_traj], [t["minADE"] for t in b_traj], rt, rr, mask=sm)
        out[f"{scope}_minFDE"] = paired_gain_stats([t["minFDE"] for t in a_traj], [t["minFDE"] for t in b_traj], rt, rr, mask=sm)
        out[f"{scope}_J_cov_pp"] = paired_gain_stats([t["J_cov"] for t in a_traj], [t["J_cov"] for t in b_traj], rt, rr, mask=sm, higher_is_better=True)
        out[f"{scope}_Top1_FDE"] = paired_gain_stats([t["Top1_FDE"] for t in a_traj], [t["Top1_FDE"] for t in b_traj], rt, rr, mask=sm)
    return out


def _top10_track_concentration(rec_arr: dict[str, np.ndarray]) -> dict[str, Any]:
    dense = rec_arr["dense"]
    tracks = rec_arr["tracks"][dense]
    cnt = Counter(tracks.tolist())
    top10 = cnt.most_common(10)
    total = int(dense.sum())
    return {
        "dense_windows": total,
        "dense_tracks": len(cnt),
        "top10_windows": sum(v for _, v in top10),
        "top10_share": float(sum(v for _, v in top10) / max(total, 1)),
        "top10_tracks": [{"track": k, "windows": v} for k, v in top10],
    }


def _compute_verdict(su_comps: dict, su_arms: dict) -> dict[str, Any]:
    if "A3_vs_A0" not in su_comps or "A3_vs_A2" not in su_comps:
        return {"verdict": "INCOMPLETE"}
    c_a0 = su_comps["A3_vs_A0"]
    c_a2 = su_comps["A3_vs_A2"]

    def _recall_ok(c: dict) -> bool:
        b = c["E2b_recall_pp"]
        cc = c["E2c_recall_pp"]
        return (
            b["gain_pct"] >= 1.0 and b["ci95_pct"][0] > 0.0
            and cc["gain_pct"] >= 1.0 and cc["ci95_pct"][0] > 0.0
        )

    def _harmful(c: dict) -> bool:
        for k in ("dense_minADE", "dense_minFDE", "overall_minADE", "overall_minFDE"):
            if c[k]["gain_pct"] < -1.0:
                return True
        return False

    mc5_a0 = c_a0["MC5_near_pp"]["gain_pct"]
    mc5_ok = mc5_a0 >= -2.0
    harmful = _harmful(c_a0) or _harmful(c_a2) or (not mc5_ok)
    rec_pass = _recall_ok(c_a0) and _recall_ok(c_a2)

    acc_improved = (
        c_a0["dense_minFDE"]["ci95_pct"][0] > 0.0 or c_a0["dense_J_cov_pp"]["ci95_pct"][0] > 0.0
    ) and (
        c_a2["dense_minFDE"]["ci95_pct"][0] > 0.0 or c_a2["dense_J_cov_pp"]["ci95_pct"][0] > 0.0
    )

    if harmful:
        verdict = "HARMFUL"
    elif rec_pass and acc_improved:
        verdict = "EFFECTIVE"
    elif rec_pass:
        verdict = "PARTIALLY_EFFECTIVE"
    else:
        verdict = "INEFFECTIVE"

    return {
        "verdict": verdict,
        "recall_pass_vs_A0": _recall_ok(c_a0),
        "recall_pass_vs_A2": _recall_ok(c_a2),
        "mc5_near_pp_vs_A0": float(mc5_a0),
        "mc5_ok_ge_minus2pp": bool(mc5_ok),
        "accuracy_degraded_gt_1pct": bool(_harmful(c_a0) or _harmful(c_a2)),
        "accuracy_improved": bool(acc_improved),
        "a3_mc1_disp_m": su_arms.get("M1_v22s_gtanc_p09", {}).get("recall_and_mc", {}).get("MC1_disp_m", {}).get("mean"),
    }


def build_summary(out_dir: Path, elapsed_sec: float, remaining_pending: int) -> dict[str, Any]:
    runs_dir = out_dir / "runs"

    # S_U summary
    su_loaded = {}
    su_arms = {}
    for arm in SU_ARMS:
        loaded = _load_arm_arrays(runs_dir, "S_U", arm, SEEDS, val_dense=False)
        if loaded:
            su_loaded[arm] = loaded
            su_arms[arm] = _summarize_arm(*loaded, summary_field="test_summary")

    pair_defs = [
        ("A3_vs_A0", "M1_v22s_gtanc_p09", "M1_v22s_fixanc_M16"),
        ("A3_vs_A2", "M1_v22s_gtanc_p09", "M1_v22s_L1_p09"),
        ("A2_vs_A0", "M1_v22s_L1_p09", "M1_v22s_fixanc_M16"),
        ("A3_vs_R1", "M1_v22s_gtanc_p09", "M1_v22s_knn_M16"),
        ("A3_vs_R2", "M1_v22s_gtanc_p09", "full_tsa_L1"),
    ]
    su_comps = {}
    su_rec_sens = {}
    for cname, a_name, b_name in pair_defs:
        if a_name in su_loaded and b_name in su_loaded:
            su_comps[cname] = _compare_pair(
                su_loaded[a_name][1], su_loaded[a_name][2],
                su_loaded[b_name][1], su_loaded[b_name][2],
            )
            recs = su_loaded[a_name][2][0]["recordings"]
            su_rec_sens[cname] = {
                rec_name: _compare_pair(
                    su_loaded[a_name][1], su_loaded[a_name][2],
                    su_loaded[b_name][1], su_loaded[b_name][2],
                    mask_override=(recs == rec_name),
                )
                for rec_name in ("students001", "students003")
                if (recs == rec_name).any()
            }

    su_conc = (
        _top10_track_concentration(next(iter(su_loaded.values()))[2][0])
        if su_loaded else {}
    )

    # S_Z test & dense-val summaries
    sz_loaded_test, sz_loaded_val = {}, {}
    sz_arms_test, sz_arms_val = {}, {}
    for arm in SZ_ARMS:
        lt = _load_arm_arrays(runs_dir, "S_Z", arm, SEEDS, val_dense=False)
        lv = _load_arm_arrays(runs_dir, "S_Z", arm, SEEDS, val_dense=True)
        if lt:
            sz_loaded_test[arm] = lt
            sz_arms_test[arm] = _summarize_arm(*lt, summary_field="test_summary")
        if lv:
            sz_loaded_val[arm] = lv
            sz_arms_val[arm] = _summarize_arm(*lv, summary_field="val_dense_summary")

    sz_comps_test, sz_comps_val = {}, {}
    for cname, a_name, b_name in pair_defs[:3]:
        if a_name in sz_loaded_test and b_name in sz_loaded_test:
            sz_comps_test[cname] = _compare_pair(
                sz_loaded_test[a_name][1], sz_loaded_test[a_name][2],
                sz_loaded_test[b_name][1], sz_loaded_test[b_name][2],
            )
        if a_name in sz_loaded_val and b_name in sz_loaded_val:
            sz_comps_val[cname] = _compare_pair(
                sz_loaded_val[a_name][1], sz_loaded_val[a_name][2],
                sz_loaded_val[b_name][1], sz_loaded_val[b_name][2],
            )
    sz_conc_val = (
        _top10_track_concentration(next(iter(sz_loaded_val.values()))[2][0])
        if sz_loaded_val else {}
    )

    # MC2 & MC3 checks across A0/A2/A3
    mc2_mc3: dict[str, Any] = {}
    for setting_lbl, loaded_map in (("S_U", su_loaded), ("S_Z", sz_loaded_test)):
        if all(a in loaded_map for a in SZ_ARMS):
            params_set = {a: loaded_map[a][0][0]["parameters"] for a in SZ_ARMS}
            mc3_by_seed = {}
            for idx_s, s in enumerate(SEEDS):
                trajs = {a: loaded_map[a][0][idx_s]["ep1_step0_detail"]["traj"] for a in SZ_ARMS}
                max_diff = max(abs(trajs["M1_v22s_gtanc_p09"] - trajs[b]) for b in ("M1_v22s_fixanc_M16", "M1_v22s_L1_p09"))
                mc3_by_seed[str(s)] = {"traj_loss": trajs, "max_abs_diff": float(max_diff)}
            mc2_mc3[setting_lbl] = {
                "MC2_total_params": params_set,
                "MC2_identical": len(set(params_set.values())) == 1,
                "MC3_ep1_step0_traj": mc3_by_seed,
            }

    verdict_su = _compute_verdict(su_comps, su_arms)
    summary = {
        "suite": "exp_anc_sup",
        "status": "PARTIAL" if remaining_pending > 0 else "COMPLETE",
        "elapsed_sec": float(elapsed_sec),
        "remaining_pending": int(remaining_pending),
        "verdict_S_U": verdict_su,
        "MC2_MC3": mc2_mc3,
        "S_U": {
            "arms": su_arms,
            "comparisons": su_comps,
            "recording_sensitivity": su_rec_sens,
            "dense_track_concentration": su_conc,
        },
        "S_Z": {
            "test_zara01": {"arms": sz_arms_test, "comparisons": sz_comps_test},
            "val_students_dense": {
                "arms": sz_arms_val,
                "comparisons": sz_comps_val,
                "dense_track_concentration": sz_conc_val,
            },
        },
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--workers-per-gpu", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hours", type=float, default=2.8)
    p.add_argument("--max-train-scenes", type=int, default=0)
    p.add_argument("--max-val-scenes", type=int, default=0)
    p.add_argument("--max-test-scenes", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs_dir = out / "runs"
    ref_dir = out / "ref_assets"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    deadline = t_start + args.hours * 3600.0

    n_avail = torch.cuda.device_count()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if n_avail > 0:
        gpus = [g for g in gpus if int(g) < n_avail] or ["0"]
    else:
        gpus = ["cpu"]

    # Stage A: Train REF (full_tsa_L1, seed 99) for S_U (univ) & S_Z (zara01) and extract top-5 attention maps
    ref_su = ref_dir / "ref_top5_univ_test.npz"
    ref_sz = ref_dir / "ref_top5_zara01_val_students.npz"
    ref_jobs = [
        ("S_U", "univ", "full_tsa_L1", REF_SEED, runs_dir / f"S_U_REF_full_s{REF_SEED}", ref_su, gpus[0]),
        ("S_Z", "zara01", "full_tsa_L1", REF_SEED, runs_dir / f"S_Z_REF_full_s{REF_SEED}", ref_sz, gpus[1 % len(gpus)]),
    ]
    print(f"ANC_SUP_STAGE_A_REF jobs={len(ref_jobs)} gpus={gpus}", flush=True)
    with ThreadPoolExecutor(max_workers=min(len(ref_jobs), len(gpus))) as ex:
        futs = [
            ex.submit(_run_job_cli, args, gpu, st, fd, arm, sd, rdir, None, ext)
            for (st, fd, arm, sd, rdir, ext, gpu) in ref_jobs
        ]
        for fut in futs:
            fut.result()
    print("ANC_SUP_STAGE_A_REF_DONE", flush=True)

    # Stage B: Schedule 24 core runs (S_U 15 + S_Z 9)
    jobs: list[tuple[str, str, str, int, Path]] = []
    for arm in SU_ARMS:
        for seed in SEEDS:
            jobs.append(("S_U", "univ", arm, seed, ref_su))
    for arm in SZ_ARMS:
        for seed in SEEDS:
            jobs.append(("S_Z", "zara01", arm, seed, ref_sz))

    slots = [g for g in gpus for _ in range(max(1, args.workers_per_gpu))]
    pending = deque(
        (st, fd, arm, sd, rpath)
        for (st, fd, arm, sd, rpath) in jobs
        if not (runs_dir / f"{st}_{arm}_s{sd}" / "RESULT.json").is_file()
    )
    print(f"ANC_SUP_STAGE_B_START total_jobs={len(jobs)} pending={len(pending)} slots={slots}", flush=True)

    active: dict = {}
    with ThreadPoolExecutor(max_workers=len(slots)) as ex:
        free_slots = deque(slots)
        while pending or active:
            while pending and free_slots and time.monotonic() < deadline:
                st, fd, arm, sd, rpath = pending.popleft()
                gpu = free_slots.popleft()
                rdir = runs_dir / f"{st}_{arm}_s{sd}"
                fut = ex.submit(_run_job_cli, args, gpu, st, fd, arm, sd, rdir, rpath, None)
                active[fut] = (gpu, st, fd, arm, sd)

            if not active:
                break
            done_futs = [f for f in active if f.done()]
            if not done_futs:
                time.sleep(2.0)
                continue
            for f in done_futs:
                gpu, st, fd, arm, sd = active.pop(f)
                free_slots.append(gpu)
                f.result()
                print(f"DONE {st} {fd}/{arm}_s{sd} on gpu={gpu} (rem_pending={len(pending)})", flush=True)

            if time.monotonic() >= deadline and pending:
                print(f"SOFT_DEADLINE_REACHED pending={len(pending)}", flush=True)
                break

    elapsed = time.monotonic() - t_start
    summary = build_summary(out, elapsed_sec=elapsed, remaining_pending=len(pending))
    (out / "STUDY_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "STATUS.json").write_text(
        json.dumps({"status": summary["status"], "suite": summary["suite"], "elapsed_sec": elapsed}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"ANC_SUP_BATCH_COMPLETE status={summary['status']} verdict={summary['verdict_S_U'].get('verdict')} elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

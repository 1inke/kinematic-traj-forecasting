"""Formal zero-training precheck (PC1, PC2, PC3) for EXP-ANC-SUP."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source"
sys.path.insert(0, str(SRC))

from eth_ucy_untruncated import UntruncatedETHUCYDataset  # noqa: E402

DATA_ROOT = Path("datasets/eth_ucy/labels")


def _compute_pc1_split(
    ds: UntruncatedETHUCYDataset,
    rec_filter: set[str] | None = None,
    r_lab: float = 1.0,
    m_cap: int = 16,
) -> dict:
    scenes_used = 0
    total_agents = 0
    nontarget_agents = 0
    dense_targets = 0
    dense_pos_targets = 0
    tot_pos_pairs = 0
    missed_knn_pairs = 0
    per_target_miss_rates: list[float] = []

    for sc in ds.scenes:
        if rec_filter is not None and sc["recording"] not in rec_filter:
            continue
        scenes_used += 1
        n = sc["n_agents"]
        tmask = sc["target_mask"]
        total_agents += n
        nontarget_agents += int((~tmask).sum())
        if n - 1 <= m_cap:
            continue

        past = sc["past"].astype(np.float64)
        fut = sc["future"].astype(np.float64)
        p_t = past[:, -1]
        fut_d = np.linalg.norm(fut[:, None] - fut[None, :], axis=-1).min(axis=-1)
        euc_d = np.linalg.norm(p_t[:, None] - p_t[None, :], axis=-1)
        both_t = tmask[:, None] & tmask[None, :]

        for i in range(n):
            if not tmask[i]:
                continue
            dense_targets += 1
            others = np.arange(n) != i
            pos = others & both_t[i] & (fut_d[i] <= r_lab)
            n_pos = int(pos.sum())
            if n_pos == 0:
                continue
            dense_pos_targets += 1
            d_i = euc_d[i].copy()
            d_i[i] = 1.0e9
            knn16 = set(np.argsort(d_i, kind="stable")[:m_cap].tolist())
            missed = sum(1 for j in np.where(pos)[0] if int(j) not in knn16)
            tot_pos_pairs += n_pos
            missed_knn_pairs += missed
            per_target_miss_rates.append(missed / float(n_pos))

    pair_miss_rate = float(missed_knn_pairs / max(tot_pos_pairs, 1))
    return {
        "scenes_used": scenes_used,
        "total_agents": total_agents,
        "nontarget_agents": nontarget_agents,
        "pc3_nontarget_frac": float(nontarget_agents / max(total_agents, 1)),
        "dense_targets_N_gt_16": dense_targets,
        "dense_targets_with_pos": dense_pos_targets,
        "total_pos_pairs_dense": tot_pos_pairs,
        "knn16_missed_pos_pairs": missed_knn_pairs,
        "knn16_missed_pair_rate": pair_miss_rate,
        "knn16_missed_per_target_mean": float(np.mean(per_target_miss_rates)) if per_target_miss_rates else 0.0,
        "passed_ge_003": bool(pair_miss_rate >= 0.03),
    }


def _compute_pc2_train(ds: UntruncatedETHUCYDataset, r_lab: float = 1.0) -> dict:
    n_targets = 0
    has_pos = 0
    tot_pos = 0
    total_agents = 0
    nontarget_agents = 0
    pos_curr_dists: list[float] = []

    for sc in ds.scenes:
        n = sc["n_agents"]
        tmask = sc["target_mask"]
        total_agents += n
        nontarget_agents += int((~tmask).sum())
        past = sc["past"].astype(np.float64)
        fut = sc["future"].astype(np.float64)
        p_t = past[:, -1]
        fut_d = np.linalg.norm(fut[:, None] - fut[None, :], axis=-1).min(axis=-1)
        euc_d = np.linalg.norm(p_t[:, None] - p_t[None, :], axis=-1)
        both_t = tmask[:, None] & tmask[None, :]

        for i in range(n):
            if not tmask[i]:
                continue
            n_targets += 1
            others = np.arange(n) != i
            pos = others & both_t[i] & (fut_d[i] <= r_lab)
            c = int(pos.sum())
            if c > 0:
                has_pos += 1
                tot_pos += c
                pos_curr_dists.extend(euc_d[i, pos].tolist())

    has_pos_frac = float(has_pos / max(n_targets, 1))
    qs = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
    dist_quantiles = (
        {f"q{int(q * 100):02d}": float(np.quantile(pos_curr_dists, q)) for q in qs}
        if pos_curr_dists
        else {}
    )
    return {
        "scenes": len(ds),
        "total_agents": total_agents,
        "nontarget_agents": nontarget_agents,
        "pc3_nontarget_frac": float(nontarget_agents / max(total_agents, 1)),
        "targets": n_targets,
        "targets_with_pos": has_pos,
        "has_pos_frac": has_pos_frac,
        "mean_pos_per_target_all": float(tot_pos / max(n_targets, 1)),
        "mean_pos_per_target_if_any": float(tot_pos / max(has_pos, 1)),
        "pos_curr_dist_mean": float(np.mean(pos_curr_dists)) if pos_curr_dists else 0.0,
        "pos_curr_dist_quantiles": dist_quantiles,
        "passed_ge_010": bool(has_pos_frac >= 0.10),
    }


def main() -> None:
    su_test = UntruncatedETHUCYDataset(DATA_ROOT, fold="univ", split="test")
    sz_val = UntruncatedETHUCYDataset(DATA_ROOT, fold="zara01", split="val")
    su_train = UntruncatedETHUCYDataset(DATA_ROOT, fold="univ", split="train")
    sz_train = UntruncatedETHUCYDataset(DATA_ROOT, fold="zara01", split="train")

    pc1_su = _compute_pc1_split(su_test, rec_filter=None, r_lab=1.0, m_cap=16)
    pc1_sz = _compute_pc1_split(sz_val, rec_filter={"students001_val", "students003_val"}, r_lab=1.0, m_cap=16)
    pc2_su = _compute_pc2_train(su_train, r_lab=1.0)
    pc2_sz = _compute_pc2_train(sz_train, r_lab=1.0)

    overall_pass = bool(pc1_su["passed_ge_003"] and pc1_sz["passed_ge_003"] and pc2_su["passed_ge_010"])
    report = {
        "r_lab": 1.0,
        "m_cap": 16,
        "PC1": {
            "S_U_univ_test": pc1_su,
            "S_Z_zara01_val_students": pc1_sz,
        },
        "PC2": {
            "S_U_univ_train": pc2_su,
            "S_Z_zara01_train": pc2_sz,
        },
        "PC3_unlabeled_nontarget_summary": {
            "univ_train": pc2_su["pc3_nontarget_frac"],
            "univ_test": pc1_su["pc3_nontarget_frac"],
            "zara01_train": pc2_sz["pc3_nontarget_frac"],
            "zara01_val_students": pc1_sz["pc3_nontarget_frac"],
        },
        "PRECHECK_PASS": overall_pass,
    }
    out_p = ROOT / "outputs" / "PRECHECK_PC1_PC3.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    assert overall_pass, "PRECHECK FAILED!"
    print(f"PRECHECK_PC1_PC3_PASSED -> {out_p}")


if __name__ == "__main__":
    main()

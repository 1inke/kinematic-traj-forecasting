"""Stage 0 (EXP-V2-RECALL): Zero-training dense-crowding recall probe on untruncated univ."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

from eth_ucy_untruncated import UntruncatedETHUCYDataset


def run_recall_probe(
    data_root: str | Path,
    fold: str = "univ",
    split: str = "test",
    budgets: tuple[int, ...] = (6, 8, 16),
    radii: tuple[float, ...] = (1.0, 1.5),
    seed: int = 42,
) -> dict:
    ds = UntruncatedETHUCYDataset(data_root, fold=fold, split=split)
    rng = np.random.default_rng(seed)

    # Pre-sample 5 sets of random anchor offsets (4x2) with scale ~1.5m
    rand_offsets = [rng.normal(0.0, 1.5, size=(4, 2)).astype(np.float64) for _ in range(5)]
    # Geometric rule anchors in local frame: ahead, front-left, front-right, self-vicinity
    front_offsets = np.array([[1.8, 0.0], [1.2, 0.9], [1.2, -0.9], [0.0, 0.0]], dtype=np.float64)

    out: dict = {
        "fold": fold,
        "split": split,
        "scenes": len(ds),
        "budgets": list(budgets),
        "radii": list(radii),
        "methods": {},
    }

    accum = {
        f"r{r}_M{m}": {
            "total_pos_pairs": 0,
            "crowded_targets": 0,
            "euclidean_knn_hits": 0,
            "front_rule_anchor_hits": 0,
            "random_anchor_hits": [0] * 5,
            "dense_N_gt_M_targets": 0,
            "dense_total_pos": 0,
            "dense_euclidean_knn_hits": 0,
            "dense_front_rule_anchor_hits": 0,
            "dense_random_anchor_hits": [0] * 5,
        }
        for r in radii
        for m in budgets
    }

    for sc in ds.scenes:
        n = sc["n_agents"]
        if n <= 1:
            continue
        past = sc["past"].astype(np.float64)    # [N, 8, 2]
        fut = sc["future"].astype(np.float64)   # [N, 12, 2]
        tmask = sc["target_mask"]               # [N]
        p_T = past[:, -1]                       # [N, 2]
        v_T = past[:, -1] - past[:, -2]
        norm_v = np.linalg.norm(v_T, axis=-1)
        d_fb = past[:, -1] - past[:, 0]
        norm_d = np.linalg.norm(d_fb, axis=-1)
        heading = np.tile(np.array([1.0, 0.0]), (n, 1))
        use_d = (norm_v < 0.05) & (norm_d >= 0.05)
        heading[use_d] = d_fb[use_d] / np.maximum(norm_d[use_d, None], 1e-8)
        use_v = norm_v >= 0.05
        heading[use_v] = v_T[use_v] / np.maximum(norm_v[use_v, None], 1e-8)

        # Pairwise future minimum distance between two future-tracked agents (diagnostic ground truth!)
        # For non-target neighbors that leave early, evaluate against target i using available p_ref or exclude;
        # Restrict positive-interaction ground truth to pairs where BOTH i and j have valid 12-frame future.
        both_target = tmask[:, None] & tmask[None, :]
        fut_dist = np.linalg.norm(fut[:, None, :, :] - fut[None, :, :, :], axis=-1).min(axis=-1)  # [N, N]
        euc_dist = np.linalg.norm(p_T[:, None, :] - p_T[None, :, :], axis=-1)

        for i in range(n):
            if not tmask[i]:
                continue
            others = np.arange(n) != i
            # Rotation matrix R_i: columns are heading, perp
            c, s = heading[i, 0], heading[i, 1]
            R_i = np.array([[c, -s], [s, c]], dtype=np.float64)

            for r in radii:
                pos = others & both_target[i] & (fut_dist[i] <= r)
                n_pos = int(pos.sum())
                if n_pos == 0:
                    continue
                for m in budgets:
                    key = f"r{r}_M{m}"
                    bucket = accum[key]
                    bucket["total_pos_pairs"] += n_pos
                    bucket["crowded_targets"] += 1

                    # Method 1: Euclidean kNN
                    d_i = euc_dist[i].copy()
                    d_i[i] = 1.0e9
                    knn_pool = set(np.argsort(d_i, kind="stable")[:m].tolist())
                    hit_knn = int(sum(1 for j in np.where(pos)[0] if int(j) in knn_pool))
                    bucket["euclidean_knn_hits"] += hit_knn

                    # Helper for K=4 anchor union (dedup up to M, s = ceil(M/4) or fill M via round-robin)
                    def _anchor_pool(offsets_4x2: np.ndarray) -> set[int]:
                        q_world = p_T[i][None, :] + (offsets_4x2 @ R_i.T)  # [4, 2]
                        dists_k = np.linalg.norm(q_world[:, None, :] - p_T[None, :, :], axis=-1)  # [4, N]
                        dists_k[:, i] = 1.0e9
                        s_each = max(1, (m + 3) // 4)
                        ord_k = np.argsort(dists_k, axis=1, kind="stable")
                        chosen: list[int] = []
                        seen: set[int] = set()
                        for rnk in range(min(m, n - 1)):
                            for ak in range(4):
                                cand = int(ord_k[ak, rnk])
                                if cand != i and cand not in seen:
                                    seen.add(cand)
                                    chosen.append(cand)
                                    if len(chosen) >= m:
                                        return seen
                            if rnk + 1 >= s_each and len(chosen) >= m:
                                break
                        return seen

                    fr_pool = _anchor_pool(front_offsets)
                    hit_fr = int(sum(1 for j in np.where(pos)[0] if int(j) in fr_pool))
                    bucket["front_rule_anchor_hits"] += hit_fr

                    rnd_hits_each = []
                    for r_idx, roff in enumerate(rand_offsets):
                        rpool = _anchor_pool(roff)
                        rh = int(sum(1 for j in np.where(pos)[0] if int(j) in rpool))
                        bucket["random_anchor_hits"][r_idx] += rh
                        rnd_hits_each.append(rh)

                    if (n - 1) > m:
                        bucket["dense_N_gt_M_targets"] += 1
                        bucket["dense_total_pos"] += n_pos
                        bucket["dense_euclidean_knn_hits"] += hit_knn
                        bucket["dense_front_rule_anchor_hits"] += hit_fr
                        for r_idx in range(5):
                            bucket["dense_random_anchor_hits"][r_idx] += rnd_hits_each[r_idx]

    for key, b in accum.items():
        tot = max(b["total_pos_pairs"], 1)
        dtot = max(b["dense_total_pos"], 1)
        rnd_mean = float(np.mean([h / tot for h in b["random_anchor_hits"]]))
        rnd_dense_mean = float(np.mean([h / dtot for h in b["dense_random_anchor_hits"]]))
        out["methods"][key] = {
            "total_pos_pairs": b["total_pos_pairs"],
            "crowded_targets": b["crowded_targets"],
            "recall_euclidean_knn": float(b["euclidean_knn_hits"] / tot),
            "recall_front_rule_anchor": float(b["front_rule_anchor_hits"] / tot),
            "recall_random_anchor_mean5": rnd_mean,
            "dense_N_gt_M_targets": b["dense_N_gt_M_targets"],
            "dense_total_pos": b["dense_total_pos"],
            "dense_recall_euclidean_knn": float(b["dense_euclidean_knn_hits"] / dtot),
            "dense_recall_front_rule_anchor": float(b["dense_front_rule_anchor_hits"] / dtot),
            "dense_recall_random_anchor_mean5": rnd_dense_mean,
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fold", default="univ")
    p.add_argument("--split", default="test")
    args = p.parse_args()
    res = run_recall_probe(args.data, fold=args.fold, split=args.split)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("STAGE0_RECALL_DONE", json.dumps(res["methods"]), flush=True)


if __name__ == "__main__":
    main()

"""Full GEMINI.md evaluation metrics and 4000-draw track-clustered bootstrap comparison."""
from __future__ import annotations

import numpy as np

DT = 0.4
BOOT_DRAWS = 4000
BOOT_SEED = 20261201


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1.0e-12)


def effective_good_clusters(
    endpoints: np.ndarray,
    logits: np.ndarray,
    good_cand: np.ndarray,
    radius: float = 0.2,
) -> np.ndarray:
    """Greedy GT-free deduplicated count of distinct good modes within endpoint radius."""
    order = np.argsort(-logits, axis=1, kind="stable")
    counts = np.zeros(len(endpoints), dtype=np.float64)
    for i in range(len(endpoints)):
        chosen: list[int] = []
        g = good_cand[i]
        for idx in order[i]:
            if not g[idx]:
                continue
            pt = endpoints[i, idx]
            if all(np.linalg.norm(pt - endpoints[i, prev]) > radius for prev in chosen):
                chosen.append(int(idx))
        counts[i] = float(len(chosen))
    return counts


def compute_kinematics(paths: np.ndarray, past_target: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-target-window speed p95, acceleration mean/p95, jerk mean/p95."""
    p0 = np.asarray(past_target, dtype=np.float64)  # [M, 8, 2]
    v_obs = np.diff(p0[:, -3:], axis=1) / DT        # [M, 2, 2]
    a_obs_last = (v_obs[:, 1:2] - v_obs[:, 0:1]) / DT

    m, k, _, _ = paths.shape
    seq = np.concatenate([np.broadcast_to(p0[:, None, -1:], (m, k, 1, 2)), paths], axis=2)
    v = np.diff(seq, axis=2) / DT
    v_ext = np.concatenate([np.broadcast_to(v_obs[:, None, 1:2], (m, k, 1, 2)), v], axis=2)
    a = np.diff(v_ext, axis=2) / DT
    a_ext = np.concatenate([np.broadcast_to(a_obs_last[:, None], (m, k, 1, 2)), a], axis=2)
    j = np.diff(a_ext, axis=2) / DT

    spd = np.linalg.norm(v, axis=-1).reshape(m, -1)
    acc = np.linalg.norm(a, axis=-1).reshape(m, -1)
    jrk = np.linalg.norm(j, axis=-1).reshape(m, -1)
    return {
        "speed_p95": np.quantile(spd, 0.95, axis=1),
        "acc_mean": acc.mean(axis=1),
        "acc_p95": np.quantile(acc, 0.95, axis=1),
        "jerk_mean": jrk.mean(axis=1),
        "jerk_p95": np.quantile(jrk, 0.95, axis=1),
    }


def turning_hard_mask(past_target: np.ndarray, future_target: np.ndarray) -> np.ndarray:
    """Non-linear / turning / speed-change subgroup score >= 0.5 (eval-only diagnostic!)."""
    obs = past_target[:, -1].astype(np.float64) - past_target[:, -2]
    fut = (future_target[:, -1].astype(np.float64) - past_target[:, -1]) / 12.0
    a = np.linalg.norm(obs, axis=-1)
    b = np.linalg.norm(fut, axis=-1)
    prod = a * b
    cos = np.where(prod > 1e-6, np.sum(obs * fut, axis=-1) / np.maximum(prod, 1e-6), 1.0)
    turn = np.clip((1.0 - np.clip(cos, -1.0, 1.0)) / 2.0, 0.0, 1.0)
    speed = np.clip(np.abs(np.log((b + 0.05) / (a + 0.05))) / np.log(2.0), 0.0, 1.0)
    return np.maximum(turn, speed) >= 0.5


def fast_mask(past_target: np.ndarray) -> np.ndarray:
    obs_v = np.linalg.norm(np.diff(past_target.astype(np.float64), axis=1), axis=-1) / DT
    return obs_v.mean(axis=1) > 1.3


def compute_window_metrics(
    paths: np.ndarray,
    logits: np.ndarray,
    past_target: np.ndarray,
    future_target: np.ndarray,
    n_scene: np.ndarray,
    tracks: np.ndarray,
    recordings: np.ndarray,
    window_keys: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute full per-window metric vectors in float64."""
    paths = np.asarray(paths, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    future = np.asarray(future_target, dtype=np.float64)
    past = np.asarray(past_target, dtype=np.float64)

    err = np.linalg.norm(paths - future[:, None], axis=-1)  # [M, K, 12]
    ade = err.mean(axis=2)                                  # [M, K]
    fde = err[:, :, -1]                                     # [M, K]
    rows = np.arange(len(paths))

    best_fde_k = fde.argmin(axis=1)
    best_ade_k = ade.argmin(axis=1)
    min_fde = fde[rows, best_fde_k]
    min_ade = ade[rows, best_ade_k]

    top1_k = logits.argmax(axis=1)
    top1_ade = ade[rows, top1_k]
    top1_fde = fde[rows, top1_k]

    probs = _softmax_np(logits)
    p_best = probs[rows, best_fde_k]
    brier_min_fde = ((1.0 - p_best) ** 2) + min_fde

    good_cand = (ade <= 0.2) & (fde <= 0.4)
    j_cov = good_cand.any(axis=1).astype(np.float64)
    j_cont = np.maximum(ade / 0.2, fde / 0.4).min(axis=1)
    eff_clusters = effective_good_clusters(paths[:, :, -1], logits, good_cand, radius=0.2)

    best_err = err[rows, best_fde_k]
    early_ade = best_err[:, 0:4].mean(axis=1)
    mid_ade = best_err[:, 4:8].mean(axis=1)
    late_ade = best_err[:, 8:12].mean(axis=1)

    end = paths[:, :, -1]
    pair_dist = np.linalg.norm(end[:, :, None] - end[:, None, :], axis=-1)
    triu_i, triu_j = np.triu_indices(end.shape[1], 1)
    endpoint_spread_m = pair_dist[:, triu_i, triu_j].mean(axis=1)

    kin = compute_kinematics(paths, past)

    return {
        "window_keys": np.asarray(window_keys),
        "tracks": np.asarray(tracks),
        "recordings": np.asarray(recordings),
        "n_scene": np.asarray(n_scene, dtype=np.int64),
        "fast": fast_mask(past),
        "hard": turning_hard_mask(past, future),
        "crowded": np.asarray(n_scene, dtype=np.int64) > 17,
        "J_cov": j_cov,
        "J_cont": j_cont,
        "eff_good_clusters": eff_clusters,
        "minADE": min_ade,
        "minFDE": min_fde,
        "Top1_ADE": top1_ade,
        "Top1_FDE": top1_fde,
        "brier_minFDE": brier_min_fde,
        "early_ADE": early_ade,
        "mid_ADE": mid_ade,
        "late_ADE": late_ade,
        "endpoint_spread_m": endpoint_spread_m,
        **kin,
    }


def _cluster_draws(tracks: np.ndarray, n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED):
    units, inv = np.unique(tracks, return_inverse=True)
    rng = np.random.default_rng(seed)
    sel = rng.integers(len(units), size=(n_boot, len(units)), dtype=np.int32)
    counts = np.zeros((n_boot, len(units)), dtype=np.int32)
    np.add.at(counts, (np.arange(n_boot)[:, None], sel), 1)
    return units, inv, counts


def paired_gain_stats(
    arm_vecs: list[np.ndarray],
    base_vecs: list[np.ndarray],
    tracks: np.ndarray,
    recordings: np.ndarray,
    mask: np.ndarray | None = None,
    higher_is_better: bool = False,
) -> dict:
    """Compute track-clustered bootstrap CI for relative error reduction or pp difference."""
    if mask is None:
        mask = np.ones(len(tracks), dtype=bool)
    if not mask.any():
        return {
            "windows": 0, "tracks": 0, "arm_mean": 0.0, "base_mean": 0.0,
            "gain_pct": 0.0, "ci95_pct": [0.0, 0.0],
            "by_seed_gain_pct": [0.0] * len(arm_vecs), "leave_one_recording_pct": {},
        }

    a_m = np.stack([v[mask].astype(np.float64) for v in arm_vecs])
    b_m = np.stack([v[mask].astype(np.float64) for v in base_vecs])
    a_mean = a_m.mean(axis=0)
    b_mean = b_m.mean(axis=0)
    tr = tracks[mask]
    rec = recordings[mask]
    units, inv, counts = _cluster_draws(tr)

    if higher_is_better:
        # Report percentage-point (x100) difference: arm - base (positive = arm better)
        diff = (a_mean - b_mean) * 100.0
        d_sum = np.bincount(inv, weights=diff)
        n_sum = np.bincount(inv, weights=np.ones_like(diff))
        gain_val = float(d_sum.sum() / max(n_sum.sum(), 1.0))
        boot = (counts @ d_sum) / np.maximum(counts @ n_sum, 1.0)
        by_seed = [float((av.mean() - bv.mean()) * 100.0) for av, bv in zip(a_m, b_m)]
        loro = {}
        for r_name in sorted(set(rec.tolist())):
            keep = rec != r_name
            if keep.any():
                loro[r_name] = float(diff[keep].mean())
    else:
        # Relative error reduction (%): (base - arm) / base * 100 (positive = arm lower error)
        diff = b_mean - a_mean
        d_sum = np.bincount(inv, weights=diff)
        b_sum = np.bincount(inv, weights=b_mean)
        gain_val = float(100.0 * d_sum.sum() / max(b_sum.sum(), 1.0e-12))
        boot = 100.0 * (counts @ d_sum) / np.maximum(counts @ b_sum, 1.0e-12)
        by_seed = [
            float(100.0 * (bv.mean() - av.mean()) / max(bv.mean(), 1.0e-12))
            for av, bv in zip(a_m, b_m)
        ]
        loro = {}
        for r_name in sorted(set(rec.tolist())):
            keep = rec != r_name
            if keep.any() and b_mean[keep].sum() > 1.0e-12:
                loro[r_name] = float(100.0 * diff[keep].sum() / b_mean[keep].sum())

    ci95 = np.quantile(boot, [0.025, 0.975]).tolist()
    return {
        "windows": int(mask.sum()),
        "tracks": int(len(units)),
        "arm_mean": float(a_mean.mean()),
        "base_mean": float(b_mean.mean()),
        "delta": float((a_mean - b_mean).mean()),
        "gain_pct": gain_val,
        "ci95_pct": [float(ci95[0]), float(ci95[1])],
        "by_seed_gain_pct": by_seed,
        "leave_one_recording_pct": loro,
        "same_sign_recordings": int(sum(np.sign(val) == np.sign(gain_val) for val in loro.values())),
        "total_recordings": len(loro),
    }

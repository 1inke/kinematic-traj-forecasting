"""E-R2 (Distractor Stress Test) & E-R3 (Counterfactual Leave-One-Out Judge) + NumPy AUROC/Spearman."""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from arms_ref_topp import ARM_SPECS_REF
from art_decoder import ARTNonARDecoder, TrajectoryV21Model
from encoder_ref_topp import EncoderRefTopP
from eth_ucy_untruncated import UntruncatedETHUCYDataset


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sx = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(np.asarray(scores, dtype=np.float64))
    sum_pos = float(ranks[labels].sum())
    return (sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def compute_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = _average_ranks(np.asarray(x, dtype=np.float64))
    ry = _average_ranks(np.asarray(y, dtype=np.float64))
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    if denom < 1e-12:
        return 0.0
    return float((rx * ry).sum() / denom)


def load_trained_model(arm: str, ckpt_path: Path, device: str) -> TrajectoryV21Model:
    spec = ARM_SPECS_REF[arm]
    cfg = copy.deepcopy(spec["cfg"])
    enc = EncoderRefTopP(cfg)
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout)
    model = TrajectoryV21Model(enc, dec).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["ema"], strict=True)
    model.eval()
    return model


def _sample_distractor_points(
    obs_xy: np.ndarray,
    fut_xy: np.ndarray,
    k_dist: int,
    rng: np.random.Generator,
    r_max: float = 4.0,
    d_clear: float = 2.5,
) -> np.ndarray | None:
    """Sample k_dist stationary points in world coords with dist(p, obs[-1])<=4.0 & min_t dist(p, obs+fut)>=2.5."""
    full_traj = np.concatenate((obs_xy, fut_xy), axis=0)  # [20, 2]
    p0 = obs_xy[-1]
    pts: list[np.ndarray] = []
    # Try structured annulus + random candidates
    for _ in range(128):
        if len(pts) >= k_dist:
            break
        r = rng.uniform(d_clear, r_max)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        cand = p0 + np.array([r * math.cos(ang), r * math.sin(ang)], dtype=np.float32)
        d_traj = np.linalg.norm(full_traj - cand[None, :], axis=-1).min()
        if d_traj < d_clear:
            continue
        if np.linalg.norm(cand - p0) > r_max:
            continue
        if pts and min(float(np.linalg.norm(cand - q)) for q in pts) < 0.35:
            continue
        pts.append(cand)
    if len(pts) < k_dist:
        return None
    return np.stack(pts, axis=0)  # [k_dist, 2]


@torch.no_grad()
def run_er2_distractor_suite(
    ds: UntruncatedETHUCYDataset,
    fold: str,
    runs_dir: Path,
    arms: tuple[str, ...],
    seeds: tuple[int, ...],
    device: str,
    max_scenes: int = 500,
    k_list: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """E-R2: Inject k stationary physically-irrelevant distractors within 4.0m & >=2.5m trajectory clearance."""
    rng_pick = np.random.default_rng(20261203)
    n_sc = len(ds.scenes)
    if n_sc > max_scenes:
        chosen_sc_idx = np.sort(rng_pick.choice(n_sc, size=max_scenes, replace=False))
    else:
        chosen_sc_idx = np.arange(n_sc)

    out_results: dict[str, Any] = {}
    for arm in arms:
        out_results[arm] = {}
        for k_dist in k_list:
            per_seed_stats = []
            for seed in seeds:
                ckpt_p = runs_dir / f"{fold}_{arm}_s{seed}" / "ckpt_latest.pt"
                if not ckpt_p.is_file():
                    continue
                model = load_trained_model(arm, ckpt_p, device)
                p_cur = model.encoder.cfg.p_target

                mc1_tot = mc1_hits = 0
                mc2_h0_max = 0.0
                mc3_anc_shifts, mc3_pool_jacc = [], []
                admit_any_cnt = admit_mean_sum = 0.0
                admit_total_dists = 0
                pert_l2_list, d_ade_list, d_fde_list, d_jcov_list = [], [], [], []
                scenes_used = scenes_skipped = 0

                rng = np.random.default_rng(20261203 + int(k_dist) * 31)
                for sc_i in chosen_sc_idx:
                    sc = ds.scenes[int(sc_i)]
                    tgt_indices = np.where(sc["target_mask"])[0]
                    if len(tgt_indices) == 0:
                        continue
                    t_idx = int(tgt_indices[int(rng.integers(0, len(tgt_indices)))])
                    pts = _sample_distractor_points(sc["past"][t_idx], sc["future"][t_idx], int(k_dist), rng)
                    if pts is None:
                        scenes_skipped += 1
                        continue
                    scenes_used += 1

                    na = sc["n_agents"]
                    t_obs = sc["past"].shape[1]
                    p_clean = torch.from_numpy(sc["past"]).unsqueeze(0).to(device)
                    av_clean = torch.from_numpy(sc["avail_mask"]).unsqueeze(0).to(device)
                    ag_clean = torch.ones((1, na), dtype=torch.bool, device=device)

                    dist_past = np.broadcast_to(pts[:, None, :], (int(k_dist), t_obs, 2)).copy()
                    p_inj = torch.from_numpy(np.concatenate((sc["past"], dist_past), axis=0)).unsqueeze(0).to(device)
                    av_inj = torch.ones((1, na + int(k_dist), t_obs), dtype=torch.bool, device=device)
                    av_inj[0, :na] = torch.from_numpy(sc["avail_mask"]).to(device)
                    ag_inj = torch.ones((1, na + int(k_dist)), dtype=torch.bool, device=device)

                    Yw_c, _, aux_c = model(p_clean, av_clean, ag_clean, p_cur=p_cur)
                    Yw_i, _, aux_i = model(p_inj, av_inj, ag_inj, p_cur=p_cur)

                    # MC2: target self h0 unchanged
                    h0_diff = float((aux_c["h0"][0, t_idx] - aux_i["h0"][0, t_idx]).abs().max().item())
                    mc2_h0_max = max(mc2_h0_max, h0_diff)

                    # MC3: anchor shift & original pool Jaccard
                    anc_shift = float(torch.linalg.vector_norm(aux_c["deltas"][0, t_idx] - aux_i["deltas"][0, t_idx], dim=-1).mean().item())
                    mc3_anc_shifts.append(anc_shift)
                    pc_set = set(aux_c["pool_idx"][0, t_idx][aux_c["pool_valid"][0, t_idx]].tolist())
                    pi_orig = set(x for x in aux_i["pool_idx"][0, t_idx][aux_i["pool_valid"][0, t_idx]].tolist() if x < na)
                    union = len(pc_set | pi_orig)
                    mc3_pool_jacc.append(float(len(pc_set & pi_orig) / union) if union > 0 else 1.0)

                    # MC1: injected distractors (indices na .. na+k_dist-1) in pool_idx
                    pool_i = aux_i["pool_idx"][0, t_idx]
                    pool_v = aux_i["pool_valid"][0, t_idx]
                    m_nb_i = aux_i["m_nb"][0, t_idx]  # [M, T]
                    for d_agent_idx in range(na, na + int(k_dist)):
                        mc1_tot += 1
                        hits = torch.where((pool_i == d_agent_idx) & pool_v)[0]
                        if len(hits) > 0:
                            mc1_hits += 1
                            slot = int(hits[0].item())
                            adm_t = m_nb_i[slot]
                            admit_any_cnt += float(bool(adm_t.any().item()))
                            admit_mean_sum += float(adm_t.to(torch.float32).mean().item())
                        admit_total_dists += 1

                    yc = Yw_c[0, t_idx].cpu().numpy()  # [K, 12, 2]
                    yi = Yw_i[0, t_idx].cpu().numpy()
                    gt = sc["future"][t_idx]           # [12, 2]
                    pert = float(np.linalg.norm(yc - yi, axis=-1).mean())
                    pert_l2_list.append(pert)

                    ec = np.linalg.norm(yc - gt[None, :, :], axis=-1)
                    ei = np.linalg.norm(yi - gt[None, :, :], axis=-1)
                    ade_c, fde_c = float(ec.mean(axis=-1).min()), float(ec[:, -1].min())
                    ade_i, fde_i = float(ei.mean(axis=-1).min()), float(ei[:, -1].min())
                    jc_c = float(((ec.mean(axis=-1) <= 0.2) & (ec[:, -1] <= 0.4)).any())
                    jc_i = float(((ei.mean(axis=-1) <= 0.2) & (ei[:, -1] <= 0.4)).any())
                    d_ade_list.append(ade_i - ade_c)
                    d_fde_list.append(fde_i - fde_c)
                    d_jcov_list.append((jc_i - jc_c) * 100.0)

                per_seed_stats.append({
                    "seed": int(seed),
                    "scenes_used": scenes_used,
                    "scenes_skipped": scenes_skipped,
                    "mc1_pool_inclusion_rate": float(mc1_hits / max(mc1_tot, 1)),
                    "mc2_target_h0_max_diff": mc2_h0_max,
                    "mc3_anchor_shift_m": float(np.mean(mc3_anc_shifts)) if mc3_anc_shifts else 0.0,
                    "mc3_orig_pool_jaccard": float(np.mean(mc3_pool_jacc)) if mc3_pool_jacc else 1.0,
                    "distractor_admit_rate_any_t": float(admit_any_cnt / max(admit_total_dists, 1)),
                    "distractor_admit_rate_mean_t": float(admit_mean_sum / max(admit_total_dists, 1)),
                    "pred_perturbation_l2_m": float(np.mean(pert_l2_list)) if pert_l2_list else 0.0,
                    "delta_minADE_m": float(np.mean(d_ade_list)) if d_ade_list else 0.0,
                    "delta_minFDE_m": float(np.mean(d_fde_list)) if d_fde_list else 0.0,
                    "delta_J_cov_pp": float(np.mean(d_jcov_list)) if d_jcov_list else 0.0,
                })

            if per_seed_stats:
                agg = {
                    k: float(np.mean([r[k] for r in per_seed_stats]))
                    for k in per_seed_stats[0] if k != "seed"
                }
                agg["by_seed"] = per_seed_stats
                out_results[arm][f"k={k_dist}"] = agg
    return out_results


@torch.no_grad()
def run_er3_counterfactual_suite(
    ds: UntruncatedETHUCYDataset,
    fold: str,
    runs_dir: Path,
    eval_arms: tuple[str, ...],
    judge_arms: tuple[str, ...],
    seeds: tuple[int, ...],
    device: str,
    max_targets: int = 2000,
) -> dict[str, Any]:
    """E-R3: Independent judge leave-one-out impact I_j vs each arm's admission & score margin."""
    all_pairs: list[tuple[int, int]] = []
    for sc_i, sc in enumerate(ds.scenes):
        if sc["n_agents"] < 2:
            continue
        for t_i in np.where(sc["target_mask"])[0].tolist():
            all_pairs.append((sc_i, int(t_i)))

    rng = np.random.default_rng(20261203)
    if len(all_pairs) > max_targets:
        picks = np.sort(rng.choice(len(all_pairs), size=max_targets, replace=False))
        chosen = [all_pairs[int(i)] for i in picks]
    else:
        chosen = all_pairs

    by_scene: dict[int, list[int]] = {}
    for sc_i, t_i in chosen:
        by_scene.setdefault(sc_i, []).append(t_i)

    out_results: dict[str, Any] = {"sampled_targets": len(chosen)}
    for judge_arm in judge_arms:
        out_results[judge_arm] = {}
        for arm in eval_arms:
            seed_rows = []
            for seed in seeds:
                j_ckpt = runs_dir / f"{fold}_{judge_arm}_s{seed}" / "ckpt_latest.pt"
                a_ckpt = runs_dir / f"{fold}_{arm}_s{seed}" / "ckpt_latest.pt"
                if not j_ckpt.is_file() or not a_ckpt.is_file():
                    continue
                judge = load_trained_model(judge_arm, j_ckpt, device)
                model = load_trained_model(arm, a_ckpt, device)
                p_j = judge.encoder.cfg.p_target
                p_a = model.encoder.cfg.p_target

                adm_any_all, adm_last_all, margin_all, impact_all = [], [], [], []
                for sc_i, tgt_list in by_scene.items():
                    sc = ds.scenes[sc_i]
                    na = sc["n_agents"]
                    p_t = torch.from_numpy(sc["past"]).unsqueeze(0).to(device)
                    av_t = torch.from_numpy(sc["avail_mask"]).unsqueeze(0).to(device)
                    ag_t = torch.ones((1, na), dtype=torch.bool, device=device)

                    Yw_j_full, _, _ = judge(p_t, av_t, ag_t, p_cur=p_j)
                    _, _, aux_a = model(p_t, av_t, ag_t, p_cur=p_a)

                    # Collect unique pool neighbors needed for sampled targets in this scene
                    needed_cands: set[int] = set()
                    per_tgt_data = []
                    for t_idx in tgt_list:
                        pv = aux_a["pool_valid"][0, t_idx]
                        pidx = aux_a["pool_idx"][0, t_idx][pv].tolist()
                        if not pidx:
                            continue
                        adm_mat = aux_a["m_nb"][0, t_idx][pv]            # [C, T]
                        margin = (aux_a["s_nb"][0, t_idx][pv] - aux_a["s_ref"][0, t_idx].unsqueeze(0)).max(dim=-1).values
                        per_tgt_data.append((t_idx, pidx, adm_mat.any(dim=-1).cpu().numpy(), adm_mat[:, -1].cpu().numpy(), margin.cpu().numpy()))
                        needed_cands.update(pidx)

                    if not needed_cands:
                        continue
                    cand_list = sorted(needed_cands)
                    c_cnt = len(cand_list)
                    p_bat = p_t.expand(c_cnt, -1, -1, -1)
                    av_bat = av_t.expand(c_cnt, -1, -1).clone()
                    ag_bat = ag_t.expand(c_cnt, -1).clone()
                    for ci, j_agent in enumerate(cand_list):
                        ag_bat[ci, j_agent] = False
                        av_bat[ci, j_agent, :] = False

                    Yw_j_loo, _, _ = judge(p_bat, av_bat, ag_bat, p_cur=p_j)
                    cand_to_row = {j_a: r_i for r_i, j_a in enumerate(cand_list)}

                    for t_idx, pidx, adm_any, adm_last, margin in per_tgt_data:
                        y0 = Yw_j_full[0, t_idx]  # [K, 12, 2]
                        for ci_loc, j_a in enumerate(pidx):
                            r_i = cand_to_row[j_a]
                            yloo = Yw_j_loo[r_i, t_idx]
                            imp = float(torch.linalg.vector_norm(y0 - yloo, dim=-1).mean().item())
                            adm_any_all.append(bool(adm_any[ci_loc]))
                            adm_last_all.append(bool(adm_last[ci_loc]))
                            margin_all.append(float(margin[ci_loc]))
                            impact_all.append(imp)

                imp_np = np.asarray(impact_all, dtype=np.float64)
                margin_np = np.asarray(margin_all, dtype=np.float64)
                adm_any_np = np.asarray(adm_any_all, dtype=bool)
                adm_last_np = np.asarray(adm_last_all, dtype=bool)
                med_imp = float(np.median(imp_np)) if len(imp_np) > 0 else 0.0
                lbl_med = imp_np > med_imp
                lbl_005 = imp_np > 0.05

                mean_i_adm = float(imp_np[adm_any_np].mean()) if adm_any_np.any() else float("nan")
                mean_i_rej = float(imp_np[~adm_any_np].mean()) if (~adm_any_np).any() else float("nan")
                seed_rows.append({
                    "seed": int(seed),
                    "pairs": int(len(imp_np)),
                    "admitted_frac_any_t": float(adm_any_np.mean()) if len(adm_any_np) else float("nan"),
                    "auroc_margin_vs_median": compute_auroc(margin_np, lbl_med),
                    "auroc_admit_any_vs_median": compute_auroc(adm_any_np.astype(np.float64), lbl_med),
                    "auroc_admit_last_vs_median": compute_auroc(adm_last_np.astype(np.float64), lbl_med),
                    "auroc_margin_vs_005m": compute_auroc(margin_np, lbl_005),
                    "auroc_admit_any_vs_005m": compute_auroc(adm_any_np.astype(np.float64), lbl_005),
                    "spearman_margin_impact": compute_spearman(margin_np, imp_np),
                    "mean_impact_admitted": mean_i_adm,
                    "mean_impact_rejected": mean_i_rej,
                    "impact_ratio_adm_over_rej": float(mean_i_adm / max(mean_i_rej, 1e-8)) if math.isfinite(mean_i_adm) and math.isfinite(mean_i_rej) else float("nan"),
                })

            if seed_rows:
                agg = {}
                for k in seed_rows[0]:
                    if k == "seed":
                        continue
                    vals = [r[k] for r in seed_rows if r[k] is not None and math.isfinite(r[k])]
                    agg[k] = float(np.mean(vals)) if vals else None
                agg["by_seed"] = seed_rows
                out_results[judge_arm][arm] = agg
    return out_results

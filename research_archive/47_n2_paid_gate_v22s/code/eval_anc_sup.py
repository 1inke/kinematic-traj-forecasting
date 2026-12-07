"""REF top-5 extraction and Stage-1 recall / MC evaluation for EXP-ANC-SUP."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes
from metrics_v21 import compute_window_metrics


class FilteredSceneDataset:
    """Recording-filtered view over UntruncatedETHUCYDataset for S-Z dense val evaluation."""

    def __init__(self, ds: UntruncatedETHUCYDataset, rec_filter: set[str] | None = None) -> None:
        if rec_filter is None:
            self.scenes = ds.scenes
        else:
            self.scenes = [sc for sc in ds.scenes if sc["recording"] in rec_filter]
        self.scene_sizes = [sc["n_agents"] for sc in self.scenes]
        self.total_targets = int(sum(sc["n_targets"] for sc in self.scenes))

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, idx: int) -> dict:
        return self.scenes[idx]


@torch.no_grad()
def extract_ref_top5(
    ref_model,
    ds: UntruncatedETHUCYDataset,
    device: str,
    batch_size: int = 32,
    rec_filter: set[str] | None = None,
    top_r: int = 5,
    m_dense: int = 16,
) -> dict[str, np.ndarray]:
    """Extract time-weighted Stage-2 attention top-r neighbor ped_ids from an independent REF model."""
    ref_model.eval()
    sub_ds = FilteredSceneDataset(ds, rec_filter=rec_filter)
    if len(sub_ds) == 0:
        return {"wkeys": np.array([], dtype=str), "top5_peds": np.zeros((0, top_r), dtype=np.int64)}

    sampler = SceneBatchSampler(sub_ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(sub_ds, batch_sampler=sampler, collate_fn=collate_scenes)

    lam_t = float(ref_model.encoder.cfg.lam_t)
    wkeys: list[str] = []
    top5_list: list[np.ndarray] = []

    for batch in loader:
        past = batch["past"].to(device)
        agent_mask = batch["agent_mask"].to(device)
        avail_mask = batch["avail_mask"].to(device)
        target_mask = batch["target_mask"]

        _, _, aux = ref_model(past, avail_mask, agent_mask, p_cur=ref_model.encoder.cfg.p_target)
        beta_nb = aux["beta_nb"] * aux["pool_avail"].to(aux["beta_nb"].dtype)  # [B, N, M, T]
        t = beta_nb.shape[-1]
        if ref_model.encoder.cfg.use_time_decay and t > 1:
            idx = torch.arange(t, device=beta_nb.device, dtype=beta_nb.dtype)
            w_t = torch.exp(-(float(t - 1) - idx) / max(lam_t, 1.0e-4))
            w_t = w_t / w_t.sum().clamp(min=1.0e-6)
            w_pool = (beta_nb * w_t.view(1, 1, 1, t)).sum(dim=-1)
        else:
            w_pool = beta_nb.mean(dim=-1)
        w_pool = w_pool.masked_fill(~aux["pool_valid"], -1.0e9)

        pool_idx_cpu = aux["pool_idx"].cpu().numpy()
        w_pool_cpu = w_pool.cpu().numpy()
        ped_ids_cpu = batch["ped_ids"].numpy()
        n_agents_cpu = batch["n_agents"].numpy()
        recs, t0s = batch["recording"], batch["frame_t0"]

        b_idx, n_idx = torch.where(target_mask)
        for bi, ni in zip(b_idx.tolist(), n_idx.tolist()):
            n_sc = int(n_agents_cpu[bi])
            if n_sc - 1 <= m_dense:
                continue
            ord_m = np.argsort(-w_pool_cpu[bi, ni], kind="stable")[:top_r]
            top_agent_idx = pool_idx_cpu[bi, ni, ord_m]
            top_peds = ped_ids_cpu[bi, top_agent_idx].astype(np.int64)
            wkeys.append(f"{recs[bi]}|{t0s[bi]}|{int(ped_ids_cpu[bi, ni])}")
            top5_list.append(top_peds)

    if not top5_list:
        return {"wkeys": np.array([], dtype=str), "top5_peds": np.zeros((0, top_r), dtype=np.int64)}
    return {
        "wkeys": np.array(wkeys, dtype=str),
        "top5_peds": np.stack(top5_list, axis=0),
    }


def save_ref_top5_npz(path: str | Path, data: dict[str, np.ndarray]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, wkeys=data["wkeys"], top5_peds=data["top5_peds"])


def load_ref_top5_map(path: str | Path | None) -> dict[str, set[int]] | None:
    if path is None or not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        wkeys = z["wkeys"]
        top5 = z["top5_peds"]
    return {str(k): set(int(x) for x in row.tolist()) for k, row in zip(wkeys, top5)}


def _safe_mean(vals: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    if mask is None:
        return float(vals.mean()) if vals.size > 0 else None
    if not np.any(mask):
        return None
    return float(vals[mask].mean())


@torch.no_grad()
def evaluate_anc_sup(
    model,
    ds: UntruncatedETHUCYDataset,
    device: str,
    batch_size: int = 32,
    rec_filter: set[str] | None = None,
    ref_top5_map: dict[str, set[int]] | None = None,
    r_lab: float = 1.0,
    near_r: float = 2.0,
    m_cap: int = 16,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Evaluate trajectory accuracy + Stage-1 recall (E1, E2b, E2c) + MC1/MC4/MC5."""
    model.eval()
    sub_ds = FilteredSceneDataset(ds, rec_filter=rec_filter)
    sampler = SceneBatchSampler(sub_ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(sub_ds, batch_sampler=sampler, collate_fn=collate_scenes)

    fixed_off = model.encoder.fixed_offsets.detach().cpu().numpy().astype(np.float64)  # [K, 2]
    all_paths, all_logits, all_past, all_future, all_n_scene = [], [], [], [], []
    all_tracks, all_recs, all_wkeys = [], [], []

    tot_k = tot_zero = tot_pi_self = tot_jacc = 0.0
    tot_cnt = 0
    tot_nonsolo_zero = 0.0
    tot_nonsolo_cnt = 0

    e1_rec_l, e1_val_l = [], []
    e2b_rec_l, e2b_val_l, e2b_s2_l = [], [], []
    e2c_rec_l, e2c_val_l, e2c_s2_l = [], [], []
    mc1_disp_l, mc4_pool_l = [], []
    mc5_rec_l, mc5_val_l = [], []
    anchor_xy_list: list[np.ndarray] = []

    t_steps = np.arange(1, 13, dtype=np.float64)[None, :, None]  # [1, 12, 1]

    for batch in loader:
        past_t = batch["past"].to(device)
        agent_mask_t = batch["agent_mask"].to(device)
        avail_mask_t = batch["avail_mask"].to(device)
        tmask_cpu = batch["target_mask"]
        if not tmask_cpu.any():
            continue

        Y_world, logits, aux = model(past_t, avail_mask_t, agent_mask_t, p_cur=model.encoder.cfg.p_target)

        all_paths.append(Y_world[tmask_cpu.to(device)].cpu().numpy())
        all_logits.append(logits[tmask_cpu.to(device)].cpu().numpy())
        all_past.append(batch["past"][tmask_cpu].numpy())
        all_future.append(batch["future"][tmask_cpu].numpy())

        # Stage-2 sparsity stats (matching train_eval_v22s.py)
        m_nb = aux["m_nb"]
        cnt = int(avail_mask_t.sum().item())
        if cnt > 0:
            if m_nb.shape[2] > 0:
                deg = m_nb.sum(dim=2).to(torch.float32)
                tot_k += float(deg[avail_mask_t].sum().item())
                tot_zero += float((deg[avail_mask_t] == 0).to(torch.float32).sum().item())
                tot_pi_self += float(aux["pi_self"][avail_mask_t].sum().item())
                tot_jacc += float(aux["jaccard_diff"][:, :, 1:][avail_mask_t[:, :, 1:]].sum().item())
                tot_cnt += cnt
                has_pool_av = aux["pool_avail"].any(dim=2) & avail_mask_t
                ns_cnt = int(has_pool_av.sum().item())
                if ns_cnt > 0:
                    tot_nonsolo_zero += float((deg[has_pool_av] == 0).to(torch.float32).sum().item())
                    tot_nonsolo_cnt += ns_cnt
            else:
                tot_zero += float(cnt)
                tot_pi_self += float(cnt)
                tot_cnt += cnt

        pool_idx_cpu = aux["pool_idx"].cpu().numpy()
        pool_val_cpu = aux["pool_valid"].cpu().numpy()
        m_nb_any_cpu = aux["m_nb"].any(dim=-1).cpu().numpy() if aux["m_nb"].shape[2] > 0 else np.zeros_like(pool_val_cpu)
        deltas_cpu = aux["deltas"].cpu().numpy().astype(np.float64)

        past_cpu = batch["past"].numpy().astype(np.float64)
        fut_cpu = batch["future"].numpy().astype(np.float64)
        amask_cpu = batch["agent_mask"].numpy()
        tmask_np = tmask_cpu.numpy()
        ped_ids_cpu = batch["ped_ids"].numpy()
        n_agents_cpu = batch["n_agents"].numpy()
        recs, t0s = batch["recording"], batch["frame_t0"]

        # Precompute per-scene matrices for scenes in this batch that contain targets
        scene_cache: dict[int, tuple] = {}
        b_idx, n_idx = np.where(tmask_np)
        all_n_scene.append(n_agents_cpu[b_idx])

        for bi, ni in zip(b_idx.tolist(), n_idx.tolist()):
            rec, t0 = recs[bi], t0s[bi]
            ped_i = int(ped_ids_cpu[bi, ni])
            wkey = f"{rec}|{t0}|{ped_i}"
            all_tracks.append(f"{rec}|{ped_i}")
            all_recs.append(rec)
            all_wkeys.append(wkey)

            n_sc = int(n_agents_cpu[bi])
            n_others = n_sc - 1

            # MC1 & MC4 apply to all target windows
            d_bi = deltas_cpu[bi, ni]  # [K, 2]
            if model.encoder.cfg.retriever_mode in ("anchor", "fixed_anchor"):
                disp_m = float(np.linalg.norm(d_bi - fixed_off, axis=-1).mean())
            else:
                disp_m = 0.0
            mc1_disp_l.append(disp_m)
            anchor_xy_list.append(d_bi)

            pv_mask = pool_val_cpu[bi, ni]
            mc4_pool_l.append(float(pv_mask.sum()))

            if n_others <= m_cap:
                e1_rec_l.append(0.0); e1_val_l.append(False)
                e2b_rec_l.append(0.0); e2b_val_l.append(False); e2b_s2_l.append(0.0)
                e2c_rec_l.append(0.0); e2c_val_l.append(False); e2c_s2_l.append(0.0)
                mc5_rec_l.append(0.0); mc5_val_l.append(False)
                continue

            if bi not in scene_cache:
                n_a = n_sc
                p_b = past_cpu[bi, :n_a]
                f_b = fut_cpu[bi, :n_a]
                tm_b = tmask_np[bi, :n_a]
                am_b = amask_cpu[bi, :n_a]
                p_t = p_b[:, -1]
                v_t = p_b[:, -1] - p_b[:, -2]
                extrap = p_t[:, None, :] + v_t[:, None, :] * t_steps  # [n_a, 12, 2]
                fut_d = np.linalg.norm(f_b[:, None] - f_b[None, :], axis=-1).min(axis=-1)
                cv_d = np.linalg.norm(extrap[:, None] - extrap[None, :], axis=-1).min(axis=-1)
                euc_d = np.linalg.norm(p_t[:, None] - p_t[None, :], axis=-1)
                scene_cache[bi] = (tm_b, am_b, fut_d, cv_d, euc_d, ped_ids_cpu[bi, :n_a])

            tm_b, am_b, fut_d, cv_d, euc_d, peds_b = scene_cache[bi]
            p_idxs = pool_idx_cpu[bi, ni, pv_mask]
            pool_peds = set(int(ped_ids_cpu[bi, idx]) for idx in p_idxs)
            s2_mask = pv_mask & m_nb_any_cpu[bi, ni]
            s2_idxs = pool_idx_cpu[bi, ni, s2_mask]
            stage2_peds = set(int(ped_ids_cpu[bi, idx]) for idx in s2_idxs)

            others = np.arange(n_sc) != ni

            # E1: both target & min future dist <= r_lab
            e1_mask = others & tm_b & (fut_d[ni] <= r_lab)
            if e1_mask.any():
                e1_set = set(int(peds_b[j]) for j in np.where(e1_mask)[0])
                e1_rec_l.append(len(e1_set & pool_peds) / float(len(e1_set)))
                e1_val_l.append(True)
            else:
                e1_rec_l.append(0.0); e1_val_l.append(False)

            # E2b: REF attention top-5
            if ref_top5_map is not None and wkey in ref_top5_map:
                ref_set = ref_top5_map[wkey]
                denom_b = float(max(len(ref_set), 1))
                e2b_rec_l.append(len(ref_set & pool_peds) / denom_b)
                e2b_s2_l.append(len(ref_set & stage2_peds) / denom_b)
                e2b_val_l.append(True)
            else:
                e2b_rec_l.append(0.0); e2b_s2_l.append(0.0); e2b_val_l.append(False)

            # E2c: obs-only CV 12-step future min dist <= r_lab (all observed agents)
            e2c_mask = others & am_b & (cv_d[ni] <= r_lab)
            if e2c_mask.any():
                e2c_set = set(int(peds_b[j]) for j in np.where(e2c_mask)[0])
                denom_c = float(len(e2c_set))
                e2c_rec_l.append(len(e2c_set & pool_peds) / denom_c)
                e2c_s2_l.append(len(e2c_set & stage2_peds) / denom_c)
                e2c_val_l.append(True)
            else:
                e2c_rec_l.append(0.0); e2c_s2_l.append(0.0); e2c_val_l.append(False)

            # MC5: near agents <= 2.0 m currently (all observed agents)
            mc5_mask = others & am_b & (euc_d[ni] <= near_r)
            if mc5_mask.any():
                mc5_set = set(int(peds_b[j]) for j in np.where(mc5_mask)[0])
                mc5_rec_l.append(len(mc5_set & pool_peds) / float(len(mc5_set)))
                mc5_val_l.append(True)
            else:
                mc5_rec_l.append(0.0); mc5_val_l.append(False)

    paths_np = np.concatenate(all_paths, axis=0)
    logits_np = np.concatenate(all_logits, axis=0)
    past_np = np.concatenate(all_past, axis=0)
    fut_np = np.concatenate(all_future, axis=0)
    n_sc_np = np.concatenate(all_n_scene, axis=0)
    tracks_np = np.array(all_tracks)
    recs_np = np.array(all_recs)
    wkeys_np = np.array(all_wkeys)

    traj_metrics = compute_window_metrics(
        paths_np, logits_np, past_np, fut_np,
        n_sc_np, tracks_np, recs_np, wkeys_np,
    )
    n_others_np = n_sc_np - 1
    dense_mask = n_others_np > m_cap
    stratum_le16 = n_others_np <= 16
    stratum_17_32 = (n_others_np >= 17) & (n_others_np <= 32)
    stratum_gt32 = n_others_np > 32

    recall_metrics: dict[str, np.ndarray] = {
        "window_keys": wkeys_np,
        "tracks": tracks_np,
        "recordings": recs_np,
        "n_others": n_others_np.astype(np.int64),
        "dense": dense_mask,
        "stratum_le16": stratum_le16,
        "stratum_17_32": stratum_17_32,
        "stratum_gt32": stratum_gt32,
        "e1_recall": np.asarray(e1_rec_l, dtype=np.float32),
        "e1_valid": np.asarray(e1_val_l, dtype=bool),
        "e2b_recall": np.asarray(e2b_rec_l, dtype=np.float32),
        "e2b_valid": np.asarray(e2b_val_l, dtype=bool),
        "e2b_stage2_recall": np.asarray(e2b_s2_l, dtype=np.float32),
        "e2c_recall": np.asarray(e2c_rec_l, dtype=np.float32),
        "e2c_valid": np.asarray(e2c_val_l, dtype=bool),
        "e2c_stage2_recall": np.asarray(e2c_s2_l, dtype=np.float32),
        "mc1_disp_m": np.asarray(mc1_disp_l, dtype=np.float32),
        "mc4_pool_size": np.asarray(mc4_pool_l, dtype=np.float32),
        "mc5_near_recall": np.asarray(mc5_rec_l, dtype=np.float32),
        "mc5_valid": np.asarray(mc5_val_l, dtype=bool),
    }

    anchors_np = np.stack(anchor_xy_list, axis=0)  # [W, K, 2]
    denom_t = max(tot_cnt, 1)

    def _traj_block(m: np.ndarray | None) -> dict[str, Any]:
        cnt_m = int(len(wkeys_np)) if m is None else int(m.sum())
        if cnt_m == 0:
            return {"windows": 0}
        return {
            "windows": cnt_m,
            "tracks": int(len(set((tracks_np if m is None else tracks_np[m]).tolist()))),
            "minADE": _safe_mean(traj_metrics["minADE"], m),
            "minFDE": _safe_mean(traj_metrics["minFDE"], m),
            "J_cov": _safe_mean(traj_metrics["J_cov"], m),
            "Top1_FDE": _safe_mean(traj_metrics["Top1_FDE"], m),
            "eff_good_clusters": _safe_mean(traj_metrics["eff_good_clusters"], m),
            "jerk_p95": _safe_mean(traj_metrics["jerk_p95"], m),
        }

    e1v = recall_metrics["e1_valid"]
    e2bv = recall_metrics["e2b_valid"]
    e2cv = recall_metrics["e2c_valid"]
    mc5v = recall_metrics["mc5_valid"]

    summary: dict[str, Any] = {
        "windows": int(len(wkeys_np)),
        "tracks": int(len(set(all_tracks))),
        "dense_windows": int(dense_mask.sum()),
        "overall": _traj_block(None),
        "dense": _traj_block(dense_mask),
        "strata": {
            "le_16": _traj_block(stratum_le16),
            "17_to_32": _traj_block(stratum_17_32),
            "gt_32": _traj_block(stratum_gt32),
        },
        # Top-level aliases for compatibility
        "minADE": float(traj_metrics["minADE"].mean()),
        "minFDE": float(traj_metrics["minFDE"].mean()),
        "Top1_ADE": float(traj_metrics["Top1_ADE"].mean()),
        "Top1_FDE": float(traj_metrics["Top1_FDE"].mean()),
        "J_cov": float(traj_metrics["J_cov"].mean()),
        "J_cont": float(traj_metrics["J_cont"].mean()),
        "eff_good_clusters": float(traj_metrics["eff_good_clusters"].mean()),
        "brier_minFDE": float(traj_metrics["brier_minFDE"].mean()),
        "acc_p95": float(traj_metrics["acc_p95"].mean()),
        "jerk_p95": float(traj_metrics["jerk_p95"].mean()),
        "mean_k_star": float(tot_k / denom_t),
        "zero_nb_rate": float(tot_zero / denom_t),
        "nonsolo_zero_nb_rate": float(tot_nonsolo_zero / max(tot_nonsolo_cnt, 1)),
        "mean_pi_self": float(tot_pi_self / denom_t),
        "mean_jaccard_diff": float(tot_jacc / denom_t),
        "recall_stage1": {
            "E1_valid_windows": int(e1v.sum()),
            "E1_recall": _safe_mean(recall_metrics["e1_recall"], e1v),
            "E2b_valid_windows": int(e2bv.sum()),
            "E2b_recall": _safe_mean(recall_metrics["e2b_recall"], e2bv),
            "E2b_stage2_recall": _safe_mean(recall_metrics["e2b_stage2_recall"], e2bv),
            "E2c_valid_windows": int(e2cv.sum()),
            "E2c_recall": _safe_mean(recall_metrics["e2c_recall"], e2cv),
            "E2c_stage2_recall": _safe_mean(recall_metrics["e2c_stage2_recall"], e2cv),
        },
        "manipulation_checks": {
            "MC1_disp_m_all": float(recall_metrics["mc1_disp_m"].mean()),
            "MC1_disp_m_dense": _safe_mean(recall_metrics["mc1_disp_m"], dense_mask),
            "MC4_pool_size_all": float(recall_metrics["mc4_pool_size"].mean()),
            "MC4_pool_size_dense": _safe_mean(recall_metrics["mc4_pool_size"], dense_mask),
            "MC5_valid_windows": int(mc5v.sum()),
            "MC5_near2m_recall_dense": _safe_mean(recall_metrics["mc5_near_recall"], mc5v),
            "anchor_mean_xy": anchors_np.mean(axis=0).tolist(),
            "anchor_std_xy": anchors_np.std(axis=0).tolist(),
        },
    }
    return traj_metrics, recall_metrics, summary

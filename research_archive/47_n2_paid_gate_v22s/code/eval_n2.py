"""Per-target-window mechanism evaluation (K, Z, Z_hy, Z_hn, S_D1, S_D3, score margins) for EXP-N2-GATE."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from defs_path_keep import MAIN_DEFS, compute_scene_definitions_for_target
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes
from eval_anc_sup import FilteredSceneDataset
from metrics_v21 import turning_hard_mask


def _safe_ratio(num: np.ndarray, den: np.ndarray, mask: np.ndarray) -> float | None:
    d = float(den[mask].sum()) if np.any(mask) else 0.0
    if d <= 0.0:
        return None
    return float(num[mask].sum() / d)


@torch.no_grad()
def evaluate_n2_mech(
    model,
    ds: UntruncatedETHUCYDataset,
    device: str,
    batch_size: int = 32,
    rec_filter: set[str] | None = None,
    compute_scene_defs: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Evaluate target-level mechanism metrics aligned 1:1 with evaluate_anc_sup window order."""
    model.eval()
    sub_ds = FilteredSceneDataset(ds, rec_filter=rec_filter)
    sampler = SceneBatchSampler(sub_ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(sub_ds, batch_sampler=sampler, collate_fn=collate_scenes)

    all_tracks: list[str] = []
    all_recs: list[str] = []
    all_wkeys: list[str] = []
    all_past: list[np.ndarray] = []
    all_fut: list[np.ndarray] = []

    d8_l: list[float] = []
    n_sc_l: list[int] = []
    n_av_l: list[int] = []
    k_sum_l: list[float] = []
    pav_sum_l: list[float] = []
    ns_frames_l: list[int] = []
    ns_zero_frames_l: list[int] = []
    delta_sum_l: list[float] = []
    delta_pos_l: list[int] = []
    delta_cnt_l: list[int] = []

    def_tot: dict[str, list[int]] = {k: [] for k in MAIN_DEFS}
    def_sel: dict[str, list[int]] = {k: [] for k in MAIN_DEFS}
    def_pool: dict[str, list[int]] = {k: [] for k in MAIN_DEFS}

    for batch in loader:
        past_t = batch["past"].to(device)
        agent_mask_t = batch["agent_mask"].to(device)
        avail_mask_t = batch["avail_mask"].to(device)
        tmask_cpu = batch["target_mask"]
        if not tmask_cpu.any():
            continue

        _, _, aux = model(past_t, avail_mask_t, agent_mask_t, p_cur=model.encoder.cfg.p_target)

        all_past.append(batch["past"][tmask_cpu].numpy())
        all_fut.append(batch["future"][tmask_cpu].numpy())

        past_cpu = batch["past"].numpy().astype(np.float64)
        fut_cpu = batch["future"].numpy().astype(np.float64)
        tmask_np = tmask_cpu.numpy()
        ped_ids_cpu = batch["ped_ids"].numpy()
        n_agents_cpu = batch["n_agents"].numpy()
        recs, t0s = batch["recording"], batch["frame_t0"]

        m_nb_cpu = aux["m_nb"].cpu().numpy()
        pav_cpu = aux["pool_avail"].cpu().numpy()
        pidx_cpu = aux["pool_idx"].cpu().numpy()
        pval_cpu = aux["pool_valid"].cpu().numpy()
        av_cpu = avail_mask_t.cpu().numpy()
        s_nb_cpu = aux["s_nb"].cpu().numpy()
        s_self_cpu = aux["s_self"].cpu().numpy()

        b_idx, n_idx = np.where(tmask_np)
        for bi, ni in zip(b_idx.tolist(), n_idx.tolist()):
            rec, t0 = recs[bi], t0s[bi]
            ped_i = int(ped_ids_cpu[bi, ni])
            n_sc = int(n_agents_cpu[bi])
            all_tracks.append(f"{rec}|{ped_i}")
            all_recs.append(rec)
            all_wkeys.append(f"{rec}|{t0}|{ped_i}")

            p_i = past_cpu[bi, ni]
            d8 = float(np.linalg.norm(p_i[-1] - p_i[0]))
            d8_l.append(d8)
            n_sc_l.append(n_sc)

            av_i = av_cpu[bi, ni]  # [T]
            n_av = int(av_i.sum())
            n_av_l.append(n_av)

            m_dim = m_nb_cpu.shape[2]
            if m_dim > 0 and n_av > 0:
                m_i = m_nb_cpu[bi, ni] & pav_cpu[bi, ni]  # [M, T]
                pav_i = pav_cpu[bi, ni]  # [M, T]
                deg_t = m_i.sum(axis=0)  # [T]
                pav_cnt_t = pav_i.sum(axis=0)  # [T]
                has_pool_t = pav_i.any(axis=0) & av_i

                k_sum_l.append(float(deg_t[av_i].sum()))
                pav_sum_l.append(float(pav_cnt_t[av_i].sum()))
                ns_frames_l.append(int(has_pool_t.sum()))
                ns_zero_frames_l.append(int((deg_t[has_pool_t] == 0).sum()))

                slot_av = pav_i & av_i[None, :]
                dcnt = int(slot_av.sum())
                if dcnt > 0:
                    delta_i = (s_nb_cpu[bi, ni] - s_self_cpu[bi, ni][None, :])[slot_av]
                    delta_sum_l.append(float(delta_i.sum()))
                    delta_pos_l.append(int((delta_i > 0.0).sum()))
                    delta_cnt_l.append(dcnt)
                else:
                    delta_sum_l.append(0.0)
                    delta_pos_l.append(0)
                    delta_cnt_l.append(0)
            else:
                k_sum_l.append(0.0)
                pav_sum_l.append(0.0)
                ns_frames_l.append(0)
                ns_zero_frames_l.append(0)
                delta_sum_l.append(0.0)
                delta_pos_l.append(0)
                delta_cnt_l.append(0)

            if compute_scene_defs and (n_sc > 1) and (d8 >= 0.5):
                defs = compute_scene_definitions_for_target(past_cpu[bi, :n_sc], fut_cpu[bi, ni], ni)
                if defs.get("eligible", False):
                    in_pool_agent = np.zeros((n_sc,), dtype=bool)
                    sel_any_agent = np.zeros((n_sc,), dtype=bool)
                    if m_dim > 0:
                        pv = pval_cpu[bi, ni]
                        m_any = (m_nb_cpu[bi, ni] & pav_cpu[bi, ni]).any(axis=-1)
                        idxs_pool = pidx_cpu[bi, ni, pv]
                        in_pool_agent[idxs_pool] = True
                        idxs_sel = pidx_cpu[bi, ni, pv & m_any]
                        sel_any_agent[idxs_sel] = True
                    for dk in MAIN_DEFS:
                        s_mask = defs[dk]
                        def_tot[dk].append(int(s_mask.sum()))
                        def_in_p = int((s_mask & in_pool_agent).sum())
                        def_pool[dk].append(def_in_p)
                        def_sel[dk].append(int((s_mask & sel_any_agent).sum()))
                else:
                    for dk in MAIN_DEFS:
                        def_tot[dk].append(0)
                        def_pool[dk].append(0)
                        def_sel[dk].append(0)
            else:
                for dk in MAIN_DEFS:
                    def_tot[dk].append(0)
                    def_pool[dk].append(0)
                    def_sel[dk].append(0)

    past_np = np.concatenate(all_past, axis=0)
    fut_np = np.concatenate(all_fut, axis=0)
    hard_np = turning_hard_mask(past_np, fut_np)
    d8_np = np.asarray(d8_l, dtype=np.float32)
    nonstat_np = d8_np >= 0.5
    n_av_np = np.asarray(n_av_l, dtype=np.float64)
    k_sum_np = np.asarray(k_sum_l, dtype=np.float64)
    pav_sum_np = np.asarray(pav_sum_l, dtype=np.float64)
    ns_frames_np = np.asarray(ns_frames_l, dtype=np.float64)
    ns_zero_np = np.asarray(ns_zero_frames_l, dtype=np.float64)
    d_sum_np = np.asarray(delta_sum_l, dtype=np.float64)
    d_pos_np = np.asarray(delta_pos_l, dtype=np.float64)
    d_cnt_np = np.asarray(delta_cnt_l, dtype=np.float64)

    mech_arrays: dict[str, np.ndarray] = {
        "window_keys": np.array(all_wkeys),
        "tracks": np.array(all_tracks),
        "recordings": np.array(all_recs),
        "n_scene": np.asarray(n_sc_l, dtype=np.int64),
        "d8": d8_np,
        "nonstat": nonstat_np,
        "hard": hard_np,
        "n_avail_frames": np.asarray(n_av_l, dtype=np.int64),
        "k_sum": k_sum_np.astype(np.float32),
        "pool_av_sum": pav_sum_np.astype(np.float32),
        "ns_frames": np.asarray(ns_frames_l, dtype=np.int64),
        "ns_zero_frames": np.asarray(ns_zero_frames_l, dtype=np.int64),
        "delta_sum": d_sum_np.astype(np.float32),
        "delta_pos_cnt": np.asarray(delta_pos_l, dtype=np.int64),
        "delta_cnt": np.asarray(delta_cnt_l, dtype=np.int64),
    }
    for dk in MAIN_DEFS:
        mech_arrays[f"{dk}_tot"] = np.asarray(def_tot[dk], dtype=np.int64)
        mech_arrays[f"{dk}_pool"] = np.asarray(def_pool[dk], dtype=np.int64)
        mech_arrays[f"{dk}_sel"] = np.asarray(def_sel[dk], dtype=np.int64)

    ns_mask = nonstat_np
    hy_mask = nonstat_np & hard_np
    hn_mask = nonstat_np & (~hard_np)

    z_all = _safe_ratio(ns_zero_np, ns_frames_np, ns_mask)
    z_hy = _safe_ratio(ns_zero_np, ns_frames_np, hy_mask)
    z_hn = _safe_ratio(ns_zero_np, ns_frames_np, hn_mask)
    dz = (z_hn - z_hy) if (z_hn is not None and z_hy is not None) else None

    summary: dict[str, Any] = {
        "windows": int(len(all_wkeys)),
        "nonstat_windows": int(ns_mask.sum()),
        "hard_yes_nonstat_windows": int(hy_mask.sum()),
        "hard_no_nonstat_windows": int(hn_mask.sum()),
        "K_nonstat": _safe_ratio(k_sum_np, n_av_np, ns_mask),
        "pool_av_nonstat": _safe_ratio(pav_sum_np, n_av_np, ns_mask),
        "Z_nonstat": z_all,
        "Z_hy": z_hy,
        "Z_hn": z_hn,
        "delta_Z": dz,
        "delta_mean_nonstat": _safe_ratio(d_sum_np, d_cnt_np, ns_mask),
        "delta_pos_frac_nonstat": _safe_ratio(d_pos_np, d_cnt_np, ns_mask),
    }
    if compute_scene_defs:
        sel_block: dict[str, Any] = {}
        for dk in MAIN_DEFS:
            tot_a = mech_arrays[f"{dk}_tot"].astype(np.float64)
            sel_a = mech_arrays[f"{dk}_sel"].astype(np.float64)
            sel_block[f"S_{dk}_hy"] = _safe_ratio(sel_a, tot_a, hy_mask)
            sel_block[f"S_{dk}_all"] = _safe_ratio(sel_a, tot_a, ns_mask)
            sel_block[f"N_{dk}_hy"] = int(tot_a[hy_mask].sum())
        if sel_block["S_D3_hy"] is not None and sel_block["S_D1_hy"] is not None:
            sel_block["delta_S_hy"] = float(sel_block["S_D3_hy"] - sel_block["S_D1_hy"])
        else:
            sel_block["delta_S_hy"] = None
        summary["scene_defs"] = sel_block

    return mech_arrays, summary

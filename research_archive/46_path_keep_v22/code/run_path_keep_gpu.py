"""EXP-PATH-KEEP GPU inference engine: MC1-MC5 + fast exact Stage-1 cached 32-intervention runner."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

from defs_path_keep import (  # noqa: E402  (ensures torch loads before numpy on Windows)
    DATA_ROOT,
    FOLDS,
    INTERVENTION_NAMES,
    INTV_INDEX,
    MAIN_DEFS,
    OUT_ROOT,
    P44_OUT,
    ROOT,
    build_fold_keep_specs,
    disable_win_throttling,
    verify_mc5,
)
import numpy as np
import torch

SA_DIR = ROOT / "EXP_SELF_AUDIT_20261206"
if str(SA_DIR) not in sys.path:
    sys.path.insert(0, str(SA_DIR))

from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402
from run_self_audit import _canonical_split_meta, build_task_list, load_p42_model, load_p43_model  # noqa: E402

PK_P42_ARMS = ("full_tsa_L1", "M1_free_ste", "R_mirror_prior")
PK_P43_ARM = "M1_v22s_fixanc_M16"


def select_pk_tasks() -> list[dict[str, Any]]:
    all_t = build_task_list()
    wanted = [
        t
        for t in all_t
        if (t["suite"] == "p42" and t["arm"] in PK_P42_ARMS)
        or (t["suite"] == "p43_S_U" and t["arm"] == PK_P43_ARM)
    ]
    assert len(wanted) == 48, f"Expected 48 tasks, got {len(wanted)}"
    return wanted


def _build_batch_keep_and_set(
    scene_idxs: list[int],
    scene_keep: list[dict[str, Any]],
    n_max: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble keep_b [B, N_max, 32, N_max] and set_b [B, N_max, 5, N_max] boolean tensors."""
    b = len(scene_idxs)
    n_intv = len(INTERVENTION_NAMES)
    keep_np = np.ones((b, n_max, n_intv, n_max), dtype=bool)
    set_np = np.zeros((b, n_max, len(MAIN_DEFS), n_max), dtype=bool)
    for bi, s_idx in enumerate(scene_idxs):
        km = scene_keep[s_idx]["keep_mat"]
        sm = scene_keep[s_idx]["set_mat"]
        na = km.shape[0]
        keep_np[bi, :na, :, :na] = km
        set_np[bi, :na, :, :na] = sm
    return torch.from_numpy(keep_np).to(device), torch.from_numpy(set_np).to(device)


@torch.no_grad()
def _stage2_decode_metrics(
    model: Any,
    layer0_args: dict[str, Any],
    z: torch.Tensor,
    p_ref: torch.Tensor,
    R: torch.Tensor,
    t_last: torch.Tensor,
    avail_mask: torch.Tensor,
    agent_mask: torch.Tensor,
    tmask_dev: torch.Tensor,
    future_t: torch.Tensor,
    m_new: torch.Tensor,
    g_new: torch.Tensor,
    is_p42: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run exact Stage-2 encoder layer0 + readout + target-only ART decoder -> (minADE, minFDE, J_cov, beta_nb)."""
    enc = model.encoder
    layer0 = enc.layers[0]
    h0 = layer0_args["h"]
    e0 = layer0_args["e"]
    pool_idx = layer0_args["pool_idx"]
    pool_avail = layer0_args["pool_avail"]
    b, n, _, d_m = h0.shape

    if is_p42:
        h, _, beta_nb, _ = layer0(
            h0,
            e0,
            pool_idx,
            pool_avail,
            g_new,
            m_new,
            layer0_args["s_nb"],
            layer0_args["s_ref"],
            avail_mask,
            sparse_eval=enc.sparse_eval,
        )
    else:
        h, _, beta_nb = layer0(
            h0,
            e0,
            pool_idx,
            pool_avail,
            g_new,
            m_new,
            avail_mask,
            sparse_eval=enc.sparse_eval,
        )

    if enc.cfg.temporal_mode == "temporal_attn_pool":
        num = torch.exp(enc.out_pool_q(h).squeeze(-1).masked_fill(~avail_mask, -1.0e4)) * avail_mask.to(h.dtype)
        denom = num.sum(dim=-1, keepdim=True).clamp(min=1.0e-8)
        h_readout = ((num / denom).unsqueeze(-1) * h).sum(dim=2)
    else:
        h_readout = torch.gather(h, 2, t_last.view(b, n, 1, 1).expand(-1, -1, 1, d_m)).squeeze(2)

    E = enc.out_proj(torch.cat((z, h_readout), dim=-1)) * agent_mask.unsqueeze(-1).to(h.dtype)
    E_t = E[tmask_dev].unsqueeze(1)
    p_t = p_ref[tmask_dev].unsqueeze(1)
    R_t = R[tmask_dev].unsqueeze(1)
    yw_t, _, _ = model.decoder(E_t, (p_t, R_t))  # [M_t, 1, 20, 12, 2]
    yw_t = yw_t.squeeze(1)

    err = torch.linalg.vector_norm(yw_t.to(torch.float64) - future_t.to(torch.float64).unsqueeze(1), dim=-1)  # [M_t, 20, 12]
    ade = err.mean(dim=-1)  # [M_t, 20]
    fde = err[:, :, -1]  # [M_t, 20]
    min_ade = ade.min(dim=-1).values
    min_fde = fde.min(dim=-1).values
    j_cov = ((ade <= 0.2) & (fde <= 0.4)).any(dim=-1).to(torch.float32)
    return min_ade.to(torch.float32), min_fde.to(torch.float32), j_cov, beta_nb


@contextmanager
def _capture_layer0(model: Any, is_p42: bool):
    layer0 = model.encoder.layers[0]
    orig_fwd = layer0.forward
    captured: list[dict[str, Any]] = []

    def wrapped(*args, **kwargs):
        if is_p42:
            h, e, pool_idx, pool_avail, gamma_nb, m_nb, s_nb, s_ref, avail_mask = args[:9]
            captured.append(
                {"h": h, "e": e, "pool_idx": pool_idx, "pool_avail": pool_avail, "gamma_nb": gamma_nb, "m_nb": m_nb, "s_nb": s_nb, "s_ref": s_ref}
            )
        else:
            h, e, pool_idx, pool_avail, gamma_nb, m_nb, avail_mask = args[:7]
            captured.append(
                {"h": h, "e": e, "pool_idx": pool_idx, "pool_avail": pool_avail, "gamma_nb": gamma_nb, "m_nb": m_nb}
            )
        return orig_fwd(*args, **kwargs)

    layer0.forward = wrapped
    try:
        yield captured
    finally:
        layer0.forward = orig_fwd


@torch.no_grad()
def run_all_interventions_for_task(
    model: Any,
    ds: UntruncatedETHUCYDataset,
    canon: dict[str, Any],
    scene_keep: list[dict[str, Any]],
    is_p42: bool,
    device: str,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run I0 + all 32 interventions + MC7 selection rate using exact cached Stage-1 forward."""
    assert len(model.encoder.layers) == 1, "Stage-1 cache requires L=1 encoder"
    model.eval()
    p_cur = float(model.encoder.cfg.p_target)
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)

    n_tot = len(canon["wkeys"])
    n_intv = len(INTERVENTION_NAMES)
    w2c = canon["wkey_to_canon"]

    i0_ade = np.empty((n_tot,), dtype=np.float32)
    i0_fde = np.empty((n_tot,), dtype=np.float32)
    i0_j = np.empty((n_tot,), dtype=np.float32)
    intv_ade = np.empty((n_intv, n_tot), dtype=np.float32)
    intv_fde = np.empty((n_intv, n_tot), dtype=np.float32)
    intv_j = np.empty((n_intv, n_tot), dtype=np.float32)

    # MC7: per-target fraction of S members selected in I0 (at least one timestep), nan if |S|==0
    mc7_sel_rate = np.full((len(MAIN_DEFS), n_tot), np.nan, dtype=np.float32)
    seen = np.zeros((n_tot,), dtype=bool)

    for scene_idxs in sampler:
        batch_list = [ds[s_idx] for s_idx in scene_idxs]
        batch = collate_scenes(batch_list)
        tmask_cpu = batch["target_mask"]
        if not tmask_cpu.any():
            continue

        past = batch["past"].to(device)
        future_t = batch["future"][tmask_cpu].to(device)
        avail_mask = batch["avail_mask"].to(device)
        agent_mask = batch["agent_mask"].to(device)
        tmask_dev = tmask_cpu.to(device)
        n_max = past.shape[1]

        keep_b, set_b = _build_batch_keep_and_set(scene_idxs, scene_keep, n_max, device)

        # Canonical indices for targets in this batch
        b_idx, n_idx = np.where(tmask_cpu.numpy())
        peds = batch["ped_ids"].numpy()[b_idx, n_idx]
        recs, t0s = batch["recording"], batch["frame_t0"]
        c_indices = [w2c[f"{recs[bi]}|{int(t0s[bi])}|{int(ped)}"] for bi, ped in zip(b_idx.tolist(), peds.tolist())]
        seen[c_indices] = True

        # Stage 1 forward once + I0 decode
        with _capture_layer0(model, is_p42) as cap:
            E0, (p_ref, R), aux = model.encoder(past, avail_mask, agent_mask, p_cur=p_cur)
        assert len(cap) == 1
        l0_args = cap[0]

        yw0, _, _ = model.decoder(E0[tmask_dev].unsqueeze(1), (p_ref[tmask_dev].unsqueeze(1), R[tmask_dev].unsqueeze(1)))
        yw0 = yw0.squeeze(1)
        err0 = torch.linalg.vector_norm(yw0.to(torch.float64) - future_t.to(torch.float64).unsqueeze(1), dim=-1)
        ade0 = err0.mean(dim=-1)
        fde0 = err0[:, :, -1]
        i0_ade[c_indices] = ade0.min(dim=-1).values.to(torch.float32).cpu().numpy()
        i0_fde[c_indices] = fde0.min(dim=-1).values.to(torch.float32).cpu().numpy()
        i0_j[c_indices] = ((ade0 <= 0.2) & (fde0 <= 0.4)).any(dim=-1).to(torch.float32).cpu().numpy()

        # MC7: check which pool slots are selected at >=1 timestep in I0
        pool_idx = l0_args["pool_idx"]  # [B, N, M]
        m_nb_orig = l0_args["m_nb"]  # [B, N, M, T]
        gamma_nb_orig = l0_args["gamma_nb"]  # [B, N, M, T]
        pool_avail = l0_args["pool_avail"]  # [B, N, M, T]
        t_steps = m_nb_orig.shape[-1]

        if pool_idx.shape[2] > 0:
            sel_slot = (m_nb_orig & pool_avail).any(dim=-1)  # [B, N, M]
            in_pool_sel = torch.zeros((past.shape[0], n_max, n_max), dtype=torch.bool, device=device)
            in_pool_sel.scatter_(-1, pool_idx.clamp(min=0), sel_slot)
            in_pool_sel_t = in_pool_sel[tmask_dev]  # [M_t, N]
            for d_i in range(len(MAIN_DEFS)):
                sm_t = set_b[:, :, d_i, :][tmask_dev]  # [M_t, N]
                denom = sm_t.sum(dim=-1)  # [M_t]
                num = (sm_t & in_pool_sel_t).sum(dim=-1)
                rates = torch.where(denom > 0, num.to(torch.float32) / denom.clamp(min=1).to(torch.float32), torch.full_like(denom, float("nan"), dtype=torch.float32))
                mc7_sel_rate[d_i, c_indices] = rates.cpu().numpy()

            # Pre-gather keep flags for all 32 interventions at once:
            # keep_b: [B, N, 32, N] -> [B, N, 32, M]
            pidx_exp = pool_idx.clamp(min=0).unsqueeze(2).expand(-1, -1, n_intv, -1)
            slot_keep_all = torch.gather(keep_b, 3, pidx_exp)  # [B, N, 32, M]

            z = aux["z"]
            t_last = aux["t_last"]
            for iv_i in range(n_intv):
                sk = slot_keep_all[:, :, iv_i, :].unsqueeze(-1).expand(-1, -1, -1, t_steps)
                m_new = m_nb_orig & sk
                g_new = gamma_nb_orig * sk.to(gamma_nb_orig.dtype)
                m_a, m_f, j_c, _ = _stage2_decode_metrics(
                    model, l0_args, z, p_ref, R, t_last, avail_mask, agent_mask, tmask_dev, future_t, m_new, g_new, is_p42
                )
                intv_ade[iv_i, c_indices] = m_a.cpu().numpy()
                intv_fde[iv_i, c_indices] = m_f.cpu().numpy()
                intv_j[iv_i, c_indices] = j_c.cpu().numpy()
        else:
            for iv_i in range(n_intv):
                intv_ade[iv_i, c_indices] = i0_ade[c_indices]
                intv_fde[iv_i, c_indices] = i0_fde[c_indices]
                intv_j[iv_i, c_indices] = i0_j[c_indices]

    assert bool(seen.all()), "Missing targets during GPU pass!"
    return {
        "I0_minADE": i0_ade,
        "I0_minFDE": i0_fde,
        "I0_J_cov": i0_j,
        "intv_minADE": intv_ade,
        "intv_minFDE": intv_fde,
        "intv_J_cov": intv_j,
        "mc7_sel_rate": mc7_sel_rate,
    }


@torch.no_grad()
def run_pilot_mc1_to_mc4(tasks_map: dict[str, dict[str, Any]], device: str) -> dict[str, Any]:
    """Run MC1 (spot check 1 ckpt/fold), MC2 (empty remove), MC3 (keep_all=I0, rm_all=I1), MC4 (beta_nb==0 + hook eq)."""
    report: dict[str, Any] = {"MC1": {}, "MC2_MC3_MC4": {}}

    # MC1: 1 checkpoint per fold
    for f in FOLDS:
        tid = f"p42_{f}_full_tsa_L1_s42"
        tk = tasks_map[tid]
        ds = UntruncatedETHUCYDataset(DATA_ROOT, f, "test")
        canon = _canonical_split_meta(ds.scenes)
        sp = build_fold_keep_specs(ds.scenes, f)
        model = load_p42_model(tk["arm"], Path(tk["ckpt_path"]), device)

        # Quick I0 pass using Stage-1 wrapper
        bs = 32
        res_empty = []
        model.eval()
        p_cur = float(model.encoder.cfg.p_target)
        sampler = SceneBatchSampler(ds.scene_sizes, batch_size=bs, seed=0, shuffle=False, bucket_jitter=0)
        w2c = canon["wkey_to_canon"]
        i0_ade = np.empty((len(canon["wkeys"]),), dtype=np.float64)
        i0_fde = np.empty((len(canon["wkeys"]),), dtype=np.float64)
        for s_idxs in sampler:
            b_cpu = collate_scenes([ds[si] for si in s_idxs])
            tmask = b_cpu["target_mask"]
            if not tmask.any():
                continue
            past = b_cpu["past"].to(device)
            fut_t = b_cpu["future"][tmask].to(device)
            av = b_cpu["avail_mask"].to(device)
            am = b_cpu["agent_mask"].to(device)
            td = tmask.to(device)
            E0, (pr, rm), _ = model.encoder(past, av, am, p_cur=p_cur)
            yw, _, _ = model.decoder(E0[td].unsqueeze(1), (pr[td].unsqueeze(1), rm[td].unsqueeze(1)))
            yw = yw.squeeze(1)
            err = torch.linalg.vector_norm(yw.to(torch.float64) - fut_t.to(torch.float64).unsqueeze(1), dim=-1)
            bi_l, ni_l = np.where(tmask.numpy())
            peds = b_cpu["ped_ids"].numpy()[bi_l, ni_l]
            recs, t0s = b_cpu["recording"], b_cpu["frame_t0"]
            ci = [w2c[f"{recs[bi]}|{int(t0s[bi])}|{int(ped)}"] for bi, ped in zip(bi_l.tolist(), peds.tolist())]
            i0_ade[ci] = err.mean(-1).min(-1).values.cpu().numpy()
            i0_fde[ci] = err[:, :, -1].min(-1).values.cpu().numpy()
        del model
        gc.collect()
        torch.cuda.empty_cache()

        with np.load(P44_OUT / "per_run_cache" / f"{tid}.npz") as ref_z:
            ref_ade = float(ref_z["I0_minADE"].mean())
            ref_fde = float(ref_z["I0_minFDE"].mean())
        rel_ade = abs(float(i0_ade.mean()) - ref_ade) / max(ref_ade, 1e-8)
        rel_fde = abs(float(i0_fde.mean()) - ref_fde) / max(ref_fde, 1e-8)
        passed = (rel_ade < 1e-5) and (rel_fde < 1e-5)
        assert passed, f"MC1 failed on {tid}: relADE={rel_ade} relFDE={rel_fde}"
        report["MC1"][f] = {"task_id": tid, "rel_err_minADE": rel_ade, "rel_err_minFDE": rel_fde, "pass": passed}
        print(f"MC1 {tid}: relADE={rel_ade:.2e} relFDE={rel_fde:.2e} PASS", flush=True)

    # MC2, MC3, MC4 on zara02 (full_tsa_L1_s42 and R_mirror_prior_s42)
    ds_z2 = UntruncatedETHUCYDataset(DATA_ROOT, "zara02", "test")
    canon_z2 = _canonical_split_meta(ds_z2.scenes)
    sp_z2 = build_fold_keep_specs(ds_z2.scenes, "zara02")

    for tid in ("p42_zara02_full_tsa_L1_s42", "p42_zara02_R_mirror_prior_s42"):
        tk = tasks_map[tid]
        model = load_p42_model(tk["arm"], Path(tk["ckpt_path"]), device)
        model.eval()
        p_cur = float(model.encoder.cfg.p_target)

        sampler = SceneBatchSampler(ds_z2.scene_sizes, batch_size=32, seed=0, shuffle=False, bucket_jitter=0)
        mc2_diff = 0.0
        mc3_keep_all_ade, mc3_keep_all_fde = [], []
        mc3_rm_all_ade, mc3_rm_all_fde = [], []
        mc3_cidx = []
        mc4_beta_max = 0.0
        mc4_hook_diff = 0.0
        mc4_other_agent_diff = 0.0
        batches_checked = 0
        w2c = canon_z2["wkey_to_canon"]

        for s_idxs in sampler:
            b_cpu = collate_scenes([ds_z2[si] for si in s_idxs])
            tmask = b_cpu["target_mask"]
            if not tmask.any():
                continue
            past = b_cpu["past"].to(device)
            fut_t = b_cpu["future"][tmask].to(device)
            av = b_cpu["avail_mask"].to(device)
            am = b_cpu["agent_mask"].to(device)
            td = tmask.to(device)
            n_max = past.shape[1]

            keep_b, _ = _build_batch_keep_and_set(s_idxs, sp_z2["scene_keep"], n_max, device)
            bi_l, ni_l = np.where(tmask.numpy())
            peds = b_cpu["ped_ids"].numpy()[bi_l, ni_l]
            recs, t0s = b_cpu["recording"], b_cpu["frame_t0"]
            mc3_cidx.extend([w2c[f"{recs[bi]}|{int(t0s[bi])}|{int(ped)}"] for bi, ped in zip(bi_l.tolist(), peds.tolist())])

            with _capture_layer0(model, True) as cap:
                E0, (pr0, rm0), aux0 = model.encoder(past, av, am, p_cur=p_cur)
                yw_full, _, _ = model.decoder(E0[td].unsqueeze(1), (pr0[td].unsqueeze(1), rm0[td].unsqueeze(1)))
                yw_full = yw_full.squeeze(1)
            l0_args = cap[0]
            z0, tl0 = aux0["z"], aux0["t_last"]
            pool_idx = l0_args["pool_idx"]
            m_nb_orig, g_nb_orig = l0_args["m_nb"], l0_args["gamma_nb"]
            t_steps = m_nb_orig.shape[-1]

            # MC2 + MC3 keep_all: empty remove (all keep=True)
            all_true = torch.ones_like(m_nb_orig)
            ma_k, mf_k, _, beta_k = _stage2_decode_metrics(
                model, l0_args, z0, pr0, rm0, tl0, av, am, td, fut_t, m_nb_orig, g_nb_orig, True
            )
            err_full = torch.linalg.vector_norm(yw_full.to(torch.float64) - fut_t.to(torch.float64).unsqueeze(1), dim=-1)
            ade_full = err_full.mean(-1).min(-1).values.to(torch.float32)
            fde_full = err_full[:, :, -1].min(-1).values.to(torch.float32)
            mc2_diff = max(mc2_diff, float((ma_k - ade_full).abs().max().item()), float((mf_k - fde_full).abs().max().item()))
            mc3_keep_all_ade.append(ma_k.cpu().numpy())
            mc3_keep_all_fde.append(mf_k.cpu().numpy())

            # MC3 rm_all: all keep=False
            all_false_m = torch.zeros_like(m_nb_orig)
            all_false_g = torch.zeros_like(g_nb_orig)
            ma_r, mf_r, _, _ = _stage2_decode_metrics(
                model, l0_args, z0, pr0, rm0, tl0, av, am, td, fut_t, all_false_m, all_false_g, True
            )
            mc3_rm_all_ade.append(ma_r.cpu().numpy())
            mc3_rm_all_fde.append(mf_r.cpu().numpy())

            # MC4 on first 2 batches with >=2 agents
            if batches_checked < 2 and pool_idx.shape[2] > 0:
                batches_checked += 1
                iv_kp = INTV_INDEX["Kp_D1"]
                sk_1 = torch.gather(keep_b[:, :, iv_kp, :], 2, pool_idx.clamp(min=0)).unsqueeze(-1).expand(-1, -1, -1, t_steps)
                # Also make a batch-single-row check: mask ONLY row 0 target 0, verify other rows unaffected!
                m_new = m_nb_orig & sk_1
                g_new = g_nb_orig * sk_1.to(g_nb_orig.dtype)
                _, mf_fast, _, beta_fast = _stage2_decode_metrics(
                    model, l0_args, z0, pr0, rm0, tl0, av, am, td, fut_t, m_new, g_new, True
                )
                # Check masked slots have beta_nb == 0
                masked_slots = (~sk_1) & l0_args["pool_avail"]
                if masked_slots.any():
                    mc4_beta_max = max(mc4_beta_max, float(beta_fast[masked_slots].abs().max().item()))

                # Direct full hooked model.forward check on _select_gate
                enc = model.encoder
                orig_sg = enc._select_gate

                def hooked_sg(*sg_args, **sg_kwargs):
                    out = orig_sg(*sg_args, **sg_kwargs)
                    return (out[0] & sk_1, out[1] * sk_1.to(out[1].dtype), *out[2:])

                enc._select_gate = hooked_sg
                try:
                    E_hk, (pr_hk, rm_hk), aux_hk = enc(past, av, am, p_cur=p_cur)
                    yw_hk, _, _ = model.decoder(E_hk[td].unsqueeze(1), (pr_hk[td].unsqueeze(1), rm_hk[td].unsqueeze(1)))
                    yw_hk = yw_hk.squeeze(1)
                finally:
                    enc._select_gate = orig_sg

                err_hk = torch.linalg.vector_norm(yw_hk.to(torch.float64) - fut_t.to(torch.float64).unsqueeze(1), dim=-1)
                mf_hk = err_hk[:, :, -1].min(-1).values.to(torch.float32)
                mc4_hook_diff = max(
                    mc4_hook_diff,
                    float((mf_fast - mf_hk).abs().max().item()),
                    float((beta_fast - aux_hk["beta_nb"]).abs().max().item()),
                )

                # Verify unmasked agents (keep=True everywhere for non-target rows) have beta_nb unchanged
                non_t_mask = am & (~td)
                if non_t_mask.any():
                    mc4_other_agent_diff = max(
                        mc4_other_agent_diff,
                        float((beta_fast[non_t_mask] - aux0["beta_nb"][non_t_mask]).abs().max().item()),
                    )

        del model
        gc.collect()
        torch.cuda.empty_cache()

        perm = np.empty((len(canon_z2["wkeys"]),), dtype=np.int64)
        for out_i, c_i in enumerate(mc3_cidx):
            perm[c_i] = out_i
        ka_fde = np.concatenate(mc3_keep_all_fde)[perm]
        ka_ade = np.concatenate(mc3_keep_all_ade)[perm]
        ra_fde = np.concatenate(mc3_rm_all_fde)[perm]
        ra_ade = np.concatenate(mc3_rm_all_ade)[perm]

        with np.load(P44_OUT / "per_run_cache" / f"{tid}.npz") as ref_z:
            rel_ka_fde = abs(float(ka_fde.mean()) - float(ref_z["I0_minFDE"].mean())) / max(float(ref_z["I0_minFDE"].mean()), 1e-8)
            rel_ka_ade = abs(float(ka_ade.mean()) - float(ref_z["I0_minADE"].mean())) / max(float(ref_z["I0_minADE"].mean()), 1e-8)
            rel_ra_fde = abs(float(ra_fde.mean()) - float(ref_z["I1_minFDE"].mean())) / max(float(ref_z["I1_minFDE"].mean()), 1e-8)
            rel_ra_ade = abs(float(ra_ade.mean()) - float(ref_z["I1_minADE"].mean())) / max(float(ref_z["I1_minADE"].mean()), 1e-8)

        mc2_pass = mc2_diff < 1e-6
        mc3_pass = max(rel_ka_fde, rel_ka_ade, rel_ra_fde, rel_ra_ade) < 1e-5
        mc4_pass = (mc4_beta_max == 0.0) and (mc4_hook_diff < 1e-6) and (mc4_other_agent_diff < 1e-6)
        assert mc2_pass and mc3_pass and mc4_pass, f"MC2-4 failed on {tid}: mc2={mc2_diff} mc3={rel_ka_fde},{rel_ra_fde} mc4={mc4_beta_max},{mc4_hook_diff},{mc4_other_agent_diff}"
        report["MC2_MC3_MC4"][tid] = {
            "mc2_empty_rm_max_abs_diff": mc2_diff,
            "mc2_pass": mc2_pass,
            "mc3_keep_all_rel_err_minADE": rel_ka_ade,
            "mc3_keep_all_rel_err_minFDE": rel_ka_fde,
            "mc3_rm_all_rel_err_minADE": rel_ra_ade,
            "mc3_rm_all_rel_err_minFDE": rel_ra_fde,
            "mc3_pass": mc3_pass,
            "mc4_masked_beta_max_abs": mc4_beta_max,
            "mc4_stage1_cache_vs_hooked_fwd_max_diff": mc4_hook_diff,
            "mc4_unmasked_agent_beta_diff": mc4_other_agent_diff,
            "mc4_pass": mc4_pass,
        }
        print(
            f"PILOT {tid}: MC2={mc2_diff:.2e} MC3=({rel_ka_fde:.2e},{rel_ra_fde:.2e}) "
            f"MC4=(beta={mc4_beta_max:.1e}, eq={mc4_hook_diff:.2e}, other={mc4_other_agent_diff:.2e}) PASS",
            flush=True,
        )
    return report


def main() -> None:
    disable_win_throttling()
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-mc-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    t_start = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT_ROOT / "per_run_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mc5 = verify_mc5()
    print(f"MC5_PASS: {mc5['checks']}", flush=True)

    tasks = select_pk_tasks()
    tasks_map = {t["task_id"]: t for t in tasks}

    mc_path = OUT_ROOT / "MC_PILOT_MC1_MC5.json"
    if args.pilot_mc_only or not (args.resume and mc_path.is_file()):
        pilot_rep = run_pilot_mc1_to_mc4(tasks_map, device)
        pilot_rep["MC5"] = mc5
        mc_path.write_text(json.dumps(pilot_rep, indent=2) + "\n", encoding="utf-8")
        if args.pilot_mc_only:
            print(f"PILOT_COMPLETE in {time.perf_counter()-t_start:.1f}s", flush=True)
            return

    # Prebuild fold datasets + keep masks once per fold
    folds_needed = {
        t["fold"]
        for t in tasks
        if not (args.resume and (cache_dir / f"{t['task_id']}.npz").is_file() and (cache_dir / f"{t['task_id']}.json").is_file())
    }
    fold_cache: dict[str, dict[str, Any]] = {}
    for f in sorted(folds_needed):
        tf = time.perf_counter()
        ds = UntruncatedETHUCYDataset(DATA_ROOT, f, "test")
        canon = _canonical_split_meta(ds.scenes)
        sp = build_fold_keep_specs(ds.scenes, f)
        assert np.array_equal(canon["wkeys"], sp["meta"]["wkeys"]), f"wkey mismatch on {f}"
        fold_cache[f] = {"ds": ds, "canon": canon, "sp": sp}
        print(f"Prepared fold {f} ({len(canon['wkeys'])} targets) in {time.perf_counter()-tf:.2f}s", flush=True)

    for idx, t in enumerate(tasks, 1):
        tid = t["task_id"]
        c_npz = cache_dir / f"{tid}.npz"
        c_json = cache_dir / f"{tid}.json"
        if args.resume and c_npz.is_file() and c_json.is_file():
            meta = json.loads(c_json.read_text(encoding="utf-8"))
            print(f"[{idx:02d}/{len(tasks)}] CACHED {tid} ({meta['elapsed_sec']:.1f}s)", flush=True)
        else:
            t1 = time.perf_counter()
            f = t["fold"]
            fc = fold_cache[f]
            is_p42 = t["suite"] == "p42"
            model = load_p42_model(t["arm"], Path(t["ckpt_path"]), device) if is_p42 else load_p43_model(t["arm"], Path(t["ckpt_path"]), device)
            bs = 16 if (f == "univ" and t["arm"] == "full_tsa_L1") else 32
            res = run_all_interventions_for_task(model, fc["ds"], fc["canon"], fc["sp"]["scene_keep"], is_p42, device, batch_size=bs)
            del model
            gc.collect()
            torch.cuda.empty_cache()

            # Verify I0 matches Phase 44 cache (<1e-5)
            with np.load(P44_OUT / "per_run_cache" / f"{tid}.npz") as ref_z:
                rel_i0_fde = abs(float(res["I0_minFDE"].mean()) - float(ref_z["I0_minFDE"].mean())) / max(float(ref_z["I0_minFDE"].mean()), 1e-8)
            assert rel_i0_fde < 1e-5, f"I0 mismatch on {tid}: {rel_i0_fde}"

            np.savez_compressed(c_npz, **res)
            elap = float(time.perf_counter() - t1)
            meta = {
                "task_id": tid,
                "suite": t["suite"],
                "fold": f,
                "arm": t["arm"],
                "seed": t["seed"],
                "batch_size": bs,
                "i0_rel_err_minFDE": rel_i0_fde,
                "elapsed_sec": elap,
            }
            c_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            print(f"[{idx:02d}/{len(tasks)}] {tid}: I0_rel={rel_i0_fde:.2e} ({elap:.1f}s)", flush=True)

        (OUT_ROOT / "STATUS.json").write_text(
            json.dumps(
                {
                    "status": "RUNNING" if idx < len(tasks) else "INFERENCE_COMPLETE",
                    "completed": idx,
                    "total": len(tasks),
                    "last_task": tid,
                    "elapsed_sec": float(time.perf_counter() - t_start),
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    print(f"ALL_48_INFERENCE_COMPLETE in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

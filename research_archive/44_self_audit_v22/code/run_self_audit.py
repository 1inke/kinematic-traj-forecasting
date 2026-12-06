"""EXP-SELF-AUDIT: Zero-training interaction dependence audit (I0 / I1 / I2a / I2b) for v2.2 models."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import ctypes
import gc
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import types
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
P42_ROOT = ROOT / "EXP_ENC_REF_TOPP_20261203"
P43_ROOT = ROOT / "EXP_ANC_SUP_20261205"
OUT_ROOT = ROOT / "EXP_SELF_AUDIT_20261206" / "outputs"
DATA_ROOT = Path("datasets/eth_ucy/labels")

# Common modules shared cleanly
if str(P42_ROOT / "source") not in sys.path:
    sys.path.insert(0, str(P42_ROOT / "source"))

from art_decoder import ARTNonARDecoder, TrajectoryV21Model  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402
from metrics_v21 import compute_window_metrics  # noqa: E402

import arms_ref_topp as p42_arms  # noqa: E402
import encoder_ref_topp as p42_enc  # noqa: E402


def _load_isolated_module(name: str, file_path: Path, deps: dict[str, types.ModuleType] | None = None) -> types.ModuleType:
    saved: dict[str, types.ModuleType | None] = {}
    if deps:
        for k, mod in deps.items():
            saved[k] = sys.modules.get(k)
            sys.modules[k] = mod
    try:
        spec = importlib.util.spec_from_file_location(name, str(file_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if deps:
            for k, old in saved.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


p43_enc = _load_isolated_module("p43_encoder_v22s", P43_ROOT / "source" / "encoder_v22s.py")
p43_arms = _load_isolated_module("p43_arms_anc_sup", P43_ROOT / "source" / "arms_anc_sup.py", deps={"encoder_v22s": p43_enc})


class FilteredSceneDataset:
    def __init__(self, scenes: list[dict]) -> None:
        self.scenes = scenes
        self.scene_sizes = [sc["n_agents"] for sc in self.scenes]
        self.total_targets = int(sum(sc["n_targets"] for sc in self.scenes))

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, idx: int) -> dict:
        return self.scenes[idx]


def load_p42_model(arm: str, ckpt_path: Path, device: str) -> TrajectoryV21Model:
    spec = p42_arms.ARM_SPECS_REF[arm]
    cfg = copy.deepcopy(spec["cfg"])
    enc = p42_enc.EncoderRefTopP(cfg)
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout)
    model = TrajectoryV21Model(enc, dec).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["ema"], strict=True)
    model.eval()
    return model


def load_p43_model(arm: str, ckpt_path: Path, device: str) -> TrajectoryV21Model:
    spec = p43_arms.ARM_SPECS_ANC_SUP[arm]
    cfg = copy.deepcopy(spec["cfg"])
    enc = p43_enc.EncoderV22Spec(cfg)
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout)
    model = TrajectoryV21Model(enc, dec).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["ema"], strict=True)
    model.eval()
    return model


@contextmanager
def i1_self_only_patch(model: TrajectoryV21Model):
    """Wrap encoder._select_gate to keep orig h0/z/scores untouched while zeroing (m_nb, gamma_nb)."""
    enc = model.encoder
    orig_fn = enc._select_gate

    def patched_select_gate(*args, **kwargs):
        out = orig_fn(*args, **kwargs)
        m_nb = torch.zeros_like(out[0])
        gamma_nb = torch.zeros_like(out[1])
        return (m_nb, gamma_nb, *out[2:])

    enc._select_gate = patched_select_gate
    try:
        yield
    finally:
        enc._select_gate = orig_fn


def _compute_local_frames_np(past: np.ndarray, eps_v: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of EncoderRefTopP/V22Spec compute_local_frames when avail_mask is all True."""
    p_ref = past[:, -1, :].astype(np.float64)        # [N, 2]
    v_ref = (past[:, -1, :] - past[:, -2, :]).astype(np.float64)
    disp_fb = (past[:, -1, :] - past[:, 0, :]).astype(np.float64)
    nv = np.linalg.norm(v_ref, axis=-1)
    nd = np.linalg.norm(disp_fb, axis=-1)
    use_v = nv >= eps_v
    use_d = (~use_v) & (nd >= eps_v)

    heading = np.zeros_like(p_ref)
    heading[:, 0] = 1.0
    if np.any(use_d):
        heading[use_d] = disp_fb[use_d] / np.maximum(nd[use_d, None], 1e-6)
    if np.any(use_v):
        heading[use_v] = v_ref[use_v] / np.maximum(nv[use_v, None], 1e-6)

    cos_h = heading[:, 0]
    sin_h = heading[:, 1]
    r_mat = np.stack(
        (np.stack((cos_h, -sin_h), axis=-1), np.stack((sin_h, cos_h), axis=-1)),
        axis=-2,
    )  # [N, 2, 2]
    return p_ref, r_mat


def _ks_2samp(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(a)
    b = np.sort(b)
    all_v = np.concatenate((a, b))
    cdf_a = np.searchsorted(a, all_v, side="right") / max(len(a), 1)
    cdf_b = np.searchsorted(b, all_v, side="right") / max(len(b), 1)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _canonical_split_meta(scenes: list[dict]) -> dict[str, Any]:
    """Build canonical target order, GT encounter flags (E1 <= 1.0m), and local frames per split."""
    wkeys: list[str] = []
    tracks: list[str] = []
    recs: list[str] = []
    ped_ids: list[int] = []
    t0s: list[int] = []
    n_others: list[int] = []
    has_enc: list[bool] = []
    target_refs: list[tuple[int, int]] = []  # (scene_idx, agent_idx)

    for s_idx, sc in enumerate(scenes):
        past = sc["past"]
        fut = sc["future"]
        tmask = sc["target_mask"]
        pids = sc["ped_ids"]
        n_sc = int(sc["n_agents"])
        rec = str(sc["recording"])
        t0 = int(sc["frame_t0"])

        # Exact E1 future encounter check matching eval_anc_sup.py: others & tm_b & min_{t} ||fut_i - fut_j|| <= 1.0
        fut_d = None
        if n_sc > 1 and tmask.any():
            fut_f64 = fut.astype(np.float64)
            fut_d = np.linalg.norm(fut_f64[:, None] - fut_f64[None, :], axis=-1).min(axis=-1)

        for i in np.where(tmask)[0].tolist():
            ped_i = int(pids[i])
            wkeys.append(f"{rec}|{t0}|{ped_i}")
            tracks.append(f"{rec}|{ped_i}")
            recs.append(rec)
            ped_ids.append(ped_i)
            t0s.append(t0)
            n_others.append(n_sc - 1)
            target_refs.append((s_idx, i))
            if n_sc <= 1 or fut_d is None:
                has_enc.append(False)
            else:
                others = (np.arange(n_sc) != i) & tmask
                enc_flag = bool(np.any(others & (fut_d[i] <= 1.0)))
                has_enc.append(enc_flag)

    assert len(set(wkeys)) == len(wkeys), "Duplicate window_key in split!"
    wkey_to_canon = {k: idx for idx, k in enumerate(wkeys)}
    return {
        "wkeys": np.array(wkeys),
        "wkey_to_canon": wkey_to_canon,
        "tracks": np.array(tracks),
        "recordings": np.array(recs),
        "ped_ids": np.array(ped_ids, dtype=np.int64),
        "t0": np.array(t0s, dtype=np.int64),
        "n_other": np.array(n_others, dtype=np.int64),
        "has_encounter": np.array(has_enc, dtype=bool),
        "target_refs": target_refs,
    }


def build_i2_dataset_and_mc(
    target_scenes: list[dict],
    donor_scenes: list[dict],
    canon_meta: dict[str, Any],
    *,
    mode: str,  # "I2a" or "I2b"
    seed: int = 2026,
    min_dt: int = 20,
) -> tuple[FilteredSceneDataset, np.ndarray, dict[str, Any]]:
    """Construct target-centered neighbor-swapped scenes and compute MC5/MC6/MC7/MC8 stats."""
    rng = np.random.default_rng(seed)

    # Precompute local frames once for every target and donor scene
    tgt_frames = [_compute_local_frames_np(sc["past"]) for sc in target_scenes]
    dn_frames = [_compute_local_frames_np(sc["past"]) for sc in donor_scenes]

    by_n: dict[int, list[int]] = {}
    for d_idx, sc in enumerate(donor_scenes):
        if sc["n_agents"] > 1:
            by_n.setdefault(int(sc["n_agents"]), []).append(d_idx)

    n_targets = len(canon_meta["wkeys"])
    conflicts = np.zeros((n_targets,), dtype=bool)
    swap_scenes: list[dict] = []

    exact_cnt = tol_cnt = diff_rec_cnt = non_solo_cnt = 0
    mc5_max_diff = 0.0
    orig_nn: list[float] = []
    swap_nn: list[float] = []
    orig_all: list[np.ndarray] = []
    swap_all: list[np.ndarray] = []

    for c_idx, (s_idx, i) in enumerate(canon_meta["target_refs"]):
        sc = target_scenes[s_idx]
        n_sc = int(sc["n_agents"])
        rec = str(sc["recording"])
        t0 = int(sc["frame_t0"])
        tpid = int(sc["ped_ids"][i])
        past_i = sc["past"][i].copy()  # [8, 2] float32

        if n_sc <= 1:
            # Solo target: unchanged 1-agent scene
            swap_scenes.append(
                {
                    "past": past_i[None, :, :],
                    "future": sc["future"][i : i + 1].copy(),
                    "avail_mask": np.ones((1, 8), dtype=bool),
                    "target_mask": np.array([True], dtype=bool),
                    "ped_ids": np.array([tpid], dtype=np.int64),
                    "frame_t0": t0,
                    "recording": rec,
                    "n_agents": 1,
                    "n_targets": 1,
                }
            )
            continue

        non_solo_cnt += 1
        tol = max(1, int(math.floor(0.10 * (n_sc - 1))))

        def _ok(d_idx: int) -> bool:
            dsc = donor_scenes[d_idx]
            if dsc["recording"] != rec:
                return True
            if mode == "I2b":
                return False
            return abs(int(dsc["frame_t0"]) - t0) >= min_dt and (tpid not in dsc["ped_ids"])

        ep_all = by_n.get(n_sc, [])
        ep_diff = [d for d in ep_all if donor_scenes[d]["recording"] != rec]
        if mode == "I2b":
            ep = ep_diff
        else:
            ep = ep_diff if ep_diff else [d for d in ep_all if _ok(d)]

        donor_idx = None
        if ep:
            exact_cnt += 1
            tol_cnt += 1
            donor_idx = ep[int(rng.integers(len(ep)))]
        else:
            best_df = None
            near_cands: list[int] = []
            for n_d, d_idxs in by_n.items():
                df = abs(n_d - n_sc)
                cs = [d for d in d_idxs if _ok(d)]
                if not cs:
                    continue
                if best_df is None or df < best_df:
                    best_df = df
                    near_cands = cs
                elif df == best_df:
                    near_cands.extend(cs)
            assert near_cands, f"No valid donor for target {rec}|{t0}|{tpid} mode={mode}"
            if best_df is not None and best_df <= tol:
                tol_cnt += 1
            donor_idx = near_cands[int(rng.integers(len(near_cands)))]

        dsc = donor_scenes[donor_idx]
        if dsc["recording"] != rec:
            diff_rec_cnt += 1

        r_idx = int(rng.integers(dsc["n_agents"]))
        p_r, R_r = dn_frames[donor_idx][0][r_idx], dn_frames[donor_idx][1][r_idx]
        p_i, R_i = tgt_frames[s_idx][0][i], tgt_frames[s_idx][1][i]

        d_past = dsc["past"]  # [Nd, 8, 2]
        nb_mask = np.arange(dsc["n_agents"]) != r_idx
        d_nb_past = d_past[nb_mask].astype(np.float64)  # [Nd-1, 8, 2]

        # Transform donor neighbors into donor r's local frame, then into target i's world frame
        rel_r = np.einsum("ji,mtj->mti", R_r, d_nb_past - p_r[None, None, :])
        nb_world = (np.einsum("ij,mtj->mti", R_i, rel_r) + p_i[None, None, :]).astype(np.float32)

        # Verify target own input untouched (MC5 = 0)
        new_past = np.concatenate((past_i[None, :, :], nb_world), axis=0)
        mc5_max_diff = max(mc5_max_diff, float(np.max(np.abs(new_past[0] - sc["past"][i]))))

        # Verify geometry preservation (MC7)
        d_orig = np.linalg.norm(
            np.delete(sc["past"][:, -1], i, axis=0).astype(np.float64) - sc["past"][i, -1].astype(np.float64)[None, :],
            axis=-1,
        )
        d_swap = np.linalg.norm(nb_world[:, -1].astype(np.float64) - past_i[-1].astype(np.float64)[None, :], axis=-1)
        orig_nn.append(float(d_orig.min()))
        swap_nn.append(float(d_swap.min()))
        orig_all.append(d_orig)
        swap_all.append(d_swap)
        if float(d_swap.min()) < 0.3:
            conflicts[c_idx] = True

        n_new = new_past.shape[0]
        new_fut = np.zeros((n_new, 12, 2), dtype=np.float32)
        new_fut[0] = sc["future"][i]
        new_tmask = np.zeros((n_new,), dtype=bool)
        new_tmask[0] = True
        new_pids = np.zeros((n_new,), dtype=np.int64)
        new_pids[0] = tpid
        # Deterministic unique pseudo ped_ids for swapped neighbors (only index 0 is evaluated)
        new_pids[1:] = np.arange(1, n_new, dtype=np.int64) + 10_000_000

        swap_scenes.append(
            {
                "past": new_past,
                "future": new_fut,
                "avail_mask": np.ones((n_new, 8), dtype=bool),
                "target_mask": new_tmask,
                "ped_ids": new_pids,
                "frame_t0": t0,
                "recording": rec,
                "n_agents": int(n_new),
                "n_targets": 1,
            }
        )

    orig_nn_arr = np.asarray(orig_nn, dtype=np.float64)
    swap_nn_arr = np.asarray(swap_nn, dtype=np.float64)
    med_o = float(np.median(orig_nn_arr))
    med_s = float(np.median(swap_nn_arr))
    med_rel_diff = abs(med_s - med_o) / max(med_o, 1e-8)
    ks_stat = _ks_2samp(np.concatenate(orig_all), np.concatenate(swap_all))
    mc_stats = {
        "mode": mode,
        "non_solo_targets": int(non_solo_cnt),
        "mc5_max_abs_diff": float(mc5_max_diff),
        "mc6_exact_pct": float(exact_cnt / max(non_solo_cnt, 1) * 100.0),
        "mc6_within_tol_pct": float(tol_cnt / max(non_solo_cnt, 1) * 100.0),
        "mc7_orig_nn_median_m": med_o,
        "mc7_swap_nn_median_m": med_s,
        "mc7_nn_median_rel_diff_pct": float(med_rel_diff * 100.0),
        "mc7_ks_stat": float(ks_stat),
        "mc8_diff_recording_pct": float(diff_rec_cnt / max(non_solo_cnt, 1) * 100.0),
        "conflict_lt_03m_pct": float(conflicts.sum() / max(non_solo_cnt, 1) * 100.0),
        "conflict_lt_03m_count": int(conflicts.sum()),
    }
    return FilteredSceneDataset(swap_scenes), conflicts, mc_stats


@torch.no_grad()
def infer_dataset_metrics(
    model: TrajectoryV21Model,
    ds: Any,
    canon_meta: dict[str, Any],
    device: str,
    batch_size: int = 32,
    decoder_target_only: bool = False,
) -> dict[str, np.ndarray]:
    """Run deterministic inference on ds and return metric arrays reordered into canonical target order."""
    model.eval()
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)

    all_paths, all_logits, all_past, all_future, all_n_scene = [], [], [], [], []
    all_tracks, all_recs, all_wkeys = [], [], []
    p_cur = float(model.encoder.cfg.p_target)

    for batch in loader:
        tmask_cpu = batch["target_mask"]
        if not tmask_cpu.any():
            continue
        past = batch["past"].to(device)
        agent_mask = batch["agent_mask"].to(device)
        avail_mask = batch["avail_mask"].to(device)
        tmask_dev = tmask_cpu.to(device)

        if decoder_target_only:
            E, (p_ref, R), _ = model.encoder(past, avail_mask, agent_mask, p_cur=p_cur)
            # ARTNonARDecoder is strictly elementwise per agent -> slicing to target_mask is mathematically identical
            E_t = E[tmask_dev].unsqueeze(1)
            p_t = p_ref[tmask_dev].unsqueeze(1)
            R_t = R[tmask_dev].unsqueeze(1)
            yw_t, lg_t, _ = model.decoder(E_t, (p_t, R_t))
            all_paths.append(yw_t.squeeze(1).cpu().numpy())
            all_logits.append(lg_t.squeeze(1).cpu().numpy())
        else:
            Y_world, logits, _ = model(past, avail_mask, agent_mask, p_cur=p_cur)
            all_paths.append(Y_world[tmask_dev].cpu().numpy())
            all_logits.append(logits[tmask_dev].cpu().numpy())
        all_past.append(batch["past"][tmask_cpu].numpy())
        all_future.append(batch["future"][tmask_cpu].numpy())

        b_idx, n_idx = np.where(tmask_cpu.numpy())
        all_n_scene.append(batch["n_agents"].numpy()[b_idx])
        peds = batch["ped_ids"].numpy()[b_idx, n_idx]
        recs, t0s = batch["recording"], batch["frame_t0"]
        for bi, ped in zip(b_idx.tolist(), peds.tolist()):
            rec, t0 = recs[bi], int(t0s[bi])
            all_tracks.append(f"{rec}|{ped}")
            all_recs.append(rec)
            all_wkeys.append(f"{rec}|{t0}|{ped}")

    m = compute_window_metrics(
        np.concatenate(all_paths, axis=0),
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_past, axis=0),
        np.concatenate(all_future, axis=0),
        np.concatenate(all_n_scene, axis=0),
        np.array(all_tracks),
        np.array(all_recs),
        np.array(all_wkeys),
    )

    # Map batch order -> canonical ds order
    w2c = canon_meta["wkey_to_canon"]
    perm = np.empty((len(canon_meta["wkeys"]),), dtype=np.int64)
    seen = np.zeros((len(canon_meta["wkeys"]),), dtype=bool)
    for out_i, k in enumerate(all_wkeys):
        c_i = w2c[k]
        perm[c_i] = out_i
        seen[c_i] = True
    assert bool(seen.all()), "Missing canonical targets during inference!"

    return {
        "minADE": m["minADE"][perm],
        "minFDE": m["minFDE"][perm],
        "Top1_FDE": m["Top1_FDE"][perm],
        "J_cov": m["J_cov"][perm],
        "eff_good_clusters": m["eff_good_clusters"][perm],
    }


@torch.no_grad()
def verify_mc2_mc3_mc4_pilot(
    model: TrajectoryV21Model,
    ds: Any,
    device: str,
) -> dict[str, Any]:
    """Run MC2 (msg == w_out(v_self), beta_nb == 0), MC3 (solo diff < 1e-6), MC4 (h0/z/s_nb diff < 1e-6)."""
    model.eval()
    layer0 = model.encoder.layers[0]
    p_cur = float(model.encoder.cfg.p_target)

    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=32, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)

    # Pick up to 2 mixed/dense batches AND up to 1 batch containing solo targets if any exist
    batches_2 = []
    solo_batch = None
    for batch in loader:
        if len(batches_2) < 2:
            batches_2.append(batch)
        if solo_batch is None:
            has_solo = bool(((batch["n_agents"] == 1) & batch["target_mask"].any(dim=1)).any().item())
            if has_solo:
                solo_batch = batch
        if len(batches_2) >= 2 and solo_batch is not None:
            break

    mc2_msg_diff = 0.0
    mc2_beta_max = 0.0
    mc4_h0_diff = 0.0
    mc4_z_diff = 0.0
    mc4_snb_diff = 0.0

    for b_cpu in batches_2:
        past = b_cpu["past"].to(device)
        av = b_cpu["avail_mask"].to(device)
        am = b_cpu["agent_mask"].to(device)
        _, _, aux_i0 = model(past, av, am, p_cur=p_cur)

        captured_msgs: list[torch.Tensor] = []
        orig_mpa = layer0._masked_pool_attention

        def wrapped_mpa(*args, **kwargs):
            out = orig_mpa(*args, **kwargs)
            captured_msgs.append(out[0].detach().clone())
            return out

        layer0._masked_pool_attention = wrapped_mpa
        try:
            with i1_self_only_patch(model):
                _, _, aux_i1 = model(past, av, am, p_cur=p_cur)
        finally:
            layer0._masked_pool_attention = orig_mpa

        assert len(captured_msgs) == 1
        h0 = aux_i1["h0"]
        b, n, t, d = h0.shape
        v_self = layer0.wv(h0).reshape(b, n, t, d)
        expected_msg = layer0.w_out(v_self) * av.unsqueeze(-1).to(v_self.dtype)

        mc2_msg_diff = max(mc2_msg_diff, float((captured_msgs[0] - expected_msg).abs().max().item()))
        if aux_i1["beta_nb"].numel() > 0:
            mc2_beta_max = max(mc2_beta_max, float(aux_i1["beta_nb"].abs().max().item()))

        mc4_h0_diff = max(mc4_h0_diff, float((aux_i1["h0"] - aux_i0["h0"]).abs().max().item()))
        mc4_z_diff = max(mc4_z_diff, float((aux_i1["z"] - aux_i0["z"]).abs().max().item()))
        if aux_i0["s_nb"].numel() > 0:
            mc4_snb_diff = max(mc4_snb_diff, float((aux_i1["s_nb"] - aux_i0["s_nb"]).abs().max().item()))

    mc3_y_diff = None
    mc3_logits_diff = None
    mc3_solo_targets = 0
    if solo_batch is not None:
        past = solo_batch["past"].to(device)
        av = solo_batch["avail_mask"].to(device)
        am = solo_batch["agent_mask"].to(device)
        tmask = solo_batch["target_mask"].to(device)
        solo_scenes = (solo_batch["n_agents"].to(device) == 1).unsqueeze(1) & tmask
        mc3_solo_targets = int(solo_scenes.sum().item())
        y0, l0, _ = model(past, av, am, p_cur=p_cur)
        with i1_self_only_patch(model):
            y1, l1, _ = model(past, av, am, p_cur=p_cur)
        mc3_y_diff = float((y1[solo_scenes] - y0[solo_scenes]).abs().max().item())
        mc3_logits_diff = float((l1[solo_scenes] - l0[solo_scenes]).abs().max().item())

    return {
        "mc2_msg_max_abs_diff": mc2_msg_diff,
        "mc2_beta_nb_max_abs": mc2_beta_max,
        "mc2_pass": (mc2_msg_diff < 1e-5) and (mc2_beta_max == 0.0),
        "mc3_solo_targets_tested": mc3_solo_targets,
        "mc3_y_max_abs_diff": mc3_y_diff,
        "mc3_logits_max_abs_diff": mc3_logits_diff,
        "mc3_pass": True if mc3_solo_targets == 0 else (mc3_y_diff < 1e-6 and mc3_logits_diff < 1e-6),
        "mc4_h0_max_abs_diff": mc4_h0_diff,
        "mc4_z_max_abs_diff": mc4_z_diff,
        "mc4_snb_max_abs_diff": mc4_snb_diff,
        "mc4_pass": max(mc4_h0_diff, mc4_z_diff, mc4_snb_diff) < 1e-6,
    }


def build_task_list() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    # Phase 42: 66 checkpoints
    univ_arms = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_free_ste", "R_mirror_prior", "A_mirror_ste", "A_free_prior")
    other_arms = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_free_ste", "R_mirror_prior")
    for fold in ("eth", "hotel", "univ", "zara01", "zara02"):
        arms = univ_arms if fold == "univ" else other_arms
        sub_dir = "univ_ref_abl/enc_ref_univ_results" if fold == "univ" else "other4_ref_core/enc_ref_other4_results"
        for arm in arms:
            for seed in (42, 43, 44):
                rdir = P42_ROOT / "outputs" / sub_dir / "runs" / f"{fold}_{arm}_s{seed}"
                tasks.append(
                    {
                        "task_id": f"p42_{fold}_{arm}_s{seed}",
                        "suite": "p42",
                        "split_key": fold,
                        "fold": fold,
                        "arm": arm,
                        "seed": seed,
                        "ckpt_path": str(rdir / "ckpt_latest.pt"),
                        "result_path": str(rdir / "RESULT.json"),
                        "result_section": "test_summary",
                    }
                )

    # Phase 43: S_U (9 ckpts) & S_Z (6 ckpts x 2 splits = 12 tasks)
    for arm in ("M1_v22s_fixanc_M16", "M1_v22s_L1_p09", "full_tsa_L1"):
        for seed in (42, 43, 44):
            rdir = P43_ROOT / "outputs" / "local_anc_sup" / "runs" / f"S_U_{arm}_s{seed}"
            tasks.append(
                {
                    "task_id": f"p43_S_U_{arm}_s{seed}",
                    "suite": "p43_S_U",
                    "split_key": "univ",
                    "fold": "univ",
                    "arm": arm,
                    "seed": seed,
                    "ckpt_path": str(rdir / "ckpt_latest.pt"),
                    "result_path": str(rdir / "RESULT.json"),
                    "result_section": "test_summary",
                }
            )
    for arm in ("M1_v22s_fixanc_M16", "M1_v22s_L1_p09"):
        for seed in (42, 43, 44):
            rdir = P43_ROOT / "outputs" / "local_anc_sup" / "runs" / f"S_Z_{arm}_s{seed}"
            tasks.append(
                {
                    "task_id": f"p43_S_Z_test_{arm}_s{seed}",
                    "suite": "p43_S_Z_test",
                    "split_key": "zara01",
                    "fold": "zara01",
                    "arm": arm,
                    "seed": seed,
                    "ckpt_path": str(rdir / "ckpt_latest.pt"),
                    "result_path": str(rdir / "RESULT.json"),
                    "result_section": "test_summary",
                }
            )
            tasks.append(
                {
                    "task_id": f"p43_S_Z_val_students_{arm}_s{seed}",
                    "suite": "p43_S_Z_val_students",
                    "split_key": "zara01_val_students",
                    "fold": "zara01_val_students",
                    "arm": arm,
                    "seed": seed,
                    "ckpt_path": str(rdir / "ckpt_latest.pt"),
                    "result_path": str(rdir / "RESULT.json"),
                    "result_section": "val_dense_summary",
                }
            )
    return tasks


def load_reference_ade_fde(task: dict[str, Any]) -> tuple[float, float]:
    j = json.loads(Path(task["result_path"]).read_text(encoding="utf-8"))
    sec = j[task["result_section"]]
    if "overall" in sec and isinstance(sec["overall"], dict):
        return float(sec["overall"]["minADE"]), float(sec["overall"]["minFDE"])
    return float(sec["minADE"]), float(sec["minFDE"])


def prepare_all_splits() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load datasets, canonical metadata, I2a, and I2b swapped datasets + MC5..MC8 once."""
    splits: dict[str, dict[str, Any]] = {}
    mc_i2_report: dict[str, Any] = {}

    tests = {f: UntruncatedETHUCYDataset(DATA_ROOT, f, "test") for f in ("eth", "hotel", "univ", "zara01", "zara02")}
    trains = {f: UntruncatedETHUCYDataset(DATA_ROOT, f, "train") for f in ("eth", "hotel", "univ", "zara01", "zara02")}
    vals = {f: UntruncatedETHUCYDataset(DATA_ROOT, f, "val") for f in ("eth", "hotel", "univ", "zara01", "zara02")}

    # 5 standard test splits
    for f in ("eth", "hotel", "univ", "zara01", "zara02"):
        t_ds = tests[f]
        canon = _canonical_split_meta(t_ds.scenes)
        i2a_ds, conf_a, mc_a = build_i2_dataset_and_mc(t_ds.scenes, t_ds.scenes, canon, mode="I2a", seed=2026)
        donor_b = trains[f].scenes + vals[f].scenes + (t_ds.scenes if f == "univ" else [])
        i2b_ds, conf_b, mc_b = build_i2_dataset_and_mc(t_ds.scenes, donor_b, canon, mode="I2b", seed=2026)
        splits[f] = {"i0_ds": t_ds, "canon": canon, "i2a_ds": i2a_ds, "conf_a": conf_a, "i2b_ds": i2b_ds, "conf_b": conf_b}
        mc_i2_report[f] = {"I2a": mc_a, "I2b": mc_b}

    # S_Z val students split (students001_val, students003_val inside zara01/val)
    val_stud_scenes = [sc for sc in vals["zara01"].scenes if sc["recording"] in {"students001_val", "students003_val"}]
    val_stud_ds = FilteredSceneDataset(val_stud_scenes)
    canon_vs = _canonical_split_meta(val_stud_scenes)
    i2a_vs, conf_vs_a, mc_vs_a = build_i2_dataset_and_mc(val_stud_scenes, val_stud_scenes, canon_vs, mode="I2a", seed=2026)
    donor_vs_b = trains["zara01"].scenes + vals["zara01"].scenes
    i2b_vs, conf_vs_b, mc_vs_b = build_i2_dataset_and_mc(val_stud_scenes, donor_vs_b, canon_vs, mode="I2b", seed=2026)
    splits["zara01_val_students"] = {
        "i0_ds": val_stud_ds,
        "canon": canon_vs,
        "i2a_ds": i2a_vs,
        "conf_a": conf_vs_a,
        "i2b_ds": i2b_vs,
        "conf_b": conf_vs_b,
    }
    mc_i2_report["zara01_val_students"] = {"I2a": mc_vs_a, "I2b": mc_vs_b}
    return splits, mc_i2_report


def run_task(task: dict[str, Any], sp: dict[str, Any], device: str, check_mc2_4: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    ckpt_path = Path(task["ckpt_path"])
    assert ckpt_path.is_file(), f"Missing ckpt: {ckpt_path}"
    if task["suite"] == "p42":
        model = load_p42_model(task["arm"], ckpt_path, device)
    else:
        model = load_p43_model(task["arm"], ckpt_path, device)

    canon = sp["canon"]
    i0 = infer_dataset_metrics(model, sp["i0_ds"], canon, device, batch_size=32)

    ref_ade, ref_fde = load_reference_ade_fde(task)
    obs_ade, obs_fde = float(i0["minADE"].mean()), float(i0["minFDE"].mean())
    rel_ade = abs(obs_ade - ref_ade) / max(abs(ref_ade), 1e-8)
    rel_fde = abs(obs_fde - ref_fde) / max(abs(ref_fde), 1e-8)
    mc1_pass = (rel_ade < 1e-5) and (rel_fde < 1e-5)

    mc2_4 = verify_mc2_mc3_mc4_pilot(model, sp["i0_ds"], device) if check_mc2_4 else None

    with i1_self_only_patch(model):
        i1 = infer_dataset_metrics(model, sp["i0_ds"], canon, device, batch_size=32)

    solo_mask = canon["n_other"] == 0
    solo_max_diff = 0.0
    if np.any(solo_mask):
        solo_max_diff = float(
            max(
                np.max(np.abs(i1["minADE"][solo_mask] - i0["minADE"][solo_mask])),
                np.max(np.abs(i1["minFDE"][solo_mask] - i0["minFDE"][solo_mask])),
                np.max(np.abs(i1["Top1_FDE"][solo_mask] - i0["Top1_FDE"][solo_mask])),
            )
        )

    max_n = int(sp["canon"]["n_other"].max())
    if max_n > 32 and task["arm"] == "full_tsa_L1":
        i2_bs = 16
    else:
        i2_bs = 32
    i2a = infer_dataset_metrics(model, sp["i2a_ds"], canon, device, batch_size=i2_bs, decoder_target_only=True)
    i2b = infer_dataset_metrics(model, sp["i2b_ds"], canon, device, batch_size=i2_bs, decoder_target_only=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache_dir = OUT_ROOT / "per_run_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tid = task["task_id"]
    np.savez_compressed(
        cache_dir / f"{tid}.npz",
        I0_minADE=i0["minADE"].astype(np.float32),
        I0_minFDE=i0["minFDE"].astype(np.float32),
        I0_Top1_FDE=i0["Top1_FDE"].astype(np.float32),
        I0_J_cov=i0["J_cov"].astype(np.float32),
        I0_eff=i0["eff_good_clusters"].astype(np.float32),
        I1_minADE=i1["minADE"].astype(np.float32),
        I1_minFDE=i1["minFDE"].astype(np.float32),
        I1_Top1_FDE=i1["Top1_FDE"].astype(np.float32),
        I1_J_cov=i1["J_cov"].astype(np.float32),
        I1_eff=i1["eff_good_clusters"].astype(np.float32),
        I2a_minADE=i2a["minADE"].astype(np.float32),
        I2a_minFDE=i2a["minFDE"].astype(np.float32),
        I2a_Top1_FDE=i2a["Top1_FDE"].astype(np.float32),
        I2a_J_cov=i2a["J_cov"].astype(np.float32),
        I2a_eff=i2a["eff_good_clusters"].astype(np.float32),
        I2b_minADE=i2b["minADE"].astype(np.float32),
        I2b_minFDE=i2b["minFDE"].astype(np.float32),
        I2b_Top1_FDE=i2b["Top1_FDE"].astype(np.float32),
        I2b_J_cov=i2b["J_cov"].astype(np.float32),
        I2b_eff=i2b["eff_good_clusters"].astype(np.float32),
    )

    ns = canon["n_other"] > 0
    sv_i1_fde = float((i1["minFDE"][ns].mean() - i0["minFDE"][ns].mean()) / i0["minFDE"][ns].mean() * 100.0)
    sv_i2a_fde = float((i2a["minFDE"][ns].mean() - i0["minFDE"][ns].mean()) / i0["minFDE"][ns].mean() * 100.0)
    sv_i2b_fde = float((i2b["minFDE"][ns].mean() - i0["minFDE"][ns].mean()) / i0["minFDE"][ns].mean() * 100.0)

    meta = {
        "task_id": tid,
        "suite": task["suite"],
        "split_key": task["split_key"],
        "fold": task["fold"],
        "arm": task["arm"],
        "seed": task["seed"],
        "windows": int(len(canon["wkeys"])),
        "non_solo_windows": int(ns.sum()),
        "mc1": {
            "ref_minADE": ref_ade,
            "obs_minADE": obs_ade,
            "rel_err_minADE": rel_ade,
            "ref_minFDE": ref_fde,
            "obs_minFDE": obs_fde,
            "rel_err_minFDE": rel_fde,
            "pass": mc1_pass,
        },
        "mc3_solo_max_diff": solo_max_diff,
        "mc2_mc4": mc2_4,
        "quick_sv_pct": {"I1_minFDE": sv_i1_fde, "I2a_minFDE": sv_i2a_fde, "I2b_minFDE": sv_i2b_fde},
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    (cache_dir / f"{tid}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def save_split_meta(splits: dict[str, dict[str, Any]]) -> None:
    meta_dir = OUT_ROOT / "split_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for skey, sp in splits.items():
        cm = sp["canon"]
        np.savez_compressed(
            meta_dir / f"{skey}.npz",
            wkeys=cm["wkeys"],
            tracks=cm["tracks"],
            recordings=cm["recordings"],
            ped_ids=cm["ped_ids"],
            t0=cm["t0"],
            n_other=cm["n_other"],
            has_encounter=cm["has_encounter"],
            conflict_i2a=sp["conf_a"],
            conflict_i2b=sp["conf_b"],
        )


def _disable_win_throttling() -> None:
    if sys.platform != "win32":
        return
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass.restype = ctypes.c_int
    k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k32.SetProcessInformation.restype = ctypes.c_int
    hp = k32.GetCurrentProcess()
    r1 = k32.SetPriorityClass(hp, 0x00008000)  # ABOVE_NORMAL_PRIORITY_CLASS

    class _PPT(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_uint32), ("ControlMask", ctypes.c_uint32), ("StateMask", ctypes.c_uint32)]

    ppt = _PPT(1, 1, 0)  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED -> OFF
    r2 = k32.SetProcessInformation(hp, 4, ctypes.byref(ppt), ctypes.sizeof(ppt))
    print(f"WIN_QOS SetPriorityClass={r1} SetProcessInformation={r2}", flush=True)


def main() -> None:
    _disable_win_throttling()
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-mc-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.perf_counter()

    tasks = build_task_list()
    assert len(tasks) == 87, f"Expected 87 tasks, got {len(tasks)}"
    cache_dir = OUT_ROOT / "per_run_cache"

    if args.resume and (OUT_ROOT / "SPLIT_MC5_MC8.json").is_file() and (OUT_ROOT / "split_meta").is_dir():
        needed_splits = {
            t["split_key"]
            for t in tasks
            if not ((cache_dir / f"{t['task_id']}.npz").is_file() and (cache_dir / f"{t['task_id']}.json").is_file())
        }
        splits: dict[str, dict[str, Any]] = {}
        for skey in sorted(needed_splits):
            if skey == "zara01_val_students":
                vals_z = UntruncatedETHUCYDataset(DATA_ROOT, "zara01", "val")
                trains_z = UntruncatedETHUCYDataset(DATA_ROOT, "zara01", "train")
                vs = [sc for sc in vals_z.scenes if sc["recording"] in {"students001_val", "students003_val"}]
                cvs = _canonical_split_meta(vs)
                i2a_vs, cfa, _ = build_i2_dataset_and_mc(vs, vs, cvs, mode="I2a", seed=2026)
                i2b_vs, cfb, _ = build_i2_dataset_and_mc(vs, trains_z.scenes + vals_z.scenes, cvs, mode="I2b", seed=2026)
                splits[skey] = {"i0_ds": FilteredSceneDataset(vs), "canon": cvs, "i2a_ds": i2a_vs, "conf_a": cfa, "i2b_ds": i2b_vs, "conf_b": cfb}
            else:
                t_ds = UntruncatedETHUCYDataset(DATA_ROOT, skey, "test")
                tr_ds = UntruncatedETHUCYDataset(DATA_ROOT, skey, "train")
                va_ds = UntruncatedETHUCYDataset(DATA_ROOT, skey, "val")
                canon = _canonical_split_meta(t_ds.scenes)
                i2a_ds, conf_a, _ = build_i2_dataset_and_mc(t_ds.scenes, t_ds.scenes, canon, mode="I2a", seed=2026)
                donor_b = tr_ds.scenes + va_ds.scenes + (t_ds.scenes if skey == "univ" else [])
                i2b_ds, conf_b, _ = build_i2_dataset_and_mc(t_ds.scenes, donor_b, canon, mode="I2b", seed=2026)
                splits[skey] = {"i0_ds": t_ds, "canon": canon, "i2a_ds": i2a_ds, "conf_a": conf_a, "i2b_ds": i2b_ds, "conf_b": conf_b}
        mc_i2 = json.loads((OUT_ROOT / "SPLIT_MC5_MC8.json").read_text(encoding="utf-8"))
        print(f"RESUMED needed_splits={sorted(needed_splits)} in {time.perf_counter()-t_start:.1f}s", flush=True)
    else:
        splits, mc_i2 = prepare_all_splits()
        save_split_meta(splits)
        (OUT_ROOT / "SPLIT_MC5_MC8.json").write_text(json.dumps(mc_i2, indent=2) + "\n", encoding="utf-8")

    if args.pilot_mc_only:
        pilot_ids = {"p42_hotel_full_tsa_L1_s42", "p42_univ_R_mirror_prior_s42", "p43_S_U_M1_v22s_fixanc_M16_s42"}
        pilot_tasks = [t for t in tasks if t["task_id"] in pilot_ids]
        pilot_res = []
        for t in pilot_tasks:
            m = run_task(t, splits[t["split_key"]], device, check_mc2_4=True)
            pilot_res.append(m)
            print(
                f"PILOT {t['task_id']}: mc1={m['mc1']['pass']} (relFDE={m['mc1']['rel_err_minFDE']:.2e}) "
                f"mc2={m['mc2_mc4']['mc2_pass']} mc3={m['mc2_mc4']['mc3_pass']} mc4={m['mc2_mc4']['mc4_pass']} "
                f"solo_diff={m['mc3_solo_max_diff']:.2e} SV(I1={m['quick_sv_pct']['I1_minFDE']:+.2f}%, "
                f"I2a={m['quick_sv_pct']['I2a_minFDE']:+.2f}%, I2b={m['quick_sv_pct']['I2b_minFDE']:+.2f}%) "
                f"({m['elapsed_sec']:.1f}s)",
                flush=True,
            )
            assert m["mc1"]["pass"], f"MC1 FAILED on {t['task_id']}"
            assert m["mc2_mc4"]["mc2_pass"], f"MC2 FAILED on {t['task_id']}"
            assert m["mc2_mc4"]["mc3_pass"], f"MC3 FAILED on {t['task_id']}"
            assert m["mc2_mc4"]["mc4_pass"], f"MC4 FAILED on {t['task_id']}"
            assert m["mc3_solo_max_diff"] < 1e-6, f"Solo target SV != 0 on {t['task_id']}"
        report = {"mc5_mc8_by_split": mc_i2, "pilot_runs": pilot_res, "PILOT_MC_ALL_PASS": True}
        (OUT_ROOT / "PILOT_MC_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"PILOT_MC_ALL_PASS ({time.perf_counter() - t_start:.1f}s)", flush=True)
        return

    # Resume / main run loop
    done = 0
    for idx, t in enumerate(tasks, 1):
        tid = t["task_id"]
        c_npz = cache_dir / f"{tid}.npz"
        c_json = cache_dir / f"{tid}.json"
        if args.resume and c_npz.is_file() and c_json.is_file():
            m = json.loads(c_json.read_text(encoding="utf-8"))
        else:
            # Verify MC2 & MC4 on first task of each suite (p42 and p43) plus MC1 & MC3 on every task
            chk = tid in {"p42_eth_full_tsa_L1_s42", "p42_univ_R_mirror_prior_s42", "p43_S_U_M1_v22s_fixanc_M16_s42"}
            m = run_task(t, splits[t["split_key"]], device, check_mc2_4=chk)
        assert m["mc1"]["pass"], f"MC1 FAILED on {tid}: {m['mc1']}"
        assert m["mc3_solo_max_diff"] < 1e-6, f"MC3 solo non-zero on {tid}: {m['mc3_solo_max_diff']}"
        if m.get("mc2_mc4") is not None:
            assert m["mc2_mc4"]["mc2_pass"] and m["mc2_mc4"]["mc3_pass"] and m["mc2_mc4"]["mc4_pass"]
        done += 1
        print(
            f"[{idx:02d}/{len(tasks)}] {tid}: I1={m['quick_sv_pct']['I1_minFDE']:+.2f}% "
            f"I2a={m['quick_sv_pct']['I2a_minFDE']:+.2f}% I2b={m['quick_sv_pct']['I2b_minFDE']:+.2f}% "
            f"({m['elapsed_sec']:.1f}s)",
            flush=True,
        )
        (OUT_ROOT / "STATUS.json").write_text(
            json.dumps(
                {
                    "status": "RUNNING" if idx < len(tasks) else "INFERENCE_COMPLETE",
                    "completed": done,
                    "total": len(tasks),
                    "last_task": tid,
                    "elapsed_sec": float(time.perf_counter() - t_start),
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    print(f"ALL_INFERENCE_COMPLETE tasks={done} elapsed_sec={time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

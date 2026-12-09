"""EXP-CPCB training and evaluation runner (Phase 52: PA-CPCB decoder verification).

Follows Phase 48/49 training protocol identically so A0_R_ART reproduces R_ART (MC8 <= 2%).
Requires Phase 48 code directory on PYTHONPATH (arms_demo_fair, demo_fair_decoder,
encoder_v22s, eth_ucy_untruncated, losses_v2b, metrics_v21).
"""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys
import time

if sys.platform == "win32":
    _lib_bin = Path(sys.executable).parent / "Library" / "bin"
    if _lib_bin.is_dir():
        os.add_dll_directory(str(_lib_bin))
        os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from arms_demo_fair import ARM_SPECS_DEMO_FAIR  # noqa: E402
from demo_fair_decoder import TrajectoryDemoFairModel  # noqa: E402
from encoder_v22s import EncoderV22Spec  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402
from losses_v2b import decoder_v2b_loss  # noqa: E402
from metrics_v21 import compute_window_metrics  # noqa: E402

import cp_codebook_decoder as CPCB  # noqa: E402
import cpcb_checks as CHK  # noqa: E402


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ep, mp in zip(self.module.parameters(), model.parameters()):
            ep.mul_(self.decay).add_(mp.detach(), alpha=1.0 - self.decay)
        for eb, mb in zip(self.module.buffers(), model.buffers()):
            eb.copy_(mb)


def p_schedule(epoch: int, p_target: float, warmup_epochs: int = 5, anneal_epochs: int = 10) -> float:
    if p_target >= 1.0 - 1e-7 or epoch <= warmup_epochs:
        return 1.0
    if epoch <= warmup_epochs + anneal_epochs:
        alpha = float(epoch - warmup_epochs) / float(anneal_epochs)
        return (1.0 - alpha) * 1.0 + alpha * float(p_target)
    return float(p_target)


def soft_schedule(epoch: int, soft_init: float = 0.15, anneal_epochs: int = 10) -> float:
    if soft_init <= 0.0 or epoch > anneal_epochs:
        return 0.0
    return float(soft_init) * max(0.0, 1.0 - float(epoch - 1) / float(anneal_epochs))


def augment_scene_se2(
    past: torch.Tensor,
    future: torch.Tensor,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    b = past.shape[0]
    dev = past.device
    theta = torch.rand((b,), generator=rng, device=dev) * (2.0 * math.pi)
    c, s = torch.cos(theta), torch.sin(theta)
    rot = torch.stack((torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)), dim=-2)
    p_aug = torch.einsum("bij,bntj->bnti", rot, past)
    f_aug = torch.einsum("bij,bntj->bnti", rot, future)
    flip = torch.rand((b,), generator=rng, device=dev) < 0.5
    if flip.any():
        p_aug[flip, ..., 0] = -p_aug[flip, ..., 0]
        f_aug[flip, ..., 0] = -f_aug[flip, ..., 0]
    return p_aug, f_aug


class TrajectoryCPCBModel(nn.Module):
    """Wrapper pairing Phase 48 R_ART EncoderV22Spec with CPCBDecoder."""

    def __init__(self, encoder: EncoderV22Spec, decoder: CPCB.CPCBDecoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        past: torch.Tensor,
        avail_mask: torch.Tensor,
        agent_mask: torch.Tensor,
        *,
        p_cur: float = 0.9,
        target_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        E, frame_info, aux = self.encoder(past, avail_mask, agent_mask, p_cur=p_cur)
        v_ref = CPCB.v_ref_from_aux(aux)
        Y_world, logits, Y_local, extra = self.decoder(E, frame_info, v_ref)
        aux["Y_local"] = Y_local
        aux["dec_extra"] = extra
        return Y_world, logits, aux


def build_cpcb_model_and_spec(arm: str, device: str, seed: int) -> tuple[nn.Module, dict]:
    if arm not in CPCB.ARMS:
        raise ValueError(f"Unknown EXP-CPCB arm: {arm}")
    seed_all(seed)
    base_spec = ARM_SPECS_DEMO_FAIR["R_ART"]
    enc_cfg = copy.deepcopy(base_spec["enc_cfg"])
    if arm == "A0_R_ART":
        dec_cfg = copy.deepcopy(base_spec["dec_cfg"])
        enc = EncoderV22Spec(enc_cfg)
        model = TrajectoryDemoFairModel(enc, dec_cfg).to(device)
        return model, base_spec
    enc = EncoderV22Spec(enc_cfg)
    dec = CPCB.make_decoder(arm)
    model = TrajectoryCPCBModel(enc, dec).to(device)
    return model, base_spec


@torch.no_grad()
def init_codebook_from_train_fold(
    model: nn.Module,
    train_ds: UntruncatedETHUCYDataset,
    device: str,
    seed: int,
    batch_size: int = 64,
) -> dict:
    """Collect TRAIN-fold targets in local frame and initialize CPCB codebook (no test leakage)."""
    if not isinstance(model, TrajectoryCPCBModel) or model.decoder.cfg.head == "free":
        return {}
    model.eval()
    sampler = SceneBatchSampler(train_ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_scenes)
    gt_locs, v_locs, speeds = [], [], []
    dt = model.decoder.cfg.dt
    for batch in loader:
        past = batch["past"].to(device)
        future = batch["future"].to(device)
        avail_mask = batch["avail_mask"].to(device)
        agent_mask = batch["agent_mask"].to(device)
        target_mask = batch["target_mask"].to(device)
        if not target_mask.any():
            continue
        _, frame_info, aux = model.encoder(past, avail_mask, agent_mask, p_cur=model.encoder.cfg.p_target)
        p_ref, R = frame_info
        v_ref = CPCB.v_ref_from_aux(aux)
        v_loc = torch.einsum("bnji,bnj->bni", R, v_ref)
        sp = v_ref.norm(dim=-1) / dt
        gt_loc = torch.einsum("mji,mtj->mti", R[target_mask], future[target_mask] - p_ref[target_mask].unsqueeze(1))
        gt_locs.append(gt_loc.cpu())
        v_locs.append(v_loc[target_mask].cpu())
        speeds.append(sp[target_mask].cpu())
    gt_all = torch.cat(gt_locs, dim=0)
    v_all = torch.cat(v_locs, dim=0)
    sp_all = torch.cat(speeds, dim=0)
    info = model.decoder.init_codebook_(gt_all, v_all, sp_all, seed=seed)
    return info


@torch.no_grad()
def measure_decoder_latency_ms(model: nn.Module, device: str, B: int = 16, N: int = 8) -> float:
    """Measure decoder-only forward latency (ms) at B=16, N=8 (Phase 40 DEC_V2B_EFFICIENCY)."""
    model.eval()
    d = model.encoder.cfg.d_model
    E = torch.randn((B, N, d), device=device)
    p_ref = torch.zeros((B, N, 2), device=device)
    R = torch.eye(2, device=device).view(1, 1, 2, 2).expand(B, N, 2, 2).contiguous()
    v_ref = torch.randn((B, N, 2), device=device) * 0.4
    is_cpcb = isinstance(model, TrajectoryCPCBModel)

    def _call() -> None:
        if is_cpcb:
            model.decoder(E, (p_ref, R), v_ref)
        else:
            model.decoder(E, (p_ref, R))

    for _ in range(20):
        _call()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        _call()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    return float((time.perf_counter() - t0) * 1000.0 / iters)


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    ds: UntruncatedETHUCYDataset,
    device: str,
    batch_size: int = 32,
    *,
    collect_mc: bool = False,
) -> tuple[dict[str, np.ndarray], dict, dict]:
    model.eval()
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)

    is_cpcb = isinstance(model, TrajectoryCPCBModel)
    acc = CHK.EvalAccumulator(model.decoder) if (collect_mc and is_cpcb) else None
    all_speeds_lt_010: list[np.ndarray] = []
    a0_winners: list[np.ndarray] = []

    all_paths, all_logits, all_past, all_future, all_n_scene = [], [], [], [], []
    all_tracks, all_recs, all_wkeys = [], [], []
    tot_k = tot_zero = tot_pi_self = tot_jacc = 0.0
    tot_cnt = 0
    tot_nonsolo_zero = 0.0
    tot_nonsolo_cnt = 0

    for batch in loader:
        past = batch["past"].to(device)
        future = batch["future"].to(device)
        agent_mask = batch["agent_mask"].to(device)
        avail_mask = batch["avail_mask"].to(device)
        target_mask = batch["target_mask"].to(device)
        p_cur = model.encoder.cfg.p_target

        Y_world, logits, aux = model(past, avail_mask, agent_mask, p_cur=p_cur, target_mask=target_mask)
        tmask_cpu = batch["target_mask"]
        if not tmask_cpu.any():
            continue

        all_paths.append(Y_world[target_mask].cpu().numpy())
        all_logits.append(logits[target_mask].cpu().numpy())
        all_past.append(batch["past"][tmask_cpu].numpy())
        all_future.append(batch["future"][tmask_cpu].numpy())

        if collect_mc:
            p_ref_t = aux["p_ref"][target_mask]
            R_t = aux["R"][target_mask]
            gt_local_t = torch.einsum("mji,mtj->mti", R_t, future[target_mask] - p_ref_t.unsqueeze(1))
            if is_cpcb and acc is not None:
                extra = aux["dec_extra"]
                y_local_t = aux["Y_local"][target_mask]
                acc.add(extra, gt_local_t, target_mask, y_local_t)
                all_speeds_lt_010.append((extra["speed"][target_mask] < model.decoder.cfg.gate_v_c).cpu().numpy())
            else:
                y_local_t = aux["dec_tgt"]["Y_local"]
                ade = torch.sqrt(((y_local_t - gt_local_t[:, None]) ** 2).sum(-1) + 1e-8).mean(-1)
                a0_winners.append(ade.argmin(-1).cpu().numpy())

        m_nb = aux["m_nb"]
        cnt = int(avail_mask.sum().item())
        if cnt > 0:
            if m_nb.shape[2] > 0:
                deg = m_nb.sum(dim=2).to(torch.float32)
                tot_k += float(deg[avail_mask].sum().item())
                tot_zero += float((deg[avail_mask] == 0).to(torch.float32).sum().item())
                tot_pi_self += float(aux["pi_self"][avail_mask].sum().item())
                tot_jacc += float(aux["jaccard_diff"][:, :, 1:][avail_mask[:, :, 1:]].sum().item())
                tot_cnt += cnt
                has_pool_av = aux["pool_avail"].any(dim=2) & avail_mask
                ns_cnt = int(has_pool_av.sum().item())
                if ns_cnt > 0:
                    tot_nonsolo_zero += float((deg[has_pool_av] == 0).to(torch.float32).sum().item())
                    tot_nonsolo_cnt += ns_cnt
            else:
                tot_zero += float(cnt)
                tot_pi_self += float(cnt)
                tot_cnt += cnt

        b_idx, n_idx = torch.where(tmask_cpu)
        peds = batch["ped_ids"][b_idx, n_idx].numpy()
        n_sc = batch["n_agents"][b_idx].numpy()
        recs, t0s = batch["recording"], batch["frame_t0"]
        all_n_scene.append(n_sc)
        for bi, ped in zip(b_idx.tolist(), peds.tolist()):
            rec, t0 = recs[bi], t0s[bi]
            all_tracks.append(f"{rec}|{ped}")
            all_recs.append(rec)
            all_wkeys.append(f"{rec}|{t0}|{ped}")

    paths_np = np.concatenate(all_paths, axis=0)
    logits_np = np.concatenate(all_logits, axis=0)
    past_np = np.concatenate(all_past, axis=0)
    fut_np = np.concatenate(all_future, axis=0)
    n_sc_np = np.concatenate(all_n_scene, axis=0)

    if not (np.isfinite(paths_np).all() and np.isfinite(logits_np).all()):
        raise FloatingPointError("Non-finite predictions in evaluate_dataset")

    metrics = compute_window_metrics(
        paths_np, logits_np, past_np, fut_np,
        n_sc_np, np.array(all_tracks), np.array(all_recs), np.array(all_wkeys),
    )

    denom_t = max(tot_cnt, 1)
    summary = {
        "windows": int(len(all_wkeys)),
        "tracks": int(len(set(all_tracks))),
        "minADE": float(metrics["minADE"].mean()),
        "minFDE": float(metrics["minFDE"].mean()),
        "Top1_ADE": float(metrics["Top1_ADE"].mean()),
        "Top1_FDE": float(metrics["Top1_FDE"].mean()),
        "J_cov": float(metrics["J_cov"].mean()),
        "J_cont": float(metrics["J_cont"].mean()),
        "eff_good_clusters": float(metrics["eff_good_clusters"].mean()),
        "brier_minFDE": float(metrics["brier_minFDE"].mean()),
        "acc_p95": float(metrics["acc_p95"].mean()),
        "jerk_p95": float(metrics["jerk_p95"].mean()),
        "mean_k_star": float(tot_k / denom_t),
        "zero_nb_rate": float(tot_zero / denom_t),
        "nonsolo_zero_nb_rate": float(tot_nonsolo_zero / max(tot_nonsolo_cnt, 1)),
        "mean_pi_self": float(tot_pi_self / denom_t),
        "mean_jaccard_diff": float(tot_jacc / denom_t),
    }

    mc_out: dict = {}
    if collect_mc:
        if is_cpcb and acc is not None:
            mc_out.update(CHK.mc_codebook(model.decoder))
            mc_out.update(acc.summary())
            frac_sp = float(np.concatenate(all_speeds_lt_010).mean())
            mc_out["frac_speed_lt_0.10"] = frac_sp
            mc_out["mc4_abs_diff_pp"] = abs(mc_out["frac_alpha_lt_0.5"] - frac_sp) * 100.0
            if hasattr(model.decoder, "dC_gamma"):
                mc_out["dC_gamma"] = float(model.decoder.dC_gamma.detach().cpu().item())
        elif a0_winners:
            w = np.concatenate(a0_winners)
            mc_out["n"] = int(len(w))
            mc_out["modes_ever_winner"] = int(len(np.unique(w)))
            mc_out["winner_entropy_bits"] = float(CHK._entropy(np.bincount(w, minlength=20)))

    return metrics, summary, mc_out


def train_and_eval_cpcb(
    data_root: str | Path,
    out_dir: str | Path,
    *,
    fold: str = "univ",
    arm: str = "A2_full",
    seed: int = 42,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    warmup_p_epochs: int = 5,
    anneal_p_epochs: int = 10,
    device: str = "cuda",
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    res_file = out_path / "RESULT.json"
    if res_file.is_file() and (out_path / "METRICS.npz").is_file():
        return json.loads(res_file.read_bytes())

    t_start = time.perf_counter()
    train_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="train")
    val_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="val")
    test_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="test")

    model, spec = build_cpcb_model_and_spec(arm, device=device, seed=seed)
    cb_init_info = init_codebook_from_train_fold(model, train_ds, device=device, seed=seed)
    cfg = model.encoder.cfg
    ema = ModelEMA(model, decay=0.995)

    is_cpcb = isinstance(model, TrajectoryCPCBModel)
    ib_kwargs = dict(CPCB.ARMS[arm].get("ib", {})) if is_cpcb else {}
    use_cal_mc9 = bool(
        is_cpcb
        and ib_kwargs.get("use_cal", True)
        and hasattr(model.decoder, "pmean_head")
        and model.decoder.cfg.sigma_mode != "off"
    )

    sampler = SceneBatchSampler(train_ds.scene_sizes, batch_size=batch_size, seed=seed, shuffle=True, bucket_jitter=2)
    steps_per_epoch = max(len(sampler), 1)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch * 2, max(total_steps // 10, 1))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    aug_rng = torch.Generator(device=device).manual_seed(seed + 17)

    lam_anc = float(spec["lam_anc"])
    w_cls = float(spec["w_cls"])
    w_ts = float(spec["w_ts"])
    w_m = float(spec["w_m"])
    soft_init = float(spec["soft_init"])

    enc_params = int(sum(p.numel() for p in model.encoder.parameters()))
    dec_params = int(sum(p.numel() for p in model.decoder.parameters()))
    n_params = int(sum(p.numel() for p in model.parameters()))

    history: list[dict] = []
    mc9_samples: list[dict] = []
    global_step = 0

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        sampler.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_scenes)

        p_cur = p_schedule(epoch, cfg.p_target, warmup_p_epochs, anneal_p_epochs)
        soft_cur = soft_schedule(epoch, soft_init=soft_init, anneal_epochs=10)

        ep_loss = ep_v2b = ep_ib = 0.0
        ep_steps = 0

        for batch in loader:
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            agent_mask = batch["agent_mask"].to(device)
            avail_mask = batch["avail_mask"].to(device)
            target_mask = batch["target_mask"].to(device)
            if not target_mask.any():
                continue

            past_aug, fut_aug = augment_scene_se2(past, future, aug_rng)
            Y_world, logits, aux = model(past_aug, avail_mask, agent_mask, p_cur=p_cur, target_mask=target_mask)

            loss_v2b, detail = decoder_v2b_loss(
                model, Y_world, logits, aux, fut_aug, target_mask, agent_mask,
                lam_anc=lam_anc, w_cls=w_cls, w_ts=w_ts, w_m=w_m, soft_weight=soft_cur,
            )
            if is_cpcb:
                extra = aux["dec_extra"]
                loss_ib, ib_logs = CPCB.ib_losses(
                    model.decoder, extra, aux, fut_aug, target_mask, **ib_kwargs
                )
                loss = loss_v2b + loss_ib
            else:
                loss_ib = loss_v2b * 0.0
                ib_logs = {}
                loss = loss_v2b

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {global_step}: {detail}, {ib_logs}")

            # MC9: every 200 steps record gradient norm on pmean_head from WTA vs weighted L_cal
            if use_cal_mc9 and (global_step % 200 == 0):
                extra = aux["dec_extra"]
                s_t = extra["sigma"][target_mask]
                p_ref_t, R_t = aux["p_ref"][target_mask], aux["R"][target_mask]
                gt_loc_t = torch.einsum("mji,mtj->mti", R_t, fut_aug[target_mask] - p_ref_t.unsqueeze(1))
                e_t = gt_loc_t[:, -1] - extra["P_mean"][target_mask][:, model.decoder.end_row]
                lam_cal_val = float(ib_kwargs.get("lam_cal", 0.1))
                l_cal_t = lam_cal_val * (e_t.abs() / s_t + torch.log(s_t)).sum(-1).mean()
                gn = CHK.grad_norms_on_pmean(model.decoder, loss_v2b, l_cal_t)
                if gn:
                    ratio = gn["gnorm_pmean_cal"] / max(gn["gnorm_pmean_wta"], 1e-12)
                    mc9_samples.append({
                        "step": global_step,
                        "epoch": epoch,
                        "gnorm_pmean_wta": gn["gnorm_pmean_wta"],
                        "gnorm_pmean_cal": gn["gnorm_pmean_cal"],
                        "ratio_cal_to_wta": float(ratio),
                    })

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 5.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            ema.update(model)

            ep_loss += float(loss.detach().item())
            ep_v2b += float(detail["total"])
            ep_ib += float(ib_logs.get("ib_total", 0.0))
            ep_steps += 1
            global_step += 1

        row = {
            "epoch": epoch,
            "loss": float(ep_loss / max(ep_steps, 1)),
            "v2b": float(ep_v2b / max(ep_steps, 1)),
            "ib": float(ep_ib / max(ep_steps, 1)),
            "epoch_sec": float(time.perf_counter() - ep_t0),
        }
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            _, val_sum, _ = evaluate_dataset(ema.module, val_ds, device=device, batch_size=batch_size, collect_mc=False)
            row["val_minADE"] = val_sum["minADE"]
            row["val_minFDE"] = val_sum["minFDE"]
            row["val_J_cov"] = val_sum["J_cov"]
        history.append(row)

    test_metrics, test_sum, mc_checks = evaluate_dataset(
        ema.module, test_ds, device=device, batch_size=batch_size, collect_mc=True
    )
    dec_lat_ms = measure_decoder_latency_ms(ema.module, device=device, B=16, N=8)

    m_file = out_path / "METRICS.npz"
    np.savez_compressed(m_file, **test_metrics)
    metrics_sha = sha256(m_file.read_bytes()).hexdigest()

    mc9_summary = {}
    if mc9_samples:
        ratios = [x["ratio_cal_to_wta"] for x in mc9_samples]
        mc9_summary = {
            "n_samples": len(mc9_samples),
            "ratio_median": float(np.median(ratios)),
            "ratio_max": float(np.max(ratios)),
            "frac_gt_10": float(np.mean([r > 10.0 for r in ratios])),
            "flagged_gt_10": bool(np.mean([r > 10.0 for r in ratios]) > 0.25),
            "first_step": mc9_samples[0],
            "last_step": mc9_samples[-1],
        }

    result = {
        "status": "PASS",
        "study": "EXP-CPCB-V22S",
        "fold": fold,
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "enc_params": enc_params,
        "dec_params": dec_params,
        "n_params": n_params,
        "decoder_latency_ms_b16_n8": dec_lat_ms,
        "codebook_init": cb_init_info,
        "test_summary": test_sum,
        "mc_checks": mc_checks,
        "mc9_grad_norms": mc9_summary,
        "metrics_npz_sha256": metrics_sha,
        "history": history,
        "elapsed_sec": float(time.perf_counter() - t_start),
    }
    res_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    res = train_and_eval_cpcb(
        args.data, args.out, fold=args.fold, arm=args.arm, seed=args.seed,
        epochs=args.epochs, batch_size=args.batch_size, device=args.device,
    )
    ts = res["test_summary"]
    print(
        f"CPCB_RUN_DONE {args.fold} {args.arm} s{args.seed}: "
        f"minADE={ts['minADE']:.4f} minFDE={ts['minFDE']:.4f} J_cov={ts['J_cov']:.4f} "
        f"lat={res['decoder_latency_ms_b16_n8']:.3f}ms ({res['elapsed_sec']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()

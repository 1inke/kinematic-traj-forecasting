"""EXP-BZ-NOISE training and evaluation runner (Phase 54).

Implements §9.3 on top of Phase 53 train_eval_bzopt.py:
  - ART arms via TrajectoryDemoFairModel (Phase 48/52 exact)
  - Bezier arms via TrajectoryBZModel + bezier_decoder_v3
  - Per-scene observation noise (add_obs_noise, independent NOISE_SEED_OFFSET=7919)
  - BIWI re-weighting (ReweightedSceneBatchSampler) for *_W15
  - MC-N1 (sel frac, static_acc_rms, eval first-10-batch input SHA-256), MC-N2 (gate_w_mean_by_group),
    MC-W (per-epoch share), MC-H/L (folding equiv & T4 latency), init_out_rms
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

import bezier_decoder_v3 as V3  # noqa: E402
import bzn_train_utils as U  # noqa: E402
import cp_codebook_decoder as CPCB  # noqa: E402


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


def augment_scene_se2(past: torch.Tensor, future: torch.Tensor, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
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


class TrajectoryBZModel(nn.Module):
    def __init__(self, encoder: EncoderV22Spec, decoder: V3.BezierFreeDecoderV3) -> None:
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
        vb = V3.velocity_bank(aux["P"], avail_mask, aux["t_last"])
        Y_world, logits, Y_local, extra = self.decoder(E, frame_info, vb)
        aux["Y_local"] = Y_local
        aux["dec_extra"] = extra
        return Y_world, logits, aux


def build_bzn_model(arm: str, device: str, seed: int) -> tuple[nn.Module, dict, dict]:
    spec = U.arm_spec(arm)
    seed_all(seed)
    base_spec = ARM_SPECS_DEMO_FAIR["R_ART"]
    enc_cfg = copy.deepcopy(base_spec["enc_cfg"])
    if spec["dec"] == "art":
        model = TrajectoryDemoFairModel(EncoderV22Spec(enc_cfg), copy.deepcopy(base_spec["dec_cfg"])).to(device)
    else:
        model = TrajectoryBZModel(EncoderV22Spec(enc_cfg), V3.make_decoder(spec["cfg"])).to(device)
    return model, base_spec, spec


def _entropy_bits(c: np.ndarray) -> float:
    p = c / max(c.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


@torch.no_grad()
def measure_latencies(model: nn.Module, device: str, B: int = 16, N: int = 8) -> dict:
    model.eval()
    d = model.encoder.cfg.d_model
    E = torch.randn((B, N, d), device=device)
    p_ref = torch.randn((B, N, 2), device=device)
    th = torch.rand((B, N), device=device) * (2.0 * math.pi)
    R = torch.stack((torch.stack((torch.cos(th), -torch.sin(th)), -1),
                     torch.stack((torch.sin(th), torch.cos(th)), -1)), -2)

    def _bench(fn) -> float:
        for _ in range(20):
            fn()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 100
        for _ in range(iters):
            fn()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        return float((time.perf_counter() - t0) * 1000.0 / iters)

    if not isinstance(model, TrajectoryBZModel):
        lat_u = _bench(lambda: model.decoder(E, (p_ref, R)))
        return {"lat_unfolded_ms": lat_u}

    P_rand = torch.randn((B, N, 8, 2), device=device)
    av_ones = torch.ones((B, N, 8), dtype=torch.bool, device=device)
    t_last = torch.full((B, N), 7, dtype=torch.long, device=device)
    vb = V3.velocity_bank(P_rand, av_ones, t_last)
    dec_u = model.decoder
    dec_f = dec_u.folded()
    Yw_u, lg_u, _, _ = dec_u(E, (p_ref, R), vb)
    Yw_f, lg_f, _ = dec_f(E, (p_ref, R), vb)
    return {
        "fold_equiv_maxabs": float((Yw_u - Yw_f).abs().max().item()),
        "fold_equiv_logits_maxabs": float((lg_u - lg_f).abs().max().item()),
        "lat_unfolded_ms": _bench(lambda: dec_u(E, (p_ref, R), vb)),
        "lat_folded_ms": _bench(lambda: dec_f(E, (p_ref, R), vb)),
    }


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    ds: UntruncatedETHUCYDataset,
    device: str,
    batch_size: int = 32,
    *,
    collect_checks: bool = False,
) -> tuple[dict[str, np.ndarray], dict, dict]:
    model.eval()
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)

    is_bz = isinstance(model, TrajectoryBZModel)
    all_paths, all_logits, all_past, all_future, all_n_scene = [], [], [], [], []
    all_tracks, all_recs, all_wkeys = [], [], []
    all_sg, gate_ws, winners = [], [], []
    eval_hasher = sha256()

    for bi_idx, batch in enumerate(loader):
        if collect_checks and bi_idx < 10:
            eval_hasher.update(batch["past"].numpy().tobytes())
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
        past_t = batch["past"][tmask_cpu].numpy()
        all_past.append(past_t)
        all_future.append(batch["future"][tmask_cpu].numpy())

        if collect_checks:
            v_last_w = past_t[:, -1] - past_t[:, -2]
            all_sg.append(U.speed_group(v_last_w))

            p_ref_t = aux["p_ref"][target_mask]
            R_t = aux["R"][target_mask]
            gt_loc_t = torch.einsum("mji,mtj->mti", R_t, future[target_mask] - p_ref_t.unsqueeze(1))
            y_loc_t = aux["Y_local"][target_mask] if is_bz else aux["dec_tgt"]["Y_local"]
            ade = torch.sqrt(((y_loc_t - gt_loc_t[:, None]) ** 2).sum(-1) + 1e-8).mean(-1)
            winners.append(ade.argmin(-1).cpu().numpy())

            if is_bz and aux["dec_extra"].get("gate_w") is not None:
                gate_ws.append(aux["dec_extra"]["gate_w"][target_mask].cpu().numpy())

        b_idx, n_idx = torch.where(tmask_cpu)
        peds = batch["ped_ids"][b_idx, n_idx].numpy()
        n_sc = batch["n_agents"][b_idx].numpy()
        recs, t0s = batch["recording"], batch["frame_t0"]
        all_n_scene.append(n_sc)
        for bi, ped in zip(b_idx.tolist(), peds.tolist()):
            rec, t0 = recs[bi], t0s[bi]
            all_tracks.append(f"{rec}:{ped}")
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
    if collect_checks:
        sg_np = np.concatenate(all_sg, axis=0)
        metrics["speed_group"] = sg_np
        if gate_ws:
            metrics["gate_w"] = np.concatenate(gate_ws, axis=0).astype(np.float32)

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
    }

    checks: dict = {}
    if collect_checks:
        w_cat = np.concatenate(winners)
        checks = {
            "n": int(len(w_cat)),
            "eval_first10_sha256": eval_hasher.hexdigest(),
            "modes_ever_winner": int(len(np.unique(w_cat))),
            "winner_entropy_bits": _entropy_bits(np.bincount(w_cat, minlength=20)),
        }
        if gate_ws:
            gw = np.concatenate(gate_ws, axis=0)
            sg = np.concatenate(all_sg, axis=0)
            gw_ent = -(gw * np.log2(np.clip(gw, 1e-12, 1.0))).sum(axis=-1)
            checks["gate_w_mean"] = [float(x) for x in gw.mean(axis=0)]
            checks["gate_entropy_mean"] = float(gw_ent.mean())
            checks["frac_gate_max_ge_0.95"] = float((gw.max(axis=-1) >= 0.95).mean())
            by_grp = {}
            for g_id, g_name in ((0, "static"), (1, "slow"), (2, "moving")):
                m = sg == g_id
                if m.any():
                    by_grp[g_name] = [float(x) for x in gw[m].mean(axis=0)]
            m_ss = (sg == 0) | (sg == 1)
            if m_ss.any():
                by_grp["static_plus_slow"] = [float(x) for x in gw[m_ss].mean(axis=0)]
            checks["gate_w_mean_by_group"] = by_grp
    return metrics, summary, checks


def train_and_eval_bzn(
    data_root: str | Path,
    out_dir: str | Path,
    *,
    fold: str = "hotel",
    arm: str = "C3_N1",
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

    model, base_spec, spec = build_bzn_model(arm, device=device, seed=seed)
    is_bz = spec["dec"] == "bz"
    cfg = model.encoder.cfg
    ema = ModelEMA(model, decay=0.995)

    if spec["share"] > 0:
        sampler = U.ReweightedSceneBatchSampler(
            train_ds.scene_sizes, U.is_biwi_scene(train_ds.scenes),
            spec["share"], batch_size, seed=seed, bucket_jitter=2,
        )
    else:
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
    noise_gen = torch.Generator(device=device).manual_seed(seed + U.NOISE_SEED_OFFSET)

    lam_anc = float(base_spec["lam_anc"])
    w_cls = float(base_spec["w_cls"])
    w_ts = float(base_spec["w_ts"])
    w_m = float(base_spec["w_m"])
    soft_init = float(base_spec["soft_init"])

    enc_params = int(sum(p.numel() for p in model.encoder.parameters()))
    dec_params = int(sum(p.numel() for p in model.decoder.parameters()))
    n_params = int(sum(p.numel() for p in model.parameters()))

    history: list[dict] = []
    mc_n1_logs: list[dict] = []
    mc_w_shares: list[float] = []
    init_out_rms: float | None = None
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
            clean = past_aug
            past_aug, sel = U.add_obs_noise(past_aug, avail_mask, agent_mask, spec["sigma"], U.NOISE_P, noise_gen)
            if spec["sigma"] > 0.0 and (global_step % 200 == 0):
                rms_base = U.static_acc_rms(clean, avail_mask, agent_mask, sel)
                mc_n1_logs.append({
                    "step": global_step,
                    "frac": float(sel.float().mean().item()),
                    "rms_sel": U.static_acc_rms(past_aug, avail_mask, agent_mask, sel, clean_past=clean),
                    "rms_unsel": U.static_acc_rms(past_aug, avail_mask, agent_mask, ~sel, clean_past=clean),
                    "rms_base": rms_base,
                    "rms_expected": U.expected_static_rms(rms_base, spec["sigma"]) if math.isfinite(rms_base) else float("nan"),
                })

            Y_world, logits, aux = model(past_aug, avail_mask, agent_mask, p_cur=p_cur, target_mask=target_mask)
            if init_out_rms is None and is_bz:
                init_out_rms = float(aux["Y_local"][target_mask].detach().pow(2).mean().sqrt().item())

            loss_v2b, detail = decoder_v2b_loss(
                model, Y_world, logits, aux, fut_aug, target_mask, agent_mask,
                lam_anc=lam_anc, w_cls=w_cls, w_ts=w_ts, w_m=w_m, soft_weight=soft_cur,
            )
            loss = loss_v2b
            ib_val = 0.0
            if is_bz:
                loss_ib, ib_logs = CPCB.ib_losses(
                    model.decoder, aux["dec_extra"], aux, fut_aug, target_mask, **spec["ib_kw"]
                )
                loss = loss + loss_ib
                ib_val = float(ib_logs.get("ib_total", 0.0))

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {global_step}: {detail}")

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
            ep_ib += ib_val
            ep_steps += 1
            global_step += 1

        if spec["share"] > 0:
            mc_w_shares.append(float(sampler.last_share))

        row = {
            "epoch": epoch,
            "loss": float(ep_loss / max(ep_steps, 1)),
            "v2b": float(ep_v2b / max(ep_steps, 1)),
            "ib": float(ep_ib / max(ep_steps, 1)),
            "epoch_sec": float(time.perf_counter() - ep_t0),
        }
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            _, val_sum, _ = evaluate_dataset(ema.module, val_ds, device=device, batch_size=batch_size, collect_checks=False)
            row["val_minADE"] = val_sum["minADE"]
            row["val_minFDE"] = val_sum["minFDE"]
            row["val_J_cov"] = val_sum["J_cov"]
        history.append(row)

    test_metrics, test_sum, bz_checks = evaluate_dataset(
        ema.module, test_ds, device=device, batch_size=batch_size, collect_checks=True
    )
    bz_checks.update(measure_latencies(ema.module, device=device, B=16, N=8))
    if init_out_rms is not None:
        bz_checks["init_out_rms"] = init_out_rms
    if mc_n1_logs:
        fracs = [x["frac"] for x in mc_n1_logs]
        rs = [x["rms_sel"] for x in mc_n1_logs if math.isfinite(x["rms_sel"])]
        ru = [x["rms_unsel"] for x in mc_n1_logs if math.isfinite(x["rms_unsel"])]
        rb = [x["rms_base"] for x in mc_n1_logs if math.isfinite(x["rms_base"])]
        re_ = [x["rms_expected"] for x in mc_n1_logs if math.isfinite(x["rms_expected"])]
        bz_checks["mc_n1"] = {
            "n_samples": len(mc_n1_logs),
            "frac_mean": float(np.mean(fracs)),
            "rms_sel_mean": float(np.mean(rs)) if rs else None,
            "rms_unsel_mean": float(np.mean(ru)) if ru else None,
            "rms_base_mean": float(np.mean(rb)) if rb else None,
            "rms_expected_mean": float(np.mean(re_)) if re_ else None,
        }
    if mc_w_shares:
        bz_checks["mc_w_share"] = {
            "mean": float(np.mean(mc_w_shares)),
            "min": float(np.min(mc_w_shares)),
            "max": float(np.max(mc_w_shares)),
            "steps_per_epoch": int(steps_per_epoch),
        }

    m_file = out_path / "METRICS.npz"
    np.savez_compressed(m_file, **test_metrics)
    metrics_sha = sha256(m_file.read_bytes()).hexdigest()

    result = {
        "status": "PASS",
        "study": "EXP-BZ-NOISE-V22S",
        "fold": fold,
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "sigma": spec["sigma"],
        "share": spec["share"],
        "enc_params": enc_params,
        "dec_params": dec_params,
        "n_params": n_params,
        "test_summary": test_sum,
        "bz_checks": bz_checks,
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
    res = train_and_eval_bzn(
        args.data, args.out, fold=args.fold, arm=args.arm, seed=args.seed,
        epochs=args.epochs, batch_size=args.batch_size, device=args.device,
    )
    ts = res["test_summary"]
    print(
        f"BZN_RUN_DONE {args.fold} {args.arm} s{args.seed}: "
        f"minADE={ts['minADE']:.4f} minFDE={ts['minFDE']:.4f} J_cov={ts['J_cov']:.4f} ({res['elapsed_sec']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()

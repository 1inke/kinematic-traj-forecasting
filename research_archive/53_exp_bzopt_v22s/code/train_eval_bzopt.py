"""EXP-BZ-OPT training and evaluation runner (Phase 53: Bezier Free-Head Center & Parameterization).

Identical encoder, loss (L_v2b + I-B vel/dir), data, schedule, and seeds to Phase 52 A1B_free_IB.
Requires Phase 48 code directory + cp_codebook_decoder.py on PYTHONPATH.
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
from scipy.stats import spearmanr  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from arms_demo_fair import ARM_SPECS_DEMO_FAIR  # noqa: E402
from encoder_v22s import EncoderV22Spec  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402
from losses_v2b import decoder_v2b_loss  # noqa: E402
from metrics_v21 import compute_window_metrics  # noqa: E402

import bezier_decoder_v2 as BZ  # noqa: E402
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
    def __init__(self, encoder: EncoderV22Spec, decoder: BZ.BezierFreeDecoderV2) -> None:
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
        vb = BZ.velocity_bank(aux["P"], avail_mask, aux["t_last"])
        Y_world, logits, Y_local, extra = self.decoder(E, frame_info, vb)
        aux["Y_local"] = Y_local
        aux["dec_extra"] = extra
        return Y_world, logits, aux


def build_bz_model(arm: str, device: str, seed: int) -> tuple[TrajectoryBZModel, dict]:
    if arm not in BZ.ARMS:
        raise ValueError(f"Unknown EXP-BZ-OPT arm: {arm}")
    seed_all(seed)
    spec = ARM_SPECS_DEMO_FAIR["R_ART"]
    enc = EncoderV22Spec(copy.deepcopy(spec["enc_cfg"]))
    dec = BZ.make_decoder(arm)
    return TrajectoryBZModel(enc, dec).to(device), spec


def _entropy_bits(c: np.ndarray) -> float:
    p = c / max(c.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


@torch.no_grad()
def measure_decoder_latencies_and_fold_equiv(model: TrajectoryBZModel, device: str, B: int = 16, N: int = 8) -> dict:
    """MC-G: verify folded equivalence <= 1e-4 m and measure unfolded vs folded latency on GPU."""
    model.eval()
    d = model.encoder.cfg.d_model
    E = torch.randn((B, N, d), device=device)
    p_ref = torch.randn((B, N, 2), device=device)
    th = torch.rand((B, N), device=device) * (2.0 * math.pi)
    R = torch.stack((torch.stack((torch.cos(th), -torch.sin(th)), -1),
                     torch.stack((torch.sin(th), torch.cos(th)), -1)), -2)
    P_rand = torch.randn((B, N, 8, 2), device=device)
    av_ones = torch.ones((B, N, 8), dtype=torch.bool, device=device)
    t_last = torch.full((B, N), 7, dtype=torch.long, device=device)
    vb = BZ.velocity_bank(P_rand, av_ones, t_last)

    dec_unfold = model.decoder
    dec_fold = dec_unfold.folded()
    Yw_u, lg_u, _, _ = dec_unfold(E, (p_ref, R), vb)
    Yw_f, lg_f, _ = dec_fold(E, (p_ref, R), vb)
    equiv_y = float((Yw_u - Yw_f).abs().max().item())
    equiv_lg = float((lg_u - lg_f).abs().max().item())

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

    lat_u = _bench(lambda: dec_unfold(E, (p_ref, R), vb))
    lat_f = _bench(lambda: dec_fold(E, (p_ref, R), vb))
    return {
        "fold_equiv_maxabs": equiv_y,
        "fold_equiv_logits_maxabs": equiv_lg,
        "lat_unfolded_ms": lat_u,
        "lat_folded_ms": lat_f,
    }


@torch.no_grad()
def evaluate_dataset(
    model: TrajectoryBZModel,
    ds: UntruncatedETHUCYDataset,
    device: str,
    batch_size: int = 32,
    *,
    collect_checks: bool = False,
) -> tuple[dict[str, np.ndarray], dict, dict]:
    model.eval()
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)

    all_paths, all_logits, all_past, all_future, all_n_scene = [], [], [], [], []
    all_tracks, all_recs, all_wkeys = [], [], []
    all_last_speed, all_gt_mean_speed = [], []
    gate_ws, dmu_norms, cen_errs, cv_errs, scales, speeds_chk, winners = [], [], [], [], [], [], []
    resid_zero_max = 0.0

    dt = model.decoder.cfg.dt
    T_pred = model.decoder.cfg.pred_len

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

        if collect_checks:
            ex = aux["dec_extra"]
            p_ref_t = aux["p_ref"][target_mask]
            R_t = aux["R"][target_mask]
            gt_loc_t = torch.einsum("mji,mtj->mti", R_t, future[target_mask] - p_ref_t.unsqueeze(1))
            y_loc_t = aux["Y_local"][target_mask]
            ade = torch.sqrt(((y_loc_t - gt_loc_t[:, None]) ** 2).sum(-1) + 1e-8).mean(-1)
            winners.append(ade.argmin(-1).cpu().numpy())

            sp_t = ex["speed"][target_mask].cpu().numpy()
            speeds_chk.append(sp_t)
            all_last_speed.append(sp_t)

            # gt mean speed (m/s) over 12 future steps from p_ref
            gt_steps = torch.diff(torch.nn.functional.pad(gt_loc_t, (0, 0, 1, 0)), dim=1)
            gt_sp = (gt_steps.norm(dim=-1).mean(dim=-1) / dt).cpu().numpy()
            all_gt_mean_speed.append(gt_sp)

            cv_end = float(T_pred) * ex["v_last_local"][target_mask]
            cv_errs.append((gt_loc_t[:, -1] - cv_end).norm(dim=-1).cpu().numpy())

            pm_end = ex["P_mean"][target_mask][:, model.decoder.end_row]
            cen_errs.append((gt_loc_t[:, -1] - pm_end).norm(dim=-1).cpu().numpy())

            if ex["gate_w"] is not None:
                gate_ws.append(ex["gate_w"][target_mask].cpu().numpy())
            if ex["dmu"] is not None:
                dmu_end = ex["dmu"][target_mask][:, model.decoder.end_row]
                dmu_norms.append(dmu_end.norm(dim=-1).cpu().numpy())
                r_mean = float(ex["resid"][target_mask].mean(dim=1).abs().max().item())
                resid_zero_max = max(resid_zero_max, r_mean)
            if ex["scale"] is not None:
                scales.append(ex["scale"][target_mask].squeeze(-1).cpu().numpy())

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
    if collect_checks:
        metrics["last_speed_mps"] = np.concatenate(all_last_speed, axis=0).astype(np.float32)
        metrics["gt_mean_speed_mps"] = np.concatenate(all_gt_mean_speed, axis=0).astype(np.float32)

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

    bz_checks: dict = {}
    if collect_checks:
        w_cat = np.concatenate(winners)
        cv_err_m = float(np.concatenate(cv_errs).mean())
        cen_err_m = float(np.concatenate(cen_errs).mean())
        bz_checks = {
            "n": int(len(w_cat)),
            "modes_ever_winner": int(len(np.unique(w_cat))),
            "winner_entropy_bits": _entropy_bits(np.bincount(w_cat, minlength=model.decoder.cfg.num_modes)),
            "cv_last_end_err_mean_m": cv_err_m,
            "center_end_err_mean_m": cen_err_m,
            "center_over_cv": float(cen_err_m / max(cv_err_m, 1e-12)),
            "top1_over_cv": float(summary["Top1_FDE"] / max(cv_err_m, 1e-12)),
        }
        if gate_ws:
            gw = np.concatenate(gate_ws, axis=0)
            gw_ent = -(gw * np.log2(np.clip(gw, 1e-12, 1.0))).sum(axis=-1)
            bz_checks["gate_w_mean"] = [float(x) for x in gw.mean(axis=0)]
            bz_checks["gate_entropy_mean"] = float(gw_ent.mean())
            bz_checks["frac_gate_max_ge_0.95"] = float((gw.max(axis=-1) >= 0.95).mean())
        if dmu_norms:
            bz_checks["dmu_end_norm_mean_m"] = float(np.concatenate(dmu_norms).mean())
            bz_checks["resid_zero_mean_max"] = float(resid_zero_max)
        if scales:
            sc = np.concatenate(scales)
            sp = np.concatenate(speeds_chk)
            bz_checks["scale_mean"] = float(sc.mean())
            bz_checks["scale_std"] = float(sc.std())
            bz_checks["spearman_scale_speed"] = float(spearmanr(sc, sp).correlation)
    return metrics, summary, bz_checks


def train_and_eval_bzopt(
    data_root: str | Path,
    out_dir: str | Path,
    *,
    fold: str = "univ",
    arm: str = "C5_gate_center",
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

    model, spec = build_bz_model(arm, device=device, seed=seed)
    cfg = model.encoder.cfg
    ema = ModelEMA(model, decay=0.995)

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
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        sampler.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_scenes)

        p_cur = p_schedule(epoch, cfg.p_target, warmup_p_epochs, anneal_p_epochs)
        soft_cur = soft_schedule(epoch, soft_init=soft_init, anneal_epochs=10)

        ep_loss = ep_v2b = ep_ib = ep_vel = ep_dir = 0.0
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
            loss_ib, ib_logs = CPCB.ib_losses(
                model.decoder, aux["dec_extra"], aux, fut_aug, target_mask, **BZ.IB_KW
            )
            loss = loss_v2b + loss_ib
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {detail}, {ib_logs}")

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
            ep_vel += float(ib_logs.get("vel", 0.0))
            ep_dir += float(ib_logs.get("dir", 0.0))
            ep_steps += 1

        row = {
            "epoch": epoch,
            "loss": float(ep_loss / max(ep_steps, 1)),
            "v2b": float(ep_v2b / max(ep_steps, 1)),
            "ib": float(ep_ib / max(ep_steps, 1)),
            "vel": float(ep_vel / max(ep_steps, 1)),
            "dir": float(ep_dir / max(ep_steps, 1)),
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
    fold_lat = measure_decoder_latencies_and_fold_equiv(ema.module, device=device, B=16, N=8)
    bz_checks.update(fold_lat)

    m_file = out_path / "METRICS.npz"
    np.savez_compressed(m_file, **test_metrics)
    metrics_sha = sha256(m_file.read_bytes()).hexdigest()

    result = {
        "status": "PASS",
        "study": "EXP-BZ-OPT-V22S",
        "fold": fold,
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "enc_params": enc_params,
        "dec_params": dec_params,
        "n_params": n_params,
        "basis_shape": list(model.decoder.B.shape),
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
    res = train_and_eval_bzopt(
        args.data, args.out, fold=args.fold, arm=args.arm, seed=args.seed,
        epochs=args.epochs, batch_size=args.batch_size, device=args.device,
    )
    ts = res["test_summary"]
    bc = res["bz_checks"]
    print(
        f"BZOPT_RUN_DONE {args.fold} {args.arm} s{args.seed}: "
        f"minADE={ts['minADE']:.4f} minFDE={ts['minFDE']:.4f} Top1/CV={bc['top1_over_cv']:.3f} "
        f"lat_u={bc['lat_unfolded_ms']:.3f}ms lat_f={bc['lat_folded_ms']:.3f}ms ({res['elapsed_sec']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()

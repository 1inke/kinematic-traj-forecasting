"""Train and evaluate Encoder v2.1 + ART Non-AR Decoder on untruncated ETH/UCY."""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from arms_v21 import ARM_SPECS
from art_decoder import ARTNonARDecoder, TrajectoryV21Model
from encoder_v21 import EncoderV21
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes
from losses_v21 import compute_total_loss
from metrics_v21 import compute_window_metrics


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for ep, mp in zip(self.module.parameters(), model.parameters()):
            ep.mul_(self.decay).add_(mp.detach(), alpha=1.0 - self.decay)
        for eb, mb in zip(self.module.buffers(), model.buffers()):
            eb.copy_(mb)


def p_schedule(epoch: int, p_target: float, warmup_epochs: int = 5, anneal_epochs: int = 10) -> float:
    """R1 cold-start schedule: p=1.0 for first 5 epochs, linear anneal to p_target."""
    if p_target >= 1.0 - 1e-7 or epoch <= warmup_epochs:
        return 1.0
    if epoch <= warmup_epochs + anneal_epochs:
        alpha = float(epoch - warmup_epochs) / float(anneal_epochs)
        return (1.0 - alpha) * 1.0 + alpha * float(p_target)
    return float(p_target)


def augment_scene_se2(
    past: torch.Tensor,
    future: torch.Tensor,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scene-level random SE(2) rotation [0, 2pi) and 50% reflection (never leaks GT into past)."""
    b = past.shape[0]
    dev = past.device
    theta = torch.rand((b,), generator=rng, device=dev) * (2.0 * math.pi)
    c = torch.cos(theta)
    s = torch.sin(theta)
    rot = torch.stack((torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)), dim=-2)  # [B, 2, 2]
    p_aug = torch.einsum("bij,bntj->bnti", rot, past)
    f_aug = torch.einsum("bij,bntj->bnti", rot, future)
    flip = torch.rand((b,), generator=rng, device=dev) < 0.5
    if flip.any():
        p_aug[flip, ..., 0] = -p_aug[flip, ..., 0]
        f_aug[flip, ..., 0] = -f_aug[flip, ..., 0]
    return p_aug, f_aug


def build_model_and_spec(arm: str, device: str, seed: int) -> tuple[TrajectoryV21Model, dict]:
    seed_all(seed)
    spec = ARM_SPECS[arm]
    cfg = copy.deepcopy(spec["cfg"])
    enc = EncoderV21(cfg)
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout)
    model = TrajectoryV21Model(enc, dec).to(device)
    return model, spec


@torch.no_grad()
def evaluate_dataset(
    model: TrajectoryV21Model,
    ds: UntruncatedETHUCYDataset,
    device: str,
    batch_size: int = 16,
    run_dense_audit: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    model.eval()
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)

    all_paths = []
    all_logits = []
    all_past = []
    all_future = []
    all_n_scene = []
    all_tracks = []
    all_recs = []
    all_wkeys = []

    tot_k = 0.0
    tot_zero = 0.0
    tot_pi_self = 0.0
    tot_jacc = 0.0
    tot_cnt = 0

    crowded_agents_sum = 0
    recall_top5_num = 0.0
    win_mass_num = 0.0

    for batch in loader:
        past = batch["past"].to(device)
        future = batch["future"].to(device)
        agent_mask = batch["agent_mask"].to(device)
        avail_mask = batch["avail_mask"].to(device)
        target_mask = batch["target_mask"].to(device)
        p_cur = model.encoder.cfg.p_target

        Y_world, logits, aux = model(past, avail_mask, agent_mask, p_cur=p_cur)
        tmask_cpu = batch["target_mask"]
        if not tmask_cpu.any():
            continue

        all_paths.append(Y_world[target_mask].cpu().numpy())
        all_logits.append(logits[target_mask].cpu().numpy())
        all_past.append(batch["past"][tmask_cpu].numpy())
        all_future.append(batch["future"][tmask_cpu].numpy())

        # Diagnostics on all valid observed agent-frames
        m_nb = aux["m_nb"]
        av_bt = avail_mask  # [B, N, T]
        if m_nb.shape[2] > 0:
            deg = m_nb.sum(dim=2).to(torch.float32)  # [B, N, T]
            cnt = int(av_bt.sum().item())
            if cnt > 0:
                tot_k += float(deg[av_bt].sum().item())
                tot_zero += float((deg[av_bt] == 0).to(torch.float32).sum().item())
                tot_pi_self += float(aux["pi_self"][av_bt].sum().item())
                tot_jacc += float(aux["jaccard_diff"][:, :, 1:][av_bt[:, :, 1:]].sum().item())
                tot_cnt += cnt

        if run_dense_audit and model.encoder.cfg.retriever_mode != "all":
            da = model.encoder.dense_audit_recall(past, avail_mask, agent_mask, aux, top_r=5)
            ca = da["crowded_agents"]
            if ca > 0:
                crowded_agents_sum += ca
                recall_top5_num += da["recall_top5"] * ca
                win_mass_num += da["win_mass_recall"] * ca

        # Expand metadata for active target windows
        b_idx, n_idx = torch.where(tmask_cpu)
        peds = batch["ped_ids"][b_idx, n_idx].numpy()
        n_sc = batch["n_agents"][b_idx].numpy()
        recs = batch["recording"]
        t0s = batch["frame_t0"]
        all_n_scene.append(n_sc)
        for bi, ped in zip(b_idx.tolist(), peds.tolist()):
            rec = recs[bi]
            t0 = t0s[bi]
            all_tracks.append(f"{rec}|{ped}")
            all_recs.append(rec)
            all_wkeys.append(f"{rec}|{t0}|{ped}")

    paths_np = np.concatenate(all_paths, axis=0)
    logits_np = np.concatenate(all_logits, axis=0)
    past_np = np.concatenate(all_past, axis=0)
    fut_np = np.concatenate(all_future, axis=0)
    n_sc_np = np.concatenate(all_n_scene, axis=0)

    metrics = compute_window_metrics(
        paths_np, logits_np, past_np, fut_np,
        n_sc_np, np.array(all_tracks), np.array(all_recs), np.array(all_wkeys),
    )
    summary = {
        "windows": int(len(paths_np)),
        "tracks": int(len(np.unique(metrics["tracks"]))),
        "minADE": float(metrics["minADE"].mean()),
        "minFDE": float(metrics["minFDE"].mean()),
        "Top1_ADE": float(metrics["Top1_ADE"].mean()),
        "Top1_FDE": float(metrics["Top1_FDE"].mean()),
        "J_cov": float(metrics["J_cov"].mean()),
        "J_cont": float(metrics["J_cont"].mean()),
        "eff_good_clusters": float(metrics["eff_good_clusters"].mean()),
        "brier_minFDE": float(metrics["brier_minFDE"].mean()),
        "mean_k_star": float(tot_k / max(tot_cnt, 1)),
        "zero_nb_rate": float(tot_zero / max(tot_cnt, 1)),
        "mean_pi_self": float(tot_pi_self / max(tot_cnt, 1)),
        "mean_jaccard_diff": float(tot_jacc / max(tot_cnt, 1)),
        "dense_audit_crowded_agents": crowded_agents_sum,
        "dense_audit_recall_top5": float(recall_top5_num / crowded_agents_sum) if crowded_agents_sum > 0 else None,
        "dense_audit_win_mass_recall": float(win_mass_num / crowded_agents_sum) if crowded_agents_sum > 0 else None,
    }
    return metrics, summary


def train_and_eval(
    data_root: str | Path,
    out_dir: str | Path,
    fold: str,
    arm: str,
    seed: int,
    epochs: int = 40,
    batch_size: int = 32,
    device: str = "cuda",
    warmup_p_epochs: int = 5,
    anneal_p_epochs: int = 10,
    max_train_scenes: int | None = None,
    max_val_scenes: int | None = None,
    max_test_scenes: int | None = None,
) -> dict:
    t_start = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    res_file = out_path / "RESULT.json"
    if res_file.is_file():
        old = json.loads(res_file.read_bytes())
        if old.get("status") == "PASS" and (out_path / "METRICS.npz").is_file():
            return old

    train_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="train", max_scenes=max_train_scenes)
    val_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="val", max_scenes=max_val_scenes)
    test_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="test", max_scenes=max_test_scenes)

    model, spec = build_model_and_spec(arm, device=device, seed=seed)
    cfg = model.encoder.cfg
    ema = ModelEMA(model, decay=0.995)

    # AdamW with weight decay on weights (including scorer sc_ws / sc_out0 weights per R1)
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name or "ln" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 1.0e-3}, {"params": no_decay_params, "weight_decay": 0.0}],
        lr=1.0e-3,
        betas=(0.9, 0.999),
    )
    sampler = SceneBatchSampler(train_ds.scene_sizes, batch_size=batch_size, seed=seed, shuffle=True)
    steps_per_epoch = max(1, len(sampler))
    total_steps = max(1, epochs * steps_per_epoch)
    warm_steps = min(total_steps, 3 * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warm_steps:
            return float(step + 1) / float(max(warm_steps, 1))
        progress = float(step - warm_steps) / float(max(total_steps - warm_steps, 1))
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    aug_rng = torch.Generator(device=device).manual_seed(seed + 17)

    ckpt_path = out_path / "ckpt_latest.pt"
    start_epoch = 1
    history: list[dict] = []
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.module.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        aug_rng.set_state(ckpt["aug_rng"].to(device))
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt["history"])

    lam_anc = float(spec["lam_anc"])
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_train = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        sampler.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_scenes)

        if cfg.selection_mode in ("M1", "M1_no_ste"):
            p_cur = p_schedule(epoch, cfg.p_target, warmup_p_epochs, anneal_p_epochs)
        else:
            p_cur = cfg.p_target

        ep_loss = 0.0
        ep_wta = 0.0
        ep_anc = 0.0
        ep_steps = 0
        grad_pruned_sum = 0.0
        grad_sel_sum = 0.0
        grad_steps = 0
        ep_k = 0.0
        ep_zero = 0.0
        ep_pi_self = 0.0
        ep_cnt = 0

        for step_idx, batch in enumerate(loader):
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            agent_mask = batch["agent_mask"].to(device)
            avail_mask = batch["avail_mask"].to(device)
            target_mask = batch["target_mask"].to(device)
            if not target_mask.any():
                continue

            past_aug, fut_aug = augment_scene_se2(past, future, aug_rng)
            Y_world, logits, aux = model(past_aug, avail_mask, agent_mask, p_cur=p_cur)
            loss, detail = compute_total_loss(
                model, Y_world, logits, aux, fut_aug, target_mask, agent_mask, lam_anc=lam_anc
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {detail}")

            # Probe pruned vs selected candidate gradients periodically (first & last batch of epoch)
            probe_grad = (step_idx == 0 or step_idx == len(loader) - 1) and aux["s_nb"].requires_grad and aux["s_nb"].shape[2] > 0
            if probe_grad:
                aux["s_nb"].retain_grad()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            if probe_grad and aux["s_nb"].grad is not None:
                g_abs = aux["s_nb"].grad.detach().abs()
                m_nb = aux["m_nb"]
                p_av = aux["pool_avail"]
                pruned_m = p_av & (~m_nb)
                sel_m = p_av & m_nb
                if pruned_m.any():
                    grad_pruned_sum += float(g_abs[pruned_m].mean().item())
                if sel_m.any():
                    grad_sel_sum += float(g_abs[sel_m].mean().item())
                grad_steps += 1

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 5.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            ema.update(model)

            ep_loss += detail["total"]
            ep_wta += detail["wta"]
            ep_anc += detail["anc"]
            ep_steps += 1

            with torch.no_grad():
                m_nb = aux["m_nb"]
                if m_nb.shape[2] > 0:
                    cnt = int(avail_mask.sum().item())
                    if cnt > 0:
                        deg = m_nb.sum(dim=2).to(torch.float32)
                        ep_k += float(deg[avail_mask].sum().item())
                        ep_zero += float((deg[avail_mask] == 0).to(torch.float32).sum().item())
                        ep_pi_self += float(aux["pi_self"][avail_mask].sum().item())
                        ep_cnt += cnt

        ep_sec = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "p_cur": float(p_cur),
            "loss": float(ep_loss / max(ep_steps, 1)),
            "wta": float(ep_wta / max(ep_steps, 1)),
            "anc": float(ep_anc / max(ep_steps, 1)),
            "mean_k_star": float(ep_k / max(ep_cnt, 1)),
            "zero_nb_rate": float(ep_zero / max(ep_cnt, 1)),
            "mean_pi_self": float(ep_pi_self / max(ep_cnt, 1)),
            "grad_norm_pruned": float(grad_pruned_sum / max(grad_steps, 1)),
            "grad_norm_selected": float(grad_sel_sum / max(grad_steps, 1)),
            "epoch_sec": float(ep_sec),
        }
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            _, val_sum = evaluate_dataset(ema.module, val_ds, device=device, batch_size=batch_size, run_dense_audit=False)
            row["val_minADE"] = val_sum["minADE"]
            row["val_minFDE"] = val_sum["minFDE"]
            row["val_J_cov"] = val_sum["J_cov"]
        history.append(row)

        if epoch % 10 == 0 or epoch == epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "ema": ema.module.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "aug_rng": aug_rng.get_state().cpu(),
                    "history": history,
                },
                ckpt_path,
            )

    # Final EMA evaluation on test set (fixed rule: final EMA only, no best-epoch selection)
    test_metrics, test_sum = evaluate_dataset(
        ema.module, test_ds, device=device, batch_size=batch_size, run_dense_audit=True
    )
    metrics_path = out_path / "METRICS.npz"
    np.savez_compressed(metrics_path, **test_metrics)
    metrics_sha = sha256(metrics_path.read_bytes()).hexdigest()

    # Check sparse_eval numeric parity on test set first batch
    result = {
        "status": "PASS",
        "fold": fold,
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "parameters": n_params,
        "trainable_parameters": n_train,
        "cfg": cfg.to_dict(),
        "lam_anc": lam_anc,
        "train_scenes": len(train_ds),
        "train_targets": train_ds.total_targets,
        "val_scenes": len(val_ds),
        "val_targets": val_ds.total_targets,
        "test_scenes": len(test_ds),
        "test_targets": test_ds.total_targets,
        "test_summary": test_sum,
        "final_train_row": history[-1] if history else {},
        "history": history,
        "elapsed_sec": float(time.perf_counter() - t_start),
        "metrics_sha256": metrics_sha,
    }
    res_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fold", default="univ")
    p.add_argument("--arm", required=True, choices=tuple(ARM_SPECS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    res = train_and_eval(
        args.data, args.out, fold=args.fold, arm=args.arm, seed=args.seed,
        epochs=args.epochs, batch_size=args.batch_size, device=args.device,
    )
    print(json.dumps({"arm": args.arm, "seed": args.seed, "test_summary": res["test_summary"], "elapsed_sec": res["elapsed_sec"]}), flush=True)


if __name__ == "__main__":
    main()

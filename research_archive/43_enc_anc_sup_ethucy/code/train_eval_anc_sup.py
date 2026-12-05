"""Single-run training & evaluation script for EXP-ANC-SUP."""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from arms_anc_sup import ARM_SPECS_ANC_SUP
from art_decoder import ARTNonARDecoder, TrajectoryV21Model
from encoder_v22s import EncoderV22Spec
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes
from eval_anc_sup import (
    evaluate_anc_sup,
    extract_ref_top5,
    load_ref_top5_map,
    save_ref_top5_npz,
)
from losses_anc_sup import compute_total_loss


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


def build_model_and_spec(arm: str, device: str, seed: int) -> tuple[TrajectoryV21Model, dict]:
    seed_all(seed)
    spec = ARM_SPECS_ANC_SUP[arm]
    cfg = copy.deepcopy(spec["cfg"])
    enc = EncoderV22Spec(cfg)
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout)
    model = TrajectoryV21Model(enc, dec).to(device)
    return model, spec


def train_and_eval(
    data_root: str | Path,
    out_dir: str | Path,
    *,
    setting: str,
    fold: str,
    arm: str,
    seed: int = 42,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    warmup_p_epochs: int = 5,
    anneal_p_epochs: int = 10,
    device: str = "cuda",
    ref_top5_path: str | Path | None = None,
    extract_ref_out: str | Path | None = None,
    max_train_scenes: int | None = None,
    max_val_scenes: int | None = None,
    max_test_scenes: int | None = None,
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    res_file = out_path / "RESULT.json"
    if res_file.is_file() and (extract_ref_out is None or Path(extract_ref_out).is_file()):
        return json.loads(res_file.read_bytes())

    t_start = time.perf_counter()
    train_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="train", max_scenes=max_train_scenes)
    val_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="val", max_scenes=max_val_scenes)
    test_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="test", max_scenes=max_test_scenes)

    model, spec = build_model_and_spec(arm, device=device, seed=seed)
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

    ckpt_path = out_path / "ckpt_latest.pt"
    start_epoch = 1
    history: list[dict] = []
    ep1_step0_detail: dict[str, float] | None = None
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.module.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        try:
            aug_rng.set_state(ckpt["aug_rng"].to(device))
        except Exception:
            aug_rng = torch.Generator(device=device).manual_seed(seed + 17 + int(ckpt["epoch"]) + 1)
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt["history"])
        ep1_step0_detail = ckpt.get("ep1_step0_detail")

    lam_anc = float(spec["lam_anc"])
    anc_label = str(spec["anc_label"])
    r_lab = float(spec["r_lab"])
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

        ep_loss = ep_wta = ep_anc = 0.0
        ep_steps = 0
        ep_k = ep_zero = ep_pi_self = 0.0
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
                model, Y_world, logits, aux, fut_aug, target_mask, agent_mask,
                lam_anc=lam_anc, anc_label=anc_label, r_lab=r_lab,
            )
            if epoch == 1 and step_idx == 0 and ep1_step0_detail is None:
                ep1_step0_detail = dict(detail)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {detail}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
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
                cnt = int(avail_mask.sum().item())
                if cnt > 0:
                    if m_nb.shape[2] > 0:
                        deg = m_nb.sum(dim=2).to(torch.float32)
                        ep_k += float(deg[avail_mask].sum().item())
                        ep_zero += float((deg[avail_mask] == 0).to(torch.float32).sum().item())
                        ep_pi_self += float(aux["pi_self"][avail_mask].sum().item())
                    else:
                        ep_zero += float(cnt)
                        ep_pi_self += float(cnt)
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
            "epoch_sec": float(ep_sec),
        }
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            # Record validation metrics only (never select checkpoint by val)
            _, _, val_sum = evaluate_anc_sup(ema.module, val_ds, device=device, batch_size=batch_size)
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
                    "ep1_step0_detail": ep1_step0_detail,
                },
                ckpt_path,
            )

    if extract_ref_out is not None:
        if setting == "S_U":
            ref_data = extract_ref_top5(ema.module, test_ds, device=device, batch_size=batch_size, rec_filter=None)
        else:
            ref_data = extract_ref_top5(
                ema.module, val_ds, device=device, batch_size=batch_size,
                rec_filter={"students001_val", "students003_val"},
            )
        save_ref_top5_npz(extract_ref_out, ref_data)
        ref_map_for_eval = None
    else:
        ref_map_for_eval = load_ref_top5_map(ref_top5_path)

    test_traj, test_rec, test_sum = evaluate_anc_sup(
        ema.module, test_ds, device=device, batch_size=batch_size,
        rec_filter=None, ref_top5_map=ref_map_for_eval if setting == "S_U" else None,
        r_lab=r_lab,
    )
    np.savez_compressed(out_path / "METRICS.npz", **test_traj)
    np.savez_compressed(out_path / "RECALL_METRICS.npz", **test_rec)
    metrics_sha = sha256((out_path / "METRICS.npz").read_bytes()).hexdigest()
    recall_sha = sha256((out_path / "RECALL_METRICS.npz").read_bytes()).hexdigest()

    val_dense_sum = None
    val_metrics_sha = None
    val_recall_sha = None
    if setting == "S_Z":
        val_traj, val_rec, val_dense_sum = evaluate_anc_sup(
            ema.module, val_ds, device=device, batch_size=batch_size,
            rec_filter={"students001_val", "students003_val"},
            ref_top5_map=ref_map_for_eval,
            r_lab=r_lab,
        )
        np.savez_compressed(out_path / "METRICS_val_dense.npz", **val_traj)
        np.savez_compressed(out_path / "RECALL_val_dense.npz", **val_rec)
        val_metrics_sha = sha256((out_path / "METRICS_val_dense.npz").read_bytes()).hexdigest()
        val_recall_sha = sha256((out_path / "RECALL_val_dense.npz").read_bytes()).hexdigest()

    result = {
        "status": "PASS",
        "setting": setting,
        "fold": fold,
        "arm": arm,
        "alias": spec["alias"],
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "parameters": n_params,
        "trainable_parameters": n_train,
        "cfg": cfg.to_dict(),
        "lam_anc": lam_anc,
        "anc_label": anc_label,
        "r_lab": r_lab,
        "ep1_step0_detail": ep1_step0_detail,
        "train_scenes": len(train_ds),
        "train_targets": train_ds.total_targets,
        "val_scenes": len(val_ds),
        "val_targets": val_ds.total_targets,
        "test_scenes": len(test_ds),
        "test_targets": test_ds.total_targets,
        "test_summary": test_sum,
        "val_dense_summary": val_dense_sum,
        "final_train_row": history[-1] if history else {},
        "history": history,
        "elapsed_sec": float(time.perf_counter() - t_start),
        "metrics_sha256": metrics_sha,
        "recall_sha256": recall_sha,
        "val_metrics_sha256": val_metrics_sha,
        "val_recall_sha256": val_recall_sha,
    }
    res_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--setting", required=True, choices=("S_U", "S_Z"))
    p.add_argument("--fold", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--ref-top5", default="")
    p.add_argument("--extract-ref-out", default="")
    p.add_argument("--max-train-scenes", type=int, default=0)
    p.add_argument("--max-val-scenes", type=int, default=0)
    p.add_argument("--max-test-scenes", type=int, default=0)
    args = p.parse_args()

    res = train_and_eval(
        args.data,
        args.out,
        setting=args.setting,
        fold=args.fold,
        arm=args.arm,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device="cuda" if torch.cuda.is_available() else "cpu",
        ref_top5_path=args.ref_top5 or None,
        extract_ref_out=args.extract_ref_out or None,
        max_train_scenes=args.max_train_scenes or None,
        max_val_scenes=args.max_val_scenes or None,
        max_test_scenes=args.max_test_scenes or None,
    )
    print(
        f"DONE {res['setting']} {res['fold']}/{res['arm']}_s{res['seed']} "
        f"ADE={res['test_summary']['minADE']:.4f} FDE={res['test_summary']['minFDE']:.4f} "
        f"Jcov={res['test_summary']['J_cov']:.4f} ({res['elapsed_sec']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Single-run training & evaluation script for EXP-N2-GATE (Stage 1 val grid & Stage 2 main experiment)."""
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

import torch  # noqa: E402
import numpy as np  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from arms_n2 import build_arm_spec  # noqa: E402
from art_decoder import ARTNonARDecoder, TrajectoryV21Model  # noqa: E402
from encoder_n2 import EncoderN2, lam_schedule  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402
from eval_anc_sup import evaluate_anc_sup  # noqa: E402
from eval_n2 import evaluate_n2_mech  # noqa: E402
from losses_n2 import compute_n2_loss  # noqa: E402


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
        # Inference always uses the hard gate rule m_ij = 1[s_ij > s_ii] even while training is in warmup.
        self.module.encoder.n2_gate_on = True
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


def build_model_and_spec(arm: str, device: str, seed: int, lam_star: float = 0.0) -> tuple[TrajectoryV21Model, dict]:
    seed_all(seed)
    spec = build_arm_spec(arm, lam_star=lam_star)
    cfg = copy.deepcopy(spec["cfg"])
    enc = EncoderN2(cfg)
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout)
    model = TrajectoryV21Model(enc, dec).to(device)
    return model, spec


def train_and_eval_n2(
    data_root: str | Path,
    out_dir: str | Path,
    *,
    stage: str,
    fold: str,
    arm: str,
    seed: int = 42,
    lam_star: float = 0.0,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    warmup_epochs: int = 5,
    anneal_epochs: int = 10,
    keep_ckpt: bool | None = None,
    device: str = "cuda",
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    res_file = out_path / "RESULT.json"
    if res_file.is_file():
        return json.loads(res_file.read_bytes())

    if keep_ckpt is None:
        keep_ckpt = (stage == "stage2" and fold == "univ")

    t_start = time.perf_counter()
    train_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="train")
    val_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="val")
    test_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="test") if stage == "stage2" else None

    model, spec = build_model_and_spec(arm, device=device, seed=seed, lam_star=lam_star)
    cfg = model.encoder.cfg
    lam_price = float(spec["lam_price"])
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
        ema.module.encoder.n2_gate_on = True
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        try:
            aug_rng.set_state(ckpt["aug_rng"].to(device))
        except Exception:
            aug_rng = torch.Generator(device=device).manual_seed(seed + 17 + int(ckpt["epoch"]) + 1)
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt["history"])
        ep1_step0_detail = ckpt.get("ep1_step0_detail")

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_train = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        sampler.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_scenes)

        if cfg.selection_mode == "M1":
            p_cur = p_schedule(epoch, cfg.p_target, warmup_epochs, anneal_epochs)
            lam_cur = 0.0
            gate_on = True
        elif cfg.selection_mode == "N2":
            p_cur = 1.0
            lam_cur, gate_on = lam_schedule(epoch, lam_price, warmup=warmup_epochs, ramp=anneal_epochs)
        else:  # "full"
            p_cur = 1.0
            lam_cur = 0.0
            gate_on = True
        model.encoder.n2_gate_on = gate_on

        ep_loss = ep_wta = ep_price = 0.0
        ep_steps = 0
        ep_k = ep_zero = ep_pi_self = ep_pav = 0.0
        ep_ns_zero = ep_ns_cnt = ep_cnt = 0
        ep_delta_sum = 0.0
        ep_delta_pos = ep_delta_cnt = 0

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
            loss, detail = compute_n2_loss(
                Y_world, logits, aux, fut_aug, target_mask, avail_mask, lam_cur=lam_cur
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
            ep_price += detail["price"]
            ep_steps += 1

            with torch.no_grad():
                m_nb = aux["m_nb"]
                pav = aux["pool_avail"]
                cnt = int(avail_mask.sum().item())
                if cnt > 0:
                    if m_nb.shape[2] > 0:
                        deg = (m_nb & pav).sum(dim=2).to(torch.float32)
                        pav_cnt = pav.sum(dim=2).to(torch.float32)
                        ep_k += float(deg[avail_mask].sum().item())
                        ep_pav += float(pav_cnt[avail_mask].sum().item())
                        ep_zero += float((deg[avail_mask] == 0).to(torch.float32).sum().item())
                        ep_pi_self += float(aux["pi_self"][avail_mask].sum().item())
                        has_pool_av = pav.any(dim=2) & avail_mask
                        ns_c = int(has_pool_av.sum().item())
                        if ns_c > 0:
                            ep_ns_zero += int((deg[has_pool_av] == 0).sum().item())
                            ep_ns_cnt += ns_c
                        slot_av = pav & avail_mask.unsqueeze(2) & target_mask.unsqueeze(-1).unsqueeze(-1)
                        dc = int(slot_av.sum().item())
                        if dc > 0:
                            d_vals = (aux["s_nb"] - aux["s_self"].unsqueeze(2))[slot_av]
                            ep_delta_sum += float(d_vals.sum().item())
                            ep_delta_pos += int((d_vals > 0.0).sum().item())
                            ep_delta_cnt += dc
                    else:
                        ep_zero += float(cnt)
                        ep_pi_self += float(cnt)
                    ep_cnt += cnt

        ep_sec = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "p_cur": float(p_cur),
            "lam_cur": float(lam_cur),
            "n2_gate_on": bool(gate_on),
            "loss": float(ep_loss / max(ep_steps, 1)),
            "wta": float(ep_wta / max(ep_steps, 1)),
            "price": float(ep_price / max(ep_steps, 1)),
            "mean_k_star": float(ep_k / max(ep_cnt, 1)),
            "pool_av_mean": float(ep_pav / max(ep_cnt, 1)),
            "zero_nb_rate": float(ep_zero / max(ep_cnt, 1)),
            "nonsolo_zero_nb_rate": float(ep_ns_zero / max(ep_ns_cnt, 1)),
            "mean_pi_self": float(ep_pi_self / max(ep_cnt, 1)),
            "delta_mean": float(ep_delta_sum / max(ep_delta_cnt, 1)) if ep_delta_cnt > 0 else 0.0,
            "delta_pos_frac": float(ep_delta_pos / max(ep_delta_cnt, 1)) if ep_delta_cnt > 0 else 0.0,
            "epoch_sec": float(ep_sec),
        }
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            _, _, val_sum = evaluate_anc_sup(ema.module, val_ds, device=device, batch_size=batch_size)
            row["val_minADE"] = val_sum["minADE"]
            row["val_minFDE"] = val_sum["minFDE"]
            row["val_J_cov"] = val_sum["J_cov"]
            row["val_mean_k_star"] = val_sum["mean_k_star"]
            row["val_nonsolo_zero_nb_rate"] = val_sum["nonsolo_zero_nb_rate"]
        history.append(row)

        if (keep_ckpt or epoch < epochs) and (epoch % 10 == 0 or epoch == epochs):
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

    ema.module.encoder.n2_gate_on = True

    val_summary_final = None
    val_mech_final = None
    test_sum = None
    test_mech_sum = None
    metrics_sha = None
    recall_sha = None
    mech_sha = None

    if stage == "stage1":
        # Strictly validation-only in Stage 1 (zero test-set evaluation).
        _, _, val_summary_final = evaluate_anc_sup(ema.module, val_ds, device=device, batch_size=batch_size)
        _, val_mech_final = evaluate_n2_mech(ema.module, val_ds, device=device, batch_size=batch_size, compute_scene_defs=False)
    else:
        assert test_ds is not None
        test_traj, test_rec, test_sum = evaluate_anc_sup(
            ema.module, test_ds, device=device, batch_size=batch_size, rec_filter=None, ref_top5_map=None
        )
        np.savez_compressed(out_path / "METRICS.npz", **test_traj)
        np.savez_compressed(out_path / "RECALL_METRICS.npz", **test_rec)
        metrics_sha = sha256((out_path / "METRICS.npz").read_bytes()).hexdigest()
        recall_sha = sha256((out_path / "RECALL_METRICS.npz").read_bytes()).hexdigest()

        test_mech, test_mech_sum = evaluate_n2_mech(
            ema.module, test_ds, device=device, batch_size=batch_size, rec_filter=None, compute_scene_defs=True
        )
        np.savez_compressed(out_path / "MECH.npz", **test_mech)
        mech_sha = sha256((out_path / "MECH.npz").read_bytes()).hexdigest()

    result = {
        "status": "PASS",
        "stage": stage,
        "fold": fold,
        "arm": arm,
        "alias": spec["alias"],
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "parameters": n_params,
        "trainable_parameters": n_train,
        "cfg": cfg.to_dict(),
        "lam_price": lam_price,
        "ep1_step0_detail": ep1_step0_detail,
        "train_scenes": len(train_ds),
        "train_targets": train_ds.total_targets,
        "val_scenes": len(val_ds),
        "val_targets": val_ds.total_targets,
        "test_scenes": len(test_ds) if test_ds is not None else None,
        "test_targets": test_ds.total_targets if test_ds is not None else None,
        "val_summary": val_summary_final,
        "val_mech_summary": val_mech_final,
        "test_summary": test_sum,
        "test_mech_summary": test_mech_sum,
        "final_train_row": history[-1] if history else {},
        "history": history,
        "elapsed_sec": float(time.perf_counter() - t_start),
        "metrics_sha256": metrics_sha,
        "recall_sha256": recall_sha,
        "mech_sha256": mech_sha,
    }
    res_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    if not keep_ckpt and ckpt_path.is_file():
        ckpt_path.unlink()
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stage", required=True, choices=("stage1", "stage2"))
    p.add_argument("--fold", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lam-star", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--keep-ckpt", action="store_true")
    p.add_argument("--no-keep-ckpt", action="store_true")
    args = p.parse_args()

    keep_ckpt: bool | None = None
    if args.keep_ckpt:
        keep_ckpt = True
    elif args.no_keep_ckpt:
        keep_ckpt = False

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = train_and_eval_n2(
        args.data,
        args.out,
        stage=args.stage,
        fold=args.fold,
        arm=args.arm,
        seed=args.seed,
        lam_star=args.lam_star,
        epochs=args.epochs,
        batch_size=args.batch_size,
        keep_ckpt=keep_ckpt,
        device=dev,
    )
    if args.stage == "stage1":
        vs = res["val_summary"]
        print(
            f"STAGE1_DONE {args.fold} {args.arm} s{args.seed}: "
            f"val_minFDE={vs['minFDE']:.4f} val_K={vs['mean_k_star']:.3f} "
            f"val_Z_ns={vs['nonsolo_zero_nb_rate']:.4f} time={res['elapsed_sec']:.1f}s",
            flush=True,
        )
    else:
        ts = res["test_summary"]
        ms = res["test_mech_summary"]
        print(
            f"STAGE2_DONE {args.fold} {args.arm} s{args.seed}: "
            f"minFDE={ts['minFDE']:.4f} K_ns={ms['K_nonstat']:.3f} Z_ns={ms['Z_nonstat']:.4f} "
            f"dZ={ms['delta_Z']} time={res['elapsed_sec']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

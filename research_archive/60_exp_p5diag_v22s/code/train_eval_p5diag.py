"""EXP-P5-DIAG Stage B runner: exact Phase 58 F0 training + export MODES.npz and ema_weights.pt.

Zero changes to model, training loop, RNG stream, or hyperparameters vs train_eval_bzwht.py.
Only collects per-mode test predictions during the clean test evaluation and saves MODES.npz + ema_weights.pt.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

if sys.platform == "win32":
    _lib_bin = Path(sys.executable).parent / "Library" / "bin"
    if _lib_bin.is_dir():
        os.add_dll_directory(str(_lib_bin))
        os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402
from losses_v2b import decoder_v2b_loss  # noqa: E402
from metrics_v21 import compute_window_metrics  # noqa: E402

import bzn_train_utils as U  # noqa: E402
import bzphys_train_utils as U57  # noqa: E402
import bzsel_train_utils as S  # noqa: E402
import physics_modes as PM  # noqa: E402
import whiten_modes as W58  # noqa: E402
from train_eval_bzwht import ModelEMA, augment_scene_se2, p_schedule, soft_schedule, evaluate_dataset  # noqa: E402


@torch.no_grad()
def export_modes_eval(model: torch.nn.Module, ds: UntruncatedETHUCYDataset, device: str, batch_size: int = 32) -> dict[str, np.ndarray]:
    """Export per-mode local trajectories, gt_local, logits, R, p_ref, window_keys, tracks, speed_group."""
    model.eval()
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)
    is_kin = isinstance(model, S.TrajectoryKinModel)

    ys, gts, lgs, Rs, prefs, sgs = [], [], [], [], [], []
    tracks, wkeys = [], []

    for batch in loader:
        past = batch["past"].to(device)
        future = batch["future"].to(device)
        agent_mask = batch["agent_mask"].to(device)
        avail_mask = batch["avail_mask"].to(device)
        target_mask = batch["target_mask"].to(device)
        p_cur = model.encoder.cfg.p_target

        _, logits, aux = model(past, avail_mask, agent_mask, p_cur=p_cur, target_mask=target_mask)
        tmask_cpu = batch["target_mask"]
        if not tmask_cpu.any():
            continue

        p_ref_t = aux["p_ref"][target_mask]
        R_t = aux["R"][target_mask]
        gt_loc_t = torch.einsum("mji,mtj->mti", R_t, future[target_mask] - p_ref_t.unsqueeze(1))
        y_loc_t = aux["Y_local"][target_mask] if is_kin else aux["dec_tgt"]["Y_local"]

        ys.append(y_loc_t.cpu().numpy().astype(np.float32))
        gts.append(gt_loc_t.cpu().numpy().astype(np.float32))
        lgs.append(logits[target_mask].cpu().numpy().astype(np.float32))
        Rs.append(R_t.cpu().numpy().astype(np.float32))
        prefs.append(p_ref_t.cpu().numpy().astype(np.float32))

        past_clean_t = batch["past"][tmask_cpu].numpy()
        sgs.append(U.speed_group(past_clean_t[:, -1] - past_clean_t[:, -2]).astype(np.int16))

        b_idx, n_idx = torch.where(tmask_cpu)
        peds = batch["ped_ids"][b_idx, n_idx].numpy()
        recs, t0s = batch["recording"], batch["frame_t0"]
        for bi, ped in zip(b_idx.tolist(), peds.tolist()):
            rec, t0 = recs[bi], t0s[bi]
            tracks.append(f"{rec}:{ped}")
            wkeys.append(f"{rec}|{t0}|{ped}")

    return {
        "Y_local": np.concatenate(ys, axis=0),
        "gt_local": np.concatenate(gts, axis=0),
        "logits": np.concatenate(lgs, axis=0),
        "R": np.concatenate(Rs, axis=0),
        "p_ref": np.concatenate(prefs, axis=0),
        "window_keys": np.array(wkeys),
        "tracks": np.array(tracks),
        "speed_group": np.concatenate(sgs, axis=0),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--whiten_dir", required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--arm", default="F0")
    p.add_argument("--seed", type=int, default=47)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="colab_t4")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)
    if (out_path / "RESULT.json").is_file() and (out_path / "MODES.npz").is_file():
        print(f"CACHED {args.fold} {args.arm} s{args.seed}", flush=True)
        return

    t_start = time.perf_counter()
    train_ds = UntruncatedETHUCYDataset(args.data, fold=args.fold, split="train")
    val_ds = UntruncatedETHUCYDataset(args.data, fold=args.fold, split="val")
    test_ds = UntruncatedETHUCYDataset(args.data, fold=args.fold, split="test")

    model, base_spec, spec = W58.build_model(args.arm, device=args.device, seed=args.seed, fold=args.fold, whiten_dir=args.whiten_dir)
    is_kin = isinstance(model, S.TrajectoryKinModel)
    cfg = model.encoder.cfg
    ema = ModelEMA(model, decay=0.995)

    sampler = SceneBatchSampler(train_ds.scene_sizes, batch_size=args.batch_size, seed=args.seed, shuffle=True, bucket_jitter=2)
    steps_per_epoch = max(len(sampler), 1)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch * 2, max(total_steps // 10, 1))

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.0e-3, weight_decay=1.0e-4)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    aug_rng = torch.Generator(device=args.device).manual_seed(args.seed + 17)
    noise_gen = torch.Generator(device=args.device).manual_seed(args.seed + U.NOISE_SEED_OFFSET)

    lam_anc, w_cls, w_ts, w_m, soft_init = (
        float(base_spec["lam_anc"]), float(base_spec["w_cls"]), float(base_spec["w_ts"]),
        float(base_spec["w_m"]), float(base_spec["soft_init"]),
    )

    history = []
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        sampler.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_scenes)
        p_cur = p_schedule(epoch, cfg.p_target, 5, 10)
        soft_cur = soft_schedule(epoch, soft_init=soft_init, anneal_epochs=10)
        ep_loss = ep_v2b = 0.0
        ep_steps = 0
        for batch in loader:
            past = batch["past"].to(args.device)
            future = batch["future"].to(args.device)
            agent_mask = batch["agent_mask"].to(args.device)
            avail_mask = batch["avail_mask"].to(args.device)
            target_mask = batch["target_mask"].to(args.device)
            if not target_mask.any():
                continue
            past_aug, fut_aug = augment_scene_se2(past, future, aug_rng)
            past_enc, past_prior, _ = S.route_noise(past_aug, avail_mask, agent_mask, spec, noise_gen)
            Y_world, logits, aux = model(past_enc, avail_mask, agent_mask, past_prior=past_prior, p_cur=p_cur, target_mask=target_mask)
            loss_v2b, detail = decoder_v2b_loss(model, Y_world, logits, aux, fut_aug, target_mask, agent_mask, lam_anc=lam_anc, w_cls=w_cls, w_ts=w_ts, w_m=w_m, soft_weight=soft_cur)
            loss = loss_v2b
            loss_ib, _, _ = U57.ib_loss(model, aux, fut_aug, target_mask, spec)
            if loss_ib is not None:
                loss = loss + loss_ib
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            ep_loss += float(loss.detach().item())
            ep_v2b += float(detail["total"])
            ep_steps += 1
        history.append({"epoch": epoch, "loss": ep_loss / max(ep_steps, 1), "v2b": ep_v2b / max(ep_steps, 1), "epoch_sec": time.perf_counter() - ep_t0})

    # Clean test evaluation + MODES.npz + EMA weights
    test_metrics, test_sum, bz_checks = evaluate_dataset(ema.module, test_ds, device=args.device, batch_size=args.batch_size, collect_checks=True)
    modes = export_modes_eval(ema.module, test_ds, device=args.device, batch_size=args.batch_size)

    m_file = out_path / "METRICS.npz"
    np.savez_compressed(m_file, **test_metrics)
    modes_file = out_path / "MODES.npz"
    np.savez_compressed(modes_file, **modes)
    torch.save(ema.module.state_dict(), out_path / "ema_weights.pt")

    result = {
        "status": "PASS",
        "study": "EXP-P5-DIAG-V22S",
        "backend": args.backend,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "fold": args.fold,
        "arm": args.arm,
        "seed": args.seed,
        "epochs": args.epochs,
        "dec_params": int(sum(p.numel() for p in model.decoder.parameters())),
        "test_summary": test_sum,
        "bz_checks": bz_checks,
        "metrics_npz_sha256": sha256(m_file.read_bytes()).hexdigest(),
        "modes_npz_sha256": sha256(modes_file.read_bytes()).hexdigest(),
        "history": history,
        "elapsed_sec": float(time.perf_counter() - t_start),
    }
    (out_path / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"P5DIAG_DONE {args.fold} {args.arm} s{args.seed}: minADE={test_sum['minADE']:.4f} minFDE={test_sum['minFDE']:.4f} ({result['elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

"""EXP-WHERE training runner: a copy of Phase 48 train_eval_demo_fair.py with E1/E2b/E3 additions (see WHERE_TRAIN_PATCH.diff).

Run from a directory where the Phase 48 code is importable (PYTHONPATH=<repo>/research_archive/48_demo_fair_v22s/code:<this dir>).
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

import torch  # noqa: E402
import numpy as np  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from arms_demo_fair import ARM_SPECS_DEMO_FAIR  # noqa: E402
from demo_fair_decoder import TrajectoryDemoFairModel  # noqa: E402
from encoder_v22s import EncoderV22Spec  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402
from losses_v2b import decoder_v2b_loss  # noqa: E402
from metrics_v21 import compute_window_metrics  # noqa: E402
import where_lib as W  # noqa: E402  (EXP-WHERE additions: E1 oracle arms, E3 loss arms, E2b subsampling)

E1_ARMS = ("E1_SELF", "E1_BASE", "E1_CV", "E1_GT")
E3_PREFIX = "E3_"  # E3_<name>, name in W.E3_ARMS: L_anc, F1_sl1, F2_ade, F3_anneal, F4_cls, L_v2b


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


def build_model_and_spec(arm: str, device: str, seed: int) -> tuple[TrajectoryDemoFairModel, dict]:
    seed_all(seed)
    if arm in E1_ARMS:  # EXP-WHERE E1: R_ART configuration + oracle neighbour-future pool (same params in all 4 arms)
        model, spec = W.build_e1_model(arm, device, seed)
        model.dec_cfg = copy.deepcopy(spec["dec_cfg"])
        return model, spec
    if arm.startswith(E3_PREFIX):  # EXP-WHERE E3: the R_ART model; only the training loss differs
        if arm[len(E3_PREFIX):] not in W.E3_ARMS:
            raise ValueError(f"unknown E3 arm {arm}")
        arm = "R_ART"
    spec = ARM_SPECS_DEMO_FAIR[arm]
    enc_cfg = copy.deepcopy(spec["enc_cfg"])
    dec_cfg = copy.deepcopy(spec["dec_cfg"])
    enc = EncoderV22Spec(enc_cfg)
    model = TrajectoryDemoFairModel(enc, dec_cfg).to(device)
    return model, spec


@torch.no_grad()
def evaluate_dataset(
    model: TrajectoryDemoFairModel,
    ds: UntruncatedETHUCYDataset,
    device: str,
    batch_size: int = 32,
    *,
    state_ablation: str | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    model.eval()
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)

    all_paths, all_logits, all_past, all_future, all_n_scene = [], [], [], [], []
    all_tracks, all_recs, all_wkeys = [], [], []
    tot_k = tot_zero = tot_pi_self = tot_jacc = 0.0
    tot_cnt = 0
    tot_nonsolo_zero = 0.0
    tot_nonsolo_cnt = 0
    nb_tok_cnts: list[np.ndarray] = []
    res_rms_ratios: list[float] = []

    for batch in loader:
        past = batch["past"].to(device)
        agent_mask = batch["agent_mask"].to(device)
        avail_mask = batch["avail_mask"].to(device)
        target_mask = batch["target_mask"].to(device)
        p_cur = model.encoder.cfg.p_target
        if hasattr(model, "set_batch_future"):  # EXP-WHERE E1 oracle arms only
            model.set_batch_future(batch["future"].to(device), target_mask)

        Y_world, logits, aux = model(
            past, avail_mask, agent_mask, p_cur=p_cur, target_mask=target_mask, state_ablation=state_ablation
        )
        tmask_cpu = batch["target_mask"]
        if not tmask_cpu.any():
            continue

        all_paths.append(Y_world[target_mask].cpu().numpy())
        all_logits.append(logits[target_mask].cpu().numpy())
        all_past.append(batch["past"][tmask_cpu].numpy())
        all_future.append(batch["future"][tmask_cpu].numpy())

        if aux.get("nb_tok_cnt") is not None:
            nb_tok_cnts.append(aux["nb_tok_cnt"].cpu().numpy())
        dec_tgt = aux.get("dec_tgt")
        if dec_tgt is not None and dec_tgt.get("res_rms_ratio") is not None:
            res_rms_ratios.append(float(dec_tgt["res_rms_ratio"].item()))

        m_nb = aux["m_nb"]
        av_bt = avail_mask
        cnt = int(av_bt.sum().item())
        if cnt > 0:
            if m_nb.shape[2] > 0:
                deg = m_nb.sum(dim=2).to(torch.float32)
                tot_k += float(deg[av_bt].sum().item())
                tot_zero += float((deg[av_bt] == 0).to(torch.float32).sum().item())
                tot_pi_self += float(aux["pi_self"][av_bt].sum().item())
                tot_jacc += float(aux["jaccard_diff"][:, :, 1:][av_bt[:, :, 1:]].sum().item())
                tot_cnt += cnt
                has_pool_av = aux["pool_avail"].any(dim=2) & av_bt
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

    metrics = compute_window_metrics(
        paths_np, logits_np, past_np, fut_np,
        n_sc_np, np.array(all_tracks), np.array(all_recs), np.array(all_wkeys),
    )
    if nb_tok_cnts:
        nb_np = np.concatenate(nb_tok_cnts, axis=0).astype(np.float32)
        metrics["nb_tok_cnt"] = nb_np
        has_nb_rate = float((nb_np >= 1.0).mean())
        mean_nb_cnt = float(nb_np.mean())
    else:
        has_nb_rate = None
        mean_nb_cnt = None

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
        "has_nb_tok_rate": has_nb_rate,
        "mean_nb_tok_count": mean_nb_cnt,
        "res_rms_ratio": float(np.mean(res_rms_ratios)) if res_rms_ratios else None,
    }
    return metrics, summary


def train_and_eval_demo_fair(
    data_root: str | Path,
    out_dir: str | Path,
    *,
    fold: str = "univ",
    arm: str = "S_D1",
    seed: int = 42,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    warmup_p_epochs: int = 5,
    anneal_p_epochs: int = 10,
    keep_ckpt: bool = False,
    device: str = "cuda",
    subsample_targets: int = 0,
    subsample_seed: int = 0,
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    res_file = out_path / "RESULT.json"
    if res_file.is_file():
        return json.loads(res_file.read_bytes())

    t_start = time.perf_counter()
    train_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="train")
    subsample_info = None
    if subsample_targets > 0:  # EXP-WHERE E2b: keep whole training scenes until ~subsample_targets targets (same subset for all arms/seeds)
        subsample_info = W.apply_subsample(train_ds, subsample_targets, seed=subsample_seed)
    val_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="val")
    test_ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="test")

    model, spec = build_model_and_spec(arm, device=device, seed=seed)
    cfg = model.encoder.cfg
    dec_cfg = model.dec_cfg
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

    lam_anc = float(spec["lam_anc"])
    w_cls = float(spec["w_cls"])
    w_ts = float(spec["w_ts"])
    w_m = float(spec["w_m"])
    soft_init = float(spec["soft_init"])

    enc_params = int(sum(p.numel() for p in model.encoder.parameters()))
    dec_params = int(sum(p.numel() for p in model.decoder.parameters()))
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_train = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        sampler.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_scenes)

        p_cur = p_schedule(epoch, cfg.p_target, warmup_p_epochs, anneal_p_epochs)
        soft_cur = soft_schedule(epoch, soft_init=soft_init, anneal_epochs=10)

        ep_loss = ep_reg = ep_soft = ep_cls = ep_ts = ep_m = 0.0
        ep_steps = 0
        ep_k = ep_zero = ep_pi_self = 0.0
        ep_cnt = 0

        for batch in loader:
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            agent_mask = batch["agent_mask"].to(device)
            avail_mask = batch["avail_mask"].to(device)
            target_mask = batch["target_mask"].to(device)
            if not target_mask.any():
                continue

            past_aug, fut_aug = augment_scene_se2(past, future, aug_rng)
            if hasattr(model, "set_batch_future"):  # EXP-WHERE E1: oracle features from the SAME augmented future
                model.set_batch_future(fut_aug, target_mask)
            Y_world, logits, aux = model(past_aug, avail_mask, agent_mask, p_cur=p_cur, target_mask=target_mask)
            if arm.startswith(E3_PREFIX):
                loss = W.e3_loss(logits, aux, fut_aug, target_mask, arm[len(E3_PREFIX):], epoch)
                lv = float(loss.detach().item())
                detail = {"total": lv, "reg": lv, "soft": 0.0, "cls": 0.0, "ts": 0.0, "m": 0.0}
            else:
                loss, detail = decoder_v2b_loss(
                    model, Y_world, logits, aux, fut_aug, target_mask, agent_mask,
                    lam_anc=lam_anc, w_cls=w_cls, w_ts=w_ts, w_m=w_m, soft_weight=soft_cur,
                )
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
            ep_reg += detail["reg"]
            ep_soft += detail["soft"]
            ep_cls += detail["cls"]
            ep_ts += detail["ts"]
            ep_m += detail["m"]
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
            "soft_cur": float(soft_cur),
            "loss": float(ep_loss / max(ep_steps, 1)),
            "reg": float(ep_reg / max(ep_steps, 1)),
            "soft": float(ep_soft / max(ep_steps, 1)),
            "cls": float(ep_cls / max(ep_steps, 1)),
            "ts": float(ep_ts / max(ep_steps, 1)),
            "m": float(ep_m / max(ep_steps, 1)),
            "mean_k_star": float(ep_k / max(ep_cnt, 1)),
            "zero_nb_rate": float(ep_zero / max(ep_cnt, 1)),
            "mean_pi_self": float(ep_pi_self / max(ep_cnt, 1)),
            "epoch_sec": float(ep_sec),
        }
        if epoch == 1 or epoch % 5 == 0 or epoch >= epochs - 5:
            _, val_sum = evaluate_dataset(ema.module, val_ds, device=device, batch_size=batch_size)
            row["val_minADE"] = val_sum["minADE"]
            row["val_minFDE"] = val_sum["minFDE"]
            row["val_J_cov"] = val_sum["J_cov"]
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
                },
                ckpt_path,
            )

    test_metrics, test_sum = evaluate_dataset(ema.module, test_ds, device=device, batch_size=batch_size)
    m_file = out_path / "METRICS.npz"
    np.savez_compressed(m_file, **test_metrics)
    metrics_sha = sha256(m_file.read_bytes()).hexdigest()
    e1_ablation_sum = None
    if arm in ("E1_CV", "E1_GT"):  # EXP-WHERE MC-E1b: same trained weights, oracle features zeroed at test time
        mode_saved = ema.module.mode
        ema.module.mode = "zero"
        try:
            abl_m, e1_ablation_sum = evaluate_dataset(ema.module, test_ds, device=device, batch_size=batch_size)
            np.savez_compressed(out_path / "E1_FEAT_ZERO.npz", **abl_m)
        finally:
            ema.module.mode = mode_saved

    u1_tm_sum = None
    u1_sh_sum = None
    u1_tm_sha = None
    u1_sh_sha = None
    if dec_cfg.has_state_branch:
        tm_m, u1_tm_sum = evaluate_dataset(ema.module, test_ds, device=device, batch_size=batch_size, state_ablation="time_mean")
        tm_f = out_path / "U1_TIME_MEAN.npz"
        np.savez_compressed(tm_f, **tm_m)
        u1_tm_sha = sha256(tm_f.read_bytes()).hexdigest()

        sh_m, u1_sh_sum = evaluate_dataset(ema.module, test_ds, device=device, batch_size=batch_size, state_ablation="shuffle_batch")
        sh_f = out_path / "U1_SHUFFLE.npz"
        np.savez_compressed(sh_f, **sh_m)
        u1_sh_sha = sha256(sh_f.read_bytes()).hexdigest()

    result = {
        "status": "PASS",
        "fold": fold,
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "encoder_parameters": enc_params,
        "decoder_parameters": dec_params,
        "parameters": n_params,
        "trainable_parameters": n_train,
        "enc_cfg": cfg.to_dict(),
        "dec_cfg": dec_cfg.to_dict(),
        "loss_weights": {"lam_anc": lam_anc, "w_cls": w_cls, "w_ts": w_ts, "w_m": w_m, "soft_init": soft_init},
        "train_scenes": len(train_ds),
        "train_targets": train_ds.total_targets,
        "val_scenes": len(val_ds),
        "val_targets": val_ds.total_targets,
        "test_scenes": len(test_ds),
        "test_targets": test_ds.total_targets,
        "test_summary": test_sum,
        "e1_feat_zero_summary": e1_ablation_sum,
        "subsample": subsample_info,
        "u1_time_mean_summary": u1_tm_sum,
        "u1_shuffle_summary": u1_sh_sum,
        "final_train_row": history[-1] if history else {},
        "history": history,
        "elapsed_sec": float(time.perf_counter() - t_start),
        "metrics_sha256": metrics_sha,
        "u1_time_mean_sha256": u1_tm_sha,
        "u1_shuffle_sha256": u1_sh_sha,
    }
    res_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    if not keep_ckpt and ckpt_path.is_file():
        ckpt_path.unlink()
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
    p.add_argument("--keep-ckpt", action="store_true")
    p.add_argument("--subsample-targets", type=int, default=0, help="EXP-WHERE E2b: e.g. 9874 (= univ training targets)")
    p.add_argument("--subsample-seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    res = train_and_eval_demo_fair(
        args.data,
        args.out,
        fold=args.fold,
        arm=args.arm,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        keep_ckpt=args.keep_ckpt,
        device=dev,
        subsample_targets=args.subsample_targets,
        subsample_seed=args.subsample_seed,
    )
    ts = res["test_summary"]
    u1_msg = ""
    if res["u1_time_mean_summary"] is not None:
        u1_msg = f" u1_tm_minFDE={res['u1_time_mean_summary']['minFDE']:.4f}"
    print(
        f"WHERE_DONE {args.fold} {args.arm} s{args.seed}: "
        f"minFDE={ts['minFDE']:.4f} minADE={ts['minADE']:.4f} Jcov={ts['J_cov']:.4f} "
        f"k={ts['mean_k_star']:.2f}{u1_msg} time={res['elapsed_sec']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

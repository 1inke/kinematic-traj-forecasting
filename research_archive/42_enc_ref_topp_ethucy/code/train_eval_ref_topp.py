"""Train and evaluate Reference-Admitted Top-p Encoder + ART Decoder on untruncated ETH/UCY."""
from __future__ import annotations

import argparse
import copy
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from arms_ref_topp import ARM_SPECS_REF
from art_decoder import ARTNonARDecoder, TrajectoryV21Model
from encoder_ref_topp import EncoderRefTopP
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes
from losses_ref_topp import compute_total_loss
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


def p_schedule(epoch: int, p_target: float, warmup_epochs: int = 5, anneal_epochs: int = 10) -> tuple[float, bool]:
    if epoch <= warmup_epochs:
        return 1.0, False
    if p_target >= 1.0 - 1e-7:
        return float(p_target), True
    if epoch <= warmup_epochs + anneal_epochs:
        alpha = float(epoch - warmup_epochs) / float(anneal_epochs)
        return (1.0 - alpha) * 1.0 + alpha * float(p_target), True
    return float(p_target), True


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
    spec = ARM_SPECS_REF[arm]
    cfg = copy.deepcopy(spec["cfg"])
    enc = EncoderRefTopP(cfg)
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout)
    model = TrajectoryV21Model(enc, dec).to(device)
    return model, spec


def _density_bin(n_other: int) -> str:
    if n_other <= 3:
        return "<=3"
    if n_other <= 8:
        return "4-8"
    if n_other <= 16:
        return "9-16"
    return ">16"


@torch.no_grad()
def evaluate_dataset(
    model: TrajectoryV21Model,
    ds: UntruncatedETHUCYDataset,
    device: str,
    batch_size: int = 32,
    run_dense_audit: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    model.eval()
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)

    all_paths, all_logits, all_past, all_future, all_n_scene = [], [], [], [], []
    all_tracks, all_recs, all_wkeys = [], [], []
    tgt_k_star_list, tgt_empty_ns_list, tgt_n_other_list, tgt_sr_counts_list = [], [], [], []

    tot_k = tot_zero = tot_pi_self = tot_jacc = tot_ent = 0.0
    tot_s_nb_abs = tot_s_ref_abs = 0.0
    tot_nb_cnt = 0
    tot_cnt = 0
    tot_nonsolo_zero = 0.0
    tot_nonsolo_cnt = 0
    sr_counts = [0, 0, 0, 0]  # 0=exhausted, 1=ref_cutoff, 2=top_p, 3=k_max

    crowded_agents_sum = 0
    recall_top5_num = win_mass_num = 0.0

    for batch in loader:
        past = batch["past"].to(device)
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

        m_nb = aux["m_nb"]
        av_bt = avail_mask
        cnt = int(av_bt.sum().item())
        if cnt > 0:
            tot_cnt += cnt
            tot_ent += float(aux["attn_entropy"][av_bt].sum().item())
            tot_s_ref_abs += float(aux["s_ref"][av_bt].abs().sum().item())
            sr_t = aux["stop_reason"][av_bt]
            for code in range(4):
                sr_counts[code] += int((sr_t == code).sum().item())

            if m_nb.shape[2] > 0:
                deg = m_nb.sum(dim=2).to(torch.float32)
                tot_k += float(deg[av_bt].sum().item())
                tot_zero += float((deg[av_bt] == 0).to(torch.float32).sum().item())
                tot_pi_self += float(aux["pi_self"][av_bt].sum().item())
                tot_jacc += float(aux["jaccard_diff"][:, :, 1:][av_bt[:, :, 1:]].sum().item())
                has_pool_av = aux["pool_avail"].any(dim=2) & av_bt
                ns_cnt = int(has_pool_av.sum().item())
                if ns_cnt > 0:
                    tot_nonsolo_zero += float((deg[has_pool_av] == 0).to(torch.float32).sum().item())
                    tot_nonsolo_cnt += ns_cnt
                p_av = aux["pool_avail"]
                tot_s_nb_abs += float(aux["s_nb"][p_av].abs().sum().item())
                tot_nb_cnt += int(p_av.sum().item())

                # Target-window-level E-R4 stats
                deg_tgt = deg[target_mask].mean(dim=-1).cpu().numpy()  # [M]
                empty_tgt = (deg[target_mask] == 0).to(torch.float32).mean(dim=-1).cpu().numpy()
                sr_tgt = aux["stop_reason"][target_mask].cpu().numpy()  # [M, T]
            else:
                tot_zero += float(cnt)
                tot_pi_self += float(cnt)
                m_tgt = int(target_mask.sum().item())
                deg_tgt = np.zeros((m_tgt,), dtype=np.float32)
                empty_tgt = np.ones((m_tgt,), dtype=np.float32)
                sr_tgt = np.zeros((m_tgt, avail_mask.shape[-1]), dtype=np.int8)

            b_idx, n_idx = torch.where(tmask_cpu)
            n_sc_tgt = batch["n_agents"][b_idx].numpy() - 1
            tgt_k_star_list.append(deg_tgt)
            tgt_empty_ns_list.append(empty_tgt)
            tgt_n_other_list.append(n_sc_tgt)
            tgt_sr_counts_list.append(sr_tgt)
        else:
            b_idx, n_idx = torch.where(tmask_cpu)

        if run_dense_audit and model.encoder.cfg.retriever_mode != "all":
            da = model.encoder.dense_audit_recall(past, avail_mask, agent_mask, aux, top_r=5)
            ca = da["crowded_agents"]
            if ca > 0:
                crowded_agents_sum += ca
                recall_top5_num += da["recall_top5"] * ca
                win_mass_num += da["win_mass_recall"] * ca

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

    # E-R4 density bins
    er4_bins: dict[str, dict] = {}
    if tgt_n_other_list:
        k_tgt_np = np.concatenate(tgt_k_star_list, axis=0)
        e_tgt_np = np.concatenate(tgt_empty_ns_list, axis=0)
        no_np = np.concatenate(tgt_n_other_list, axis=0)
        sr_tgt_np = np.concatenate(tgt_sr_counts_list, axis=0)
        for bname, lo, hi in (("<=3", 0, 3), ("4-8", 4, 8), ("9-16", 9, 16), (">16", 17, 10**6)):
            mask_b = (no_np >= lo) & (no_np <= hi)
            cnt_b = int(mask_b.sum())
            if cnt_b == 0:
                er4_bins[bname] = {"windows": 0}
                continue
            sr_b = sr_tgt_np[mask_b].reshape(-1)
            tot_b = max(len(sr_b), 1)
            er4_bins[bname] = {
                "windows": cnt_b,
                "mean_k_star": float(k_tgt_np[mask_b].mean()),
                "empty_admit_rate": float(e_tgt_np[mask_b].mean()),
                "minADE": float(metrics["minADE"][mask_b].mean()),
                "minFDE": float(metrics["minFDE"][mask_b].mean()),
                "J_cov": float(metrics["J_cov"][mask_b].mean()),
                "stop_exhausted_share": float((sr_b == 0).sum() / tot_b),
                "stop_ref_cutoff_share": float((sr_b == 1).sum() / tot_b),
                "stop_topp_share": float((sr_b == 2).sum() / tot_b),
                "stop_kmax_share": float((sr_b == 3).sum() / tot_b),
            }

    denom_t = max(tot_cnt, 1)
    sr_sum = max(sum(sr_counts), 1)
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
        "attn_entropy": float(tot_ent / denom_t),
        "s_ref_abs_mean": float(tot_s_ref_abs / denom_t),
        "s_nb_abs_mean": float(tot_s_nb_abs / max(tot_nb_cnt, 1)),
        "stop_reason_shares": {
            "exhausted": float(sr_counts[0] / sr_sum),
            "ref_cutoff": float(sr_counts[1] / sr_sum),
            "top_p": float(sr_counts[2] / sr_sum),
            "k_max": float(sr_counts[3] / sr_sum),
        },
        "er4_density_bins": er4_bins,
        "dense_audit_crowded_agents": int(crowded_agents_sum),
        "dense_audit_recall_top5": float(recall_top5_num / crowded_agents_sum) if crowded_agents_sum > 0 else None,
        "dense_audit_win_mass_recall": float(win_mass_num / crowded_agents_sum) if crowded_agents_sum > 0 else None,
    }
    return metrics, summary


def write_window_errors_csvgz(path: Path, m: dict[str, np.ndarray]) -> str:
    lines = ["window_key,track,recording,n_scene,fast,hard,crowded,minADE,minFDE,Top1_ADE,Top1_FDE,J_cov\n"]
    n = len(m["window_keys"])
    for i in range(n):
        lines.append(
            f"{m['window_keys'][i]},{m['tracks'][i]},{m['recordings'][i]},"
            f"{int(m['n_scene'][i])},{int(bool(m['fast'][i]))},{int(bool(m['hard'][i]))},{int(bool(m['crowded'][i]))},"
            f"{float(m['minADE'][i]):.6f},{float(m['minFDE'][i]):.6f},"
            f"{float(m['Top1_ADE'][i]):.6f},{float(m['Top1_FDE'][i]):.6f},{int(round(float(m['J_cov'][i])))}\n"
        )
    with gzip.open(path, "wt", encoding="utf-8", newline="\n", compresslevel=6) as f:
        f.writelines(lines)
    return sha256(path.read_bytes()).hexdigest()


def train_and_eval(
    data_root: str | Path,
    out_dir: str | Path,
    *,
    fold: str = "univ",
    arm: str = "R_mirror_prior",
    seed: int = 42,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    warmup_p_epochs: int = 5,
    anneal_p_epochs: int = 10,
    device: str = "cuda",
    max_train_scenes: int | None = None,
    max_val_scenes: int | None = None,
    max_test_scenes: int | None = None,
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    res_file = out_path / "RESULT.json"
    if res_file.is_file():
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
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_train = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        sampler.set_epoch(epoch)
        loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate_scenes)

        if cfg.selection_mode in ("M1", "M1_no_ste", "ref_topp"):
            p_cur, ref_gate_active = p_schedule(epoch, cfg.p_target, warmup_p_epochs, anneal_p_epochs)
        else:
            p_cur, ref_gate_active = cfg.p_target, True

        ep_loss = ep_wta = ep_anc = 0.0
        ep_steps = 0
        grad_pruned_sum = grad_sel_sum = grad_ref_sum = 0.0
        grad_steps = 0
        ep_k = ep_zero = ep_pi_self = ep_ent = ep_snb = ep_sref = 0.0
        ep_cnt = ep_nb_cnt = 0

        for step_idx, batch in enumerate(loader):
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            agent_mask = batch["agent_mask"].to(device)
            avail_mask = batch["avail_mask"].to(device)
            target_mask = batch["target_mask"].to(device)
            if not target_mask.any():
                continue

            past_aug, fut_aug = augment_scene_se2(past, future, aug_rng)
            E, frame_info, aux = model.encoder(
                past_aug, avail_mask, agent_mask, p_cur=p_cur, ref_gate_active=ref_gate_active
            )
            Y_world, logits, Y_local = model.decoder(E, frame_info)
            aux["Y_local"] = Y_local

            loss, detail = compute_total_loss(
                model, Y_world, logits, aux, fut_aug, target_mask, agent_mask, lam_anc=lam_anc,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {detail}")

            probe_grad = (step_idx == 0 or step_idx == len(loader) - 1) and aux["s_nb"].requires_grad and aux["s_nb"].shape[2] > 0
            if probe_grad:
                aux["s_nb"].retain_grad()
                if aux["s_ref"].requires_grad:
                    aux["s_ref"].retain_grad()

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
                if aux["s_ref"].grad is not None:
                    grad_ref_sum += float(aux["s_ref"].grad.detach().abs()[avail_mask].mean().item())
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
                cnt = int(avail_mask.sum().item())
                if cnt > 0:
                    ep_ent += float(aux["attn_entropy"][avail_mask].sum().item())
                    ep_sref += float(aux["s_ref"][avail_mask].abs().sum().item())
                    if m_nb.shape[2] > 0:
                        deg = m_nb.sum(dim=2).to(torch.float32)
                        ep_k += float(deg[avail_mask].sum().item())
                        ep_zero += float((deg[avail_mask] == 0).to(torch.float32).sum().item())
                        ep_pi_self += float(aux["pi_self"][avail_mask].sum().item())
                        p_av = aux["pool_avail"]
                        ep_snb += float(aux["s_nb"][p_av].abs().sum().item())
                        ep_nb_cnt += int(p_av.sum().item())
                    else:
                        ep_zero += float(cnt)
                        ep_pi_self += float(cnt)
                    ep_cnt += cnt

        ep_sec = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "p_cur": float(p_cur),
            "ref_gate_active": bool(ref_gate_active),
            "loss": float(ep_loss / max(ep_steps, 1)),
            "wta": float(ep_wta / max(ep_steps, 1)),
            "anc": float(ep_anc / max(ep_steps, 1)),
            "mean_k_star": float(ep_k / max(ep_cnt, 1)),
            "zero_nb_rate": float(ep_zero / max(ep_cnt, 1)),
            "mean_pi_self": float(ep_pi_self / max(ep_cnt, 1)),
            "attn_entropy": float(ep_ent / max(ep_cnt, 1)),
            "s_ref_abs_mean": float(ep_sref / max(ep_cnt, 1)),
            "s_nb_abs_mean": float(ep_snb / max(ep_nb_cnt, 1)),
            "grad_norm_pruned": float(grad_pruned_sum / max(grad_steps, 1)),
            "grad_norm_selected": float(grad_sel_sum / max(grad_steps, 1)),
            "grad_norm_ref": float(grad_ref_sum / max(grad_steps, 1)),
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

    test_metrics, test_sum = evaluate_dataset(
        ema.module, test_ds, device=device, batch_size=batch_size, run_dense_audit=True
    )
    metrics_path = out_path / "METRICS.npz"
    np.savez_compressed(metrics_path, **test_metrics)
    metrics_sha = sha256(metrics_path.read_bytes()).hexdigest()

    csv_path = out_path / "WINDOW_ERRORS.csv.gz"
    csv_sha = write_window_errors_csvgz(csv_path, test_metrics)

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
        "window_errors_sha256": csv_sha,
    }
    res_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fold", default="univ")
    p.add_argument("--arm", required=True, choices=tuple(ARM_SPECS_REF.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    res = train_and_eval(
        args.data, args.out, fold=args.fold, arm=args.arm, seed=args.seed,
        epochs=args.epochs, batch_size=args.batch_size, device=args.device,
    )
    print(json.dumps({"fold": args.fold, "arm": args.arm, "seed": args.seed, "test_summary": res["test_summary"], "elapsed_sec": res["elapsed_sec"]}), flush=True)


if __name__ == "__main__":
    main()

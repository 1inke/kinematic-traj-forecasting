"""Losses for Timeline-Continuation Intent-State Decoupled Decoder + Encoder v2.2 Spec."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from encoder_v22s import _safe_masked_softmax


def anchor_align_loss(
    encoder,
    aux: dict,
    agent_mask: Tensor,
    kappa: float = 0.5,
) -> Tensor:
    """High-weight neighbor position alignment using detached spatial attention weights beta_nb."""
    cfg = encoder.cfg
    if cfg.retriever_mode != "anchor":
        return aux["deltas"].sum() * 0.0

    pool_idx = aux["pool_idx"]
    pool_valid = aux["pool_valid"]
    pool_avail = aux["pool_avail"]
    explore_idx = aux["explore_idx"]
    explore_valid = aux["explore_valid"]
    if pool_idx.shape[2] == 0:
        return aux["deltas"].sum() * 0.0

    beta_nb = aux["beta_nb"].detach() * pool_avail.to(aux["deltas"].dtype)
    t = beta_nb.shape[-1]
    if cfg.use_time_decay and t > 1:
        idx = torch.arange(t, device=beta_nb.device, dtype=beta_nb.dtype)
        w_t = torch.exp(-(float(t - 1) - idx) / max(float(cfg.lam_t), 1.0e-4))
        w_t = w_t / w_t.sum().clamp(min=1.0e-6)
        w_pool = (beta_nb * w_t.view(1, 1, 1, t)).sum(dim=-1)
    else:
        w_pool = beta_nb.mean(dim=-1)

    w_pool = w_pool * pool_valid.to(w_pool.dtype)
    w_pool_sum = w_pool.sum(dim=-1, keepdim=True)
    has_pool_w = (w_pool_sum.squeeze(-1) > 1.0e-6) & agent_mask

    if explore_idx.shape[2] > 0:
        with torch.no_grad():
            _, s_exp, av_exp = encoder.score_candidates(
                aux["P"], aux["V"], aux["R"], aux["h0"], aux["avail_mask"],
                explore_idx, explore_valid,
                precomputed_w1=aux["w1_pre"].detach(),
                precomputed_w2=aux["w2_pre"].detach(),
            )
            sc_exp = ((s_exp - aux["s_self"].detach().unsqueeze(2)) / cfg.tau_s).masked_fill(~av_exp, -1.0e4).max(dim=-1).values
            w_exp = _safe_masked_softmax(sc_exp / 0.5, explore_valid, dim=-1)
        w_pool_norm = w_pool / w_pool_sum.clamp(min=1.0e-8)
        has_exp = explore_valid.any(dim=-1) & agent_mask
        w_all = torch.cat(
            (
                w_pool_norm * torch.where(has_exp, 0.75, 1.0).unsqueeze(-1),
                w_exp * torch.where(has_pool_w, 0.25, 1.0).unsqueeze(-1),
            ),
            dim=-1,
        )
        cand_idx = torch.cat((pool_idx, explore_idx), dim=2)
        has_any = has_pool_w | has_exp
    else:
        w_all = w_pool
        cand_idx = pool_idx
        has_any = has_pool_w

    if not has_any.any():
        return aux["deltas"].sum() * 0.0

    w_norm = w_all / w_all.sum(dim=-1, keepdim=True).clamp(min=1.0e-8)
    b, n, c = cand_idx.shape
    p_ref = aux["p_ref"]
    p_j_ref = torch.gather(p_ref, 1, cand_idx.reshape(b, n * c, 1).expand(-1, -1, 2)).reshape(b, n, c, 2)
    x_j = torch.einsum("bnji,bncj->bnci", aux["R"], p_j_ref - p_ref.unsqueeze(2))

    deltas = aux["deltas"]
    d2 = ((x_j.unsqueeze(3) - deltas.unsqueeze(2)) ** 2).sum(dim=-1)
    softmin_cost = -kappa * torch.logsumexp(-d2 / kappa, dim=-1)
    per_agent = (w_norm * softmin_cost).sum(dim=-1)
    return per_agent[has_any].mean()


def decoder_total_loss(
    model,
    Y_world: Tensor,
    logits: Tensor,
    aux: dict,
    gt_future: Tensor,
    target_mask: Tensor,
    agent_mask: Tensor,
    *,
    lam_anc: float = 0.1,
    w_cls: float = 1.0,
    w_ts: float = 1.0,
    w_m: float = 1.0,
    smooth_l1_beta: float = 0.5,
) -> tuple[Tensor, dict[str, float]]:
    """DeMo-aligned equal-weight loss: L_reg^WTA(ADE) + w_cls*L_cls + w_ts*L_ts + w_m*L_m + lam_anc*L_anc."""
    dec_tgt = aux.get("dec_tgt")
    if dec_tgt is not None:
        y_local = dec_tgt["Y_local"]
        conf = dec_tgt["logits"]
        y_ts_local = dec_tgt["Y_ts_local"]
        y_m_local = dec_tgt["Y_m_local"]
        p_ref = dec_tgt["p_ref"]
        R = dec_tgt["R"]
    else:
        y_local = aux["Y_local"][target_mask]
        conf = logits[target_mask]
        y_ts_local = None
        y_m_local = None
        p_ref = aux["p_ref"][target_mask]
        R = aux["R"][target_mask]

    if y_local.shape[0] == 0:
        zero = Y_world.sum() * 0.0
        return zero, {"reg": 0.0, "cls": 0.0, "ts": 0.0, "m": 0.0, "anc": 0.0, "total": 0.0}

    gt_tgt = gt_future[target_mask]
    gt_local = torch.einsum("mji,mtj->mti", R, gt_tgt - p_ref.unsqueeze(1))

    # Main WTA regression by minADE
    dist = torch.sqrt(((y_local - gt_local.unsqueeze(1)) ** 2).sum(dim=-1) + 1.0e-8)
    ade_k = dist.mean(dim=-1)  # [M, K]
    best_k = ade_k.detach().argmin(dim=-1)
    rows = torch.arange(y_local.shape[0], device=y_local.device)
    l_reg = F.smooth_l1_loss(
        y_local[rows, best_k], gt_local, beta=smooth_l1_beta, reduction="none"
    ).sum(dim=(-2, -1)).mean()

    l_cls = F.cross_entropy(conf, best_k)

    zero = Y_world.sum() * 0.0
    if y_ts_local is not None and w_ts > 0.0:
        l_ts = F.smooth_l1_loss(
            y_ts_local, gt_local, beta=smooth_l1_beta, reduction="none"
        ).sum(dim=(-2, -1)).mean()
    else:
        l_ts = zero

    if y_m_local is not None and w_m > 0.0:
        dist_m = torch.sqrt(((y_m_local - gt_local.unsqueeze(1)) ** 2).sum(dim=-1) + 1.0e-8)
        best_km = dist_m.mean(dim=-1).detach().argmin(dim=-1)
        l_m = F.smooth_l1_loss(
            y_m_local[rows, best_km], gt_local, beta=smooth_l1_beta, reduction="none"
        ).sum(dim=(-2, -1)).mean()
    else:
        l_m = zero

    l_anc = anchor_align_loss(model.encoder, aux, agent_mask) if lam_anc > 0.0 else zero
    total = l_reg + w_cls * l_cls + w_ts * l_ts + w_m * l_m + lam_anc * l_anc

    return total, {
        "reg": float(l_reg.detach().item()),
        "cls": float(l_cls.detach().item()),
        "ts": float(l_ts.detach().item()),
        "m": float(l_m.detach().item()),
        "anc": float(l_anc.detach().item()),
        "total": float(total.detach().item()),
    }

"""Adjusted multimodal trajectory loss and anchor coverage distillation loss (v2.1 §2.4)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def trajectory_loss(
    Y_world: Tensor,
    logits: Tensor,
    gt_future: Tensor,
    target_mask: Tensor,
    soft_weight: float = 0.15,
    cls_weight: float = 0.10,
    tau_resp: float = 0.10,
) -> tuple[Tensor, dict[str, float]]:
    """Variety WTA (ADE + 0.5*FDE) + soft responsibility + mode classification calibration."""
    pred = Y_world[target_mask]       # [M_act, K, T_pred, 2]
    conf = logits[target_mask]        # [M_act, K]
    gt = gt_future[target_mask]       # [M_act, T_pred, 2]
    if pred.shape[0] == 0:
        zero = Y_world.sum() * 0.0
        return zero, {"wta": 0.0, "soft": 0.0, "cls": 0.0}

    dist = torch.sqrt(((pred - gt.unsqueeze(1)) ** 2).sum(dim=-1) + 1.0e-8)  # [M_act, K, T_pred]
    ade_k = dist.mean(dim=-1)
    fde_k = dist[..., -1]
    joint_k = ade_k + 0.5 * fde_k

    best_k = joint_k.detach().argmin(dim=-1)
    rows = torch.arange(pred.shape[0], device=pred.device)
    l_wta = joint_k[rows, best_k].mean()

    resp = torch.softmax(-joint_k.detach() / tau_resp, dim=-1)
    l_soft = (resp * joint_k).sum(dim=-1).mean()
    l_cls = F.cross_entropy(conf, best_k)

    total = l_wta + soft_weight * l_soft + cls_weight * l_cls
    return total, {
        "wta": float(l_wta.detach().item()),
        "soft": float(l_soft.detach().item()),
        "cls": float(l_cls.detach().item()),
    }


def _teacher_rho(
    s_cand: Tensor,
    s_self: Tensor,
    cand_avail: Tensor,
    tau_s: float,
    teacher_mode: str,
    lam_t: float,
) -> Tensor:
    # s_cand: [B, N, C, T], s_self: [B, N, T], cand_avail: [B, N, C, T]
    q = torch.sigmoid((s_cand - s_self.unsqueeze(2)) / tau_s) * cand_avail.to(s_cand.dtype)
    if teacher_mode == "max_t":
        q_masked = q.masked_fill(~cand_avail, 0.0)
        return q_masked.max(dim=-1).values
    if teacher_mode == "time_decay":
        t = s_cand.shape[-1]
        w = torch.exp(-torch.arange(t - 1, -1, -1, device=s_cand.device, dtype=s_cand.dtype) / lam_t)
        w_eff = w.view(1, 1, 1, t) * cand_avail.to(s_cand.dtype)
        return (w_eff * q).sum(dim=-1) / w_eff.sum(dim=-1).clamp(min=1.0e-6)
    raise ValueError(f"Unknown teacher_mode={teacher_mode}")


def anchor_distill_loss(
    encoder,
    aux: dict,
    agent_mask: Tensor,
    kappa: float = 0.5,
) -> Tensor:
    """Compute time-decayed reranker-to-retriever anchor coverage distillation loss."""
    cfg = encoder.cfg
    if cfg.retriever_mode != "anchor":
        return aux["deltas"].sum() * 0.0

    pool_idx = aux["pool_idx"]
    pool_valid = aux["pool_valid"]
    explore_idx = aux["explore_idx"]
    explore_valid = aux["explore_valid"]

    if pool_idx.shape[2] == 0 and explore_idx.shape[2] == 0:
        return aux["deltas"].sum() * 0.0

    P = aux["P"]
    V = aux["V"]
    R = aux["R"]
    p_ref = aux["p_ref"]
    t_last = aux["t_last"]
    h0 = aux["h0"]
    avail_mask = aux["avail_mask"]
    s_self_det = aux["s_self"].detach()

    # Pool teacher scores (detached from scorer forward)
    rho_parts = []
    idx_parts = []
    val_parts = []

    if pool_idx.shape[2] > 0:
        rho_pool = _teacher_rho(
            aux["s_nb"].detach(), s_self_det, aux["pool_avail"],
            cfg.tau_s, cfg.teacher_mode, cfg.lam_t,
        )
        rho_parts.append(rho_pool)
        idx_parts.append(pool_idx)
        val_parts.append(pool_valid)

    if explore_idx.shape[2] > 0:
        with torch.no_grad():
            _, s_exp, av_exp = encoder.score_candidates(
                P, V, R, h0, avail_mask, explore_idx, explore_valid,
                precomputed_w1=aux["w1_pre"].detach(),
                precomputed_w2=aux["w2_pre"].detach(),
            )
            rho_exp = _teacher_rho(
                s_exp, s_self_det, av_exp,
                cfg.tau_s, cfg.teacher_mode, cfg.lam_t,
            )
        rho_parts.append(rho_exp)
        idx_parts.append(explore_idx)
        val_parts.append(explore_valid)

    rho_all = torch.cat(rho_parts, dim=2).detach()      # [B, N, C]
    cand_idx = torch.cat(idx_parts, dim=2)              # [B, N, C]
    cand_val = torch.cat(val_parts, dim=2)              # [B, N, C]
    rho_all = rho_all * cand_val.to(rho_all.dtype)

    # Local reference positions x_j = R_i^T (p_j(t_ref(j)) - p_i(T))
    # p_ref already holds each agent's last visible position (p(T) under full-obs, p(t_last) under open-obs)
    b, n, c = cand_idx.shape
    p_j_ref = torch.gather(p_ref, 1, cand_idx.reshape(b, n * c, 1).expand(-1, -1, 2)).reshape(b, n, c, 2)
    diff_world = p_j_ref - p_ref.unsqueeze(2)
    x_j = torch.einsum("bnji,bncj->bnci", R, diff_world)  # [B, N, C, 2]

    deltas = aux["deltas"]  # [B, N, K, 2], depends ONLY on offset_head + sg(z_i)
    d2 = ((x_j.unsqueeze(3) - deltas.unsqueeze(2)) ** 2).sum(dim=-1)  # [B, N, C, K]
    softmin_d2 = -kappa * torch.logsumexp(-d2 / kappa, dim=-1)  # [B, N, C]

    # Only supervise agents that actually have candidates (and valid agent_mask)
    has_cand = cand_val.any(dim=-1) & agent_mask
    if not has_cand.any():
        return deltas.sum() * 0.0

    num = (rho_all * softmin_d2).sum(dim=-1)
    den = rho_all.sum(dim=-1).clamp(min=1.0e-6)
    per_agent = num / den
    return per_agent[has_cand].mean()


def compute_total_loss(
    model,
    Y_world: Tensor,
    logits: Tensor,
    aux: dict,
    gt_future: Tensor,
    target_mask: Tensor,
    agent_mask: Tensor,
    lam_anc: float = 0.1,
    lam_l0: float = 1.0e-3,
    soft_weight: float = 0.15,
    cls_weight: float = 0.10,
) -> tuple[Tensor, dict[str, float]]:
    l_traj, detail = trajectory_loss(
        Y_world, logits, gt_future, target_mask, soft_weight=soft_weight, cls_weight=cls_weight
    )
    l_anc = anchor_distill_loss(model.encoder, aux, agent_mask) if lam_anc > 0.0 else (Y_world.sum() * 0.0)
    l_l0 = aux["l0_loss"] if aux.get("l0_loss") is not None else (Y_world.sum() * 0.0)
    total = l_traj + lam_anc * l_anc + lam_l0 * l_l0
    detail["anc"] = float(l_anc.detach().item())
    detail["l0"] = float(l_l0.detach().item())
    detail["total"] = float(total.detach().item())
    return total, detail

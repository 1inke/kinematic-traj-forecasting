"""Losses for EXP-ANC-SUP: trajectory WTA/soft/cls + beta_nb vs GT future-encounter anchor alignment."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from encoder_v22s import _safe_masked_softmax


def trajectory_loss(
    Y_world: Tensor,
    logits: Tensor,
    gt_future: Tensor,
    target_mask: Tensor,
    soft_weight: float = 0.15,
    cls_weight: float = 0.10,
    tau_resp: float = 0.10,
) -> tuple[Tensor, dict[str, float]]:
    pred = Y_world[target_mask]
    conf = logits[target_mask]
    gt = gt_future[target_mask]
    if pred.shape[0] == 0:
        zero = Y_world.sum() * 0.0
        return zero, {"wta": 0.0, "soft": 0.0, "cls": 0.0}

    dist = torch.sqrt(((pred - gt.unsqueeze(1)) ** 2).sum(dim=-1) + 1.0e-8)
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


def anchor_align_loss(
    encoder,
    aux: dict,
    agent_mask: Tensor,
    kappa: float = 0.5,
) -> Tensor:
    """Section 2.2 High-weight neighbor position alignment using detached spatial attention weights beta_nb."""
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

    beta_nb = aux["beta_nb"].detach() * pool_avail.to(aux["deltas"].dtype)  # [B, N, M, T]
    t = beta_nb.shape[-1]
    if cfg.use_time_decay and t > 1:
        idx = torch.arange(t, device=beta_nb.device, dtype=beta_nb.dtype)
        w_t = torch.exp(-(float(t - 1) - idx) / max(float(cfg.lam_t), 1.0e-4))
        w_t = w_t / w_t.sum().clamp(min=1.0e-6)
        w_pool = (beta_nb * w_t.view(1, 1, 1, t)).sum(dim=-1)  # [B, N, M]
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
    softmin_cost = -kappa * torch.logsumexp(-d2 / kappa, dim=-1)  # [B, N, C]

    per_agent = (w_norm * softmin_cost).sum(dim=-1)
    return per_agent[has_any].mean()


def gt_encounter_anchor_loss(
    encoder,
    aux: dict,
    gt_future: Tensor,
    target_mask: Tensor,
    r_lab: float = 1.0,
    kappa: float = 0.5,
) -> Tensor:
    """Full-scene anchor alignment supervised by ground-truth future encounter proximity <= r_lab."""
    cfg = encoder.cfg
    deltas = aux["deltas"]
    b, n, _ = aux["p_ref"].shape
    if cfg.retriever_mode != "anchor" or n <= 1:
        return deltas.sum() * 0.0

    with torch.no_grad():
        eye = torch.eye(n, dtype=torch.bool, device=gt_future.device).unsqueeze(0)
        both_target = target_mask.unsqueeze(2) & target_mask.unsqueeze(1) & (~eye)
        # Same-timestep future distance d_ij = min_t ||fut_i(t) - fut_j(t)||_2
        fut_diff = gt_future.unsqueeze(2) - gt_future.unsqueeze(1)  # [B, N, N, T_fut, 2]
        d_ij = torch.linalg.vector_norm(fut_diff, dim=-1).min(dim=-1).values  # [B, N, N]
        w_ij = (both_target & (d_ij <= float(r_lab))).to(deltas.dtype)
        w_sum = w_ij.sum(dim=-1, keepdim=True)
        has_pos = (w_sum.squeeze(-1) > 0.5) & target_mask

    if not has_pos.any():
        return deltas.sum() * 0.0

    p_ref = aux["p_ref"]  # [B, N, 2]
    dp = p_ref.unsqueeze(1) - p_ref.unsqueeze(2)  # [B, N, N, 2]: dp[:, i, j] = p_j(T) - p_i(T)
    x_j = torch.einsum("bnji,bnmj->bnmi", aux["R"], dp)  # [B, N, N, 2]

    d2 = ((x_j.unsqueeze(3) - deltas.unsqueeze(2)) ** 2).sum(dim=-1)  # [B, N, N, K]
    softmin_cost = -kappa * torch.logsumexp(-d2 / kappa, dim=-1)  # [B, N, N]

    w_norm = w_ij / w_sum.clamp(min=1.0)
    per_agent = (w_norm * softmin_cost).sum(dim=-1)  # [B, N]
    return per_agent[has_pos].mean()


def compute_total_loss(
    model,
    Y_world: Tensor,
    logits: Tensor,
    aux: dict,
    gt_future: Tensor,
    target_mask: Tensor,
    agent_mask: Tensor,
    lam_anc: float = 0.1,
    anc_label: str = "beta",
    r_lab: float = 1.0,
    soft_weight: float = 0.15,
    cls_weight: float = 0.10,
) -> tuple[Tensor, dict[str, float]]:
    l_traj, detail = trajectory_loss(
        Y_world, logits, gt_future, target_mask, soft_weight=soft_weight, cls_weight=cls_weight
    )
    if lam_anc > 0.0 and anc_label == "gt":
        l_anc = gt_encounter_anchor_loss(model.encoder, aux, gt_future, target_mask, r_lab=r_lab)
    elif lam_anc > 0.0 and anc_label == "beta":
        l_anc = anchor_align_loss(model.encoder, aux, agent_mask)
    else:
        l_anc = Y_world.sum() * 0.0

    total = l_traj + lam_anc * l_anc
    detail["traj"] = float(l_traj.detach().item())
    detail["anc"] = float(l_anc.detach().item())
    detail["total"] = float(total.detach().item())
    return total, detail

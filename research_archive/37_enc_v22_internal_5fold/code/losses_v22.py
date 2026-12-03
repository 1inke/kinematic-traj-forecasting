"""v2.2 losses: Focused max_t teacher + bounded log1p(d^2) anchor loss + mild sparsity tie-breaker."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from encoder_v22 import _safe_masked_softmax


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


def _max_margin_score(
    s_cand: Tensor,
    s_self: Tensor,
    cand_avail: Tensor,
    tau_s: float,
) -> Tensor:
    margin = (s_cand - s_self.unsqueeze(2)) / tau_s
    return margin.masked_fill(~cand_avail, -1.0e4).max(dim=-1).values


def anchor_distill_loss(
    encoder,
    aux: dict,
    agent_mask: Tensor,
    kappa: float = 0.5,
    temp_distill: float = 0.5,
) -> Tensor:
    """Fix #3: Temperature-sharpened max_t teacher over pool U explore + bounded log1p(d^2) cost."""
    cfg = encoder.cfg
    if cfg.retriever_mode != "anchor":
        return aux["deltas"].sum() * 0.0

    pool_idx = aux["pool_idx"]
    pool_valid = aux["pool_valid"]
    explore_idx = aux["explore_idx"]
    explore_valid = aux["explore_valid"]
    if pool_idx.shape[2] == 0 and explore_idx.shape[2] == 0:
        return aux["deltas"].sum() * 0.0

    s_self_det = aux["s_self"].detach()
    sc_parts, idx_parts, val_parts = [], [], []

    if pool_idx.shape[2] > 0:
        sc_pool = _max_margin_score(aux["s_nb"].detach(), s_self_det, aux["pool_avail"], cfg.tau_s)
        sc_parts.append(sc_pool)
        idx_parts.append(pool_idx)
        val_parts.append(pool_valid)

    if explore_idx.shape[2] > 0:
        with torch.no_grad():
            _, s_exp, av_exp = encoder.score_candidates(
                aux["P"], aux["V"], aux["R"], aux["h0"], aux["avail_mask"],
                explore_idx, explore_valid,
                precomputed_w1=aux["w1_pre"].detach(),
                precomputed_w2=aux["w2_pre"].detach(),
            )
            sc_exp = _max_margin_score(s_exp, s_self_det, av_exp, cfg.tau_s)
        sc_parts.append(sc_exp)
        idx_parts.append(explore_idx)
        val_parts.append(explore_valid)

    sc_all = torch.cat(sc_parts, dim=2).detach()
    cand_idx = torch.cat(idx_parts, dim=2)
    cand_val = torch.cat(val_parts, dim=2)

    has_cand = cand_val.any(dim=-1) & agent_mask
    if not has_cand.any():
        return aux["deltas"].sum() * 0.0

    rho_norm = _safe_masked_softmax(sc_all / temp_distill, cand_val, dim=-1).detach()

    b, n, c = cand_idx.shape
    p_ref = aux["p_ref"]
    p_j_ref = torch.gather(p_ref, 1, cand_idx.reshape(b, n * c, 1).expand(-1, -1, 2)).reshape(b, n, c, 2)
    x_j = torch.einsum("bnji,bncj->bnci", aux["R"], p_j_ref - p_ref.unsqueeze(2))

    deltas = aux["deltas"]
    d2 = ((x_j.unsqueeze(3) - deltas.unsqueeze(2)) ** 2).sum(dim=-1)
    log_d2 = torch.log1p(d2)
    softmin_cost = -kappa * torch.logsumexp(-log_d2 / kappa, dim=-1)  # [B, N, C]

    per_agent = (rho_norm * softmin_cost).sum(dim=-1)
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
    lam_sp: float = 0.0,
    soft_weight: float = 0.15,
    cls_weight: float = 0.10,
) -> tuple[Tensor, dict[str, float]]:
    l_traj, detail = trajectory_loss(
        Y_world, logits, gt_future, target_mask, soft_weight=soft_weight, cls_weight=cls_weight
    )
    l_anc = anchor_distill_loss(model.encoder, aux, agent_mask) if lam_anc > 0.0 else (Y_world.sum() * 0.0)

    # Fix #4: Mild sparsity tie-breaker for M1
    q_prob = aux.get("q_prob")
    p_av = aux.get("pool_avail")
    if lam_sp > 0.0 and q_prob is not None and p_av is not None and p_av.any():
        l_sp = q_prob[p_av].mean()
    else:
        l_sp = Y_world.sum() * 0.0

    total = l_traj + lam_anc * l_anc + lam_sp * l_sp
    detail["anc"] = float(l_anc.detach().item())
    detail["sp"] = float(l_sp.detach().item())
    detail["total"] = float(total.detach().item())
    return total, detail

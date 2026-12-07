"""Total loss combining trajectory WTA loss and N2 admission price loss."""
from __future__ import annotations

import torch
from torch import Tensor

from encoder_n2 import price_loss
from losses_anc_sup import trajectory_loss


def compute_n2_loss(
    Y_world: Tensor,
    logits: Tensor,
    aux: dict,
    gt_future: Tensor,
    target_mask: Tensor,
    avail_mask: Tensor,
    *,
    lam_cur: float = 0.0,
    soft_weight: float = 0.15,
    cls_weight: float = 0.10,
) -> tuple[Tensor, dict[str, float]]:
    l_traj, detail = trajectory_loss(
        Y_world, logits, gt_future, target_mask, soft_weight=soft_weight, cls_weight=cls_weight
    )
    q_prob = aux.get("q_prob")
    if q_prob is not None:
        l_price = price_loss(q_prob, avail_mask, target_mask)
    else:
        l_price = Y_world.sum() * 0.0

    if lam_cur > 0.0 and q_prob is not None:
        total = l_traj + float(lam_cur) * l_price
    else:
        total = l_traj

    detail["traj"] = float(l_traj.detach().item())
    detail["price"] = float(l_price.detach().item())
    detail["lam_cur"] = float(lam_cur)
    detail["total"] = float(total.detach().item())
    return total, detail

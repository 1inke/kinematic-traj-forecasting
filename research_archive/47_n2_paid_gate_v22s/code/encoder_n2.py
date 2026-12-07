"""N2 paid-admission gate for EncoderV22Spec (Phase 43 code base)."""
from __future__ import annotations

import torch
from torch import Tensor

from encoder_v22s import EncoderV22Spec


def select_gate_n2(
    s_nb: Tensor,
    s_self: Tensor,
    pool_avail: Tensor,
    avail_mask: Tensor,
    tau_s: float,
    gate_on: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """s_nb, pool_avail: [B, N, M, T]; s_self, avail_mask: [B, N, T]."""
    delta = (s_nb - s_self.unsqueeze(2)) / tau_s
    q_prob = torch.sigmoid(delta) * pool_avail.to(s_nb.dtype)
    if gate_on:
        m_nb = (delta > 0.0) & pool_avail
    else:
        m_nb = pool_avail.clone()
    gamma_nb = (m_nb.to(s_nb.dtype) + q_prob - q_prob.detach()) * pool_avail.to(s_nb.dtype)
    # pi_self proxy for logging only: fraction of available slots rejected
    n_av = pool_avail.to(s_nb.dtype).sum(dim=2).clamp(min=1.0)
    pi_self = 1.0 - m_nb.to(s_nb.dtype).sum(dim=2) / n_av
    return m_nb, gamma_nb, pi_self, q_prob


def price_loss(q_prob: Tensor, avail_mask: Tensor, target_mask: Tensor) -> Tensor:
    """Expected admitted neighbors per available target-frame."""
    tf = (avail_mask & target_mask.unsqueeze(-1)).to(q_prob.dtype)  # [B, N, T]
    num = (q_prob.sum(dim=2) * tf).sum()
    return num / tf.sum().clamp(min=1.0)


def lam_schedule(epoch: int, lam_star: float, warmup: int = 5, ramp: int = 10) -> tuple[float, bool]:
    """Aligned epoch schedule for N2 replacing p_schedule."""
    if epoch <= warmup:
        return 0.0, False
    if epoch <= warmup + ramp:
        return float(lam_star) * float(epoch - warmup) / float(ramp), True
    return float(lam_star), True


class EncoderN2(EncoderV22Spec):
    """selection_mode='N2' handled here; every other mode falls through to EncoderV22Spec."""

    n2_gate_on: bool = True

    def _select_gate(self, s_nb, s_self, pool_avail, avail_mask, p_cur):
        if self.cfg.selection_mode != "N2":
            return super()._select_gate(s_nb, s_self, pool_avail, avail_mask, p_cur)
        b, n, m, t = s_nb.shape
        if m == 0:
            ones_self = torch.ones((b, n, t), dtype=s_self.dtype, device=s_self.device)
            return (
                torch.zeros((b, n, 0, t), dtype=torch.bool, device=s_nb.device),
                torch.zeros((b, n, 0, t), dtype=s_nb.dtype, device=s_nb.device),
                ones_self,
                s_nb.new_zeros((b, n, 0, t)),
            )
        return select_gate_n2(s_nb, s_self, pool_avail, avail_mask, self.cfg.tau_s, gate_on=self.n2_gate_on)

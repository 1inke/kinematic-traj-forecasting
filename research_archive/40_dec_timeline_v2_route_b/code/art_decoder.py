"""ART/MART-inspired basic non-autoregressive multi-modal decoder."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class ARTNonARDecoder(nn.Module):
    """Basic one-shot non-autoregressive K-mode MLP decoder in local SE(2) coordinates."""

    def __init__(
        self,
        d_model: int = 64,
        num_modes: int = 20,
        pred_len: int = 12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_modes = num_modes
        self.pred_len = pred_len

        self.mode_emb = nn.Parameter(torch.zeros(num_modes, d_model))
        nn.init.normal_(self.mode_emb, std=0.05)

        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.disp_head = nn.Linear(d_model, pred_len * 2)
        self.conf_head = nn.Linear(d_model, 1)

    def forward(self, E: Tensor, frame_info: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Predict local & world K-mode trajectories plus mode logits."""
        b, n, d = E.shape
        p_ref, R = frame_info
        h = E.unsqueeze(2) + self.mode_emb.view(1, 1, self.num_modes, d)
        feat = self.net(h)
        dY = self.disp_head(feat).reshape(b, n, self.num_modes, self.pred_len, 2)
        Y_local = torch.cumsum(dY, dim=-2)
        Y_world = p_ref[:, :, None, None, :] + torch.einsum("bnij,bnktj->bnkti", R, Y_local)
        logits = self.conf_head(feat).squeeze(-1)  # [B, N, K]
        return Y_world, logits, Y_local


class TrajectoryV21Model(nn.Module):
    """Full Encoder v2.1 + ART Non-AR Decoder model wrapper."""

    def __init__(self, encoder: nn.Module, decoder: ARTNonARDecoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        P: Tensor,
        avail_mask: Tensor,
        agent_mask: Tensor,
        p_cur: float | None = None,
    ) -> tuple[Tensor, Tensor, dict]:
        E, frame_info, aux = self.encoder(P, avail_mask, agent_mask, p_cur=p_cur)
        Y_world, logits, Y_local = self.decoder(E, frame_info)
        aux["Y_local"] = Y_local
        return Y_world, logits, aux

"""EXP-BZ-SEL decoder additions on top of bezier_decoder_v3 (Phase 54).

New pieces
  gate_feat = "phi5" (Phase 54 C3phi, default) | "phi6" (phi5 + log(rel_second_diff + 0.05))
  init_scale: multiplies the free_head init weight and bias (C1_init2 uses 2.0)
  velocity_bank_fast: the five velocity estimators as one fixed linear map of the 8 observed positions
  rel_second_diff:    mean |second difference| / (mean |first difference| + 0.02) over observed frames
  ARTWithPrior:       Phase 48 ART decoder + the same kinematic prior added in output space (t * v_hat)

With gate_feat="phi5" and init_scale=1.0 the decoder is bit-identical to v3 (unit test MC-V4).
Requires bezier_decoder_v2.py and bezier_decoder_v3.py (research_archive/54_exp_bzn_v22s/code) on sys.path.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn as nn
from torch import Tensor

import bezier_decoder_v2 as V2
import bezier_decoder_v3 as V3
from bezier_decoder_v2 import VEL_NAMES

KX_EPS = 0.02      # m/frame, denominator guard of rel_second_diff
KX_LOG_EPS = 0.05  # inside log() of the phi6 feature
FEAT_EPS = 0.02    # == BZConfig.gate_feat_eps (phi5 part)


# ----------------------------------------------------------------------------- kinematic inputs
def _fast_matrix(T: int = 8) -> Tensor:
    """[5, T] rows: zero, last, mean2, mean4, ls8 (least-squares slope over all T frames)."""
    M = torch.zeros(5, T, dtype=torch.float64)
    M[1, T - 1], M[1, T - 2] = 1.0, -1.0
    M[2, T - 1], M[2, T - 3] = 0.5, -0.5
    M[3, T - 1], M[3, T - 5] = 0.25, -0.25
    t = torch.arange(T, dtype=torch.float64)
    M[4] = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
    return M.float()


_M8 = _fast_matrix(8)


def velocity_bank_fast(P: Tensor) -> Tensor:
    """P [B,N,8,2] with every frame observed -> [B,N,5,2] (VEL_NAMES order), m/frame."""
    return torch.einsum("vt,bntd->bnvd", _M8.to(P.device, P.dtype), P)


def velocity_bank_auto(P: Tensor, avail_mask: Tensor, t_last: Tensor) -> Tensor:
    """Fast path when all frames are observed and t_last is the final frame (always true for the
    ETH/UCY scene builder, which keeps only agents present in all 8 observed frames); else v2 path."""
    T = P.shape[2]
    if T == 8 and bool(avail_mask.all()) and bool((t_last == T - 1).all()):
        return velocity_bank_fast(P)
    return V2.velocity_bank(P, avail_mask, t_last)


def rel_second_diff(P: Tensor, avail_mask: Tensor) -> Tensor:
    """[B,N,1]: mean_t |p_t - 2p_{t-1} + p_{t-2}| / (mean_t |p_t - p_{t-1}| + KX_EPS), observed frames only.
    Rotation/translation invariant. Matches rehearse_lib.a2_rel on fully observed windows."""
    d = P.diff(dim=2)
    a = d.diff(dim=2)
    md = (avail_mask[..., 1:] & avail_mask[..., :-1]).to(P.dtype)
    ma = md[..., 1:] * md[..., :-1]
    num = (a.norm(dim=-1) * ma).sum(-1) / ma.sum(-1).clamp(min=1.0)
    den = (d.norm(dim=-1) * md).sum(-1) / md.sum(-1).clamp(min=1.0)
    return (num / (den + KX_EPS)).unsqueeze(-1)


def kin_features(vb_local: Tensor, kx: Tensor | None) -> Tensor:
    """phi5 (== V2.BezierFreeDecoderV2.gate_features) and, if kx is given, the phi6 extra column."""
    sp = vb_local[..., 1:, :].norm(dim=-1)
    jit = (vb_local[..., 1, :] - vb_local[..., 4, :]).norm(dim=-1, keepdim=True)
    f = torch.log(torch.cat([sp, jit], -1) + FEAT_EPS)
    if kx is not None:
        f = torch.cat([f, torch.log(kx + KX_LOG_EPS)], -1)
    return f


def _gate_head(n_in: int, bias_last: float) -> nn.Linear:
    g = nn.Linear(n_in, len(VEL_NAMES))
    nn.init.zeros_(g.weight)
    with torch.no_grad():
        g.bias.zero_()
        g.bias[VEL_NAMES.index("last")] = bias_last
    return g


# ----------------------------------------------------------------------------- Bezier head v4
@dataclass(frozen=True)
class BZ4Config(V3.BZ3Config):
    gate_feat: str = "phi5"         # "phi5" | "phi6"   (phi6 requires prior="gate", gate_input="phi")
    init_scale: float = 1.0


class BezierFreeDecoderV4(V3.BezierFreeDecoderV3):
    def __init__(self, cfg: BZ4Config = BZ4Config()) -> None:
        super().__init__(cfg)
        if cfg.gate_feat == "phi6":
            assert cfg.prior == "gate" and cfg.gate_input == "phi", "phi6 is defined for the phi-only gate"
            self.gate_head = _gate_head(6, cfg.gate_bias_last)
        if cfg.init_scale != 1.0:
            with torch.no_grad():
                self.free_head.weight.mul_(cfg.init_scale)
                self.free_head.bias.mul_(cfg.init_scale)
        self._kx: Tensor | None = None

    def gate_features(self, vb: Tensor) -> Tensor:
        if self.cfg.gate_feat == "phi6":
            if self._kx is None:
                raise ValueError("phi6 gate needs kin_extra = rel_second_diff(P, avail_mask)")
            return kin_features(vb, self._kx)
        return super().gate_features(vb)

    def forward(self, E: Tensor, frame_info, v_bank: Tensor, kin_extra: Tensor | None = None):
        self._kx = kin_extra
        try:
            return super().forward(E, frame_info, v_bank)
        finally:
            self._kx = None

    @torch.no_grad()
    def folded(self) -> "FoldedV4":
        return FoldedV4(self)


class FoldedV4(nn.Module):
    """Inference-only folded head that also forwards kin_extra to the gate."""

    def __init__(self, dec: BezierFreeDecoderV4) -> None:
        super().__init__()
        self.dec = dec
        self.inner = V3.BezierFreeDecoderV3.folded(dec)

    @torch.no_grad()
    def forward(self, E: Tensor, frame_info, v_bank: Tensor, kin_extra: Tensor | None = None):
        self.dec._kx = kin_extra
        try:
            return self.inner(E, frame_info, v_bank)
        finally:
            self.dec._kx = None


def make_decoder(cfg_overrides: dict) -> BezierFreeDecoderV4:
    return BezierFreeDecoderV4(replace(BZ4Config(), **cfg_overrides))


# ----------------------------------------------------------------------------- ART + prior (attribution arms)
class ARTWithPrior(nn.Module):
    """Phase 48 ARTNonARDecoder plus a kinematic prior in output space:
         Y_local[k, t] = cumsum(dY_k)[t] + t * v_hat_local
       prior = "last" (fixed last-step velocity) | "phi6" (phi-only gate over the velocity bank, 35 params).
       With the ART output zeroed, Y_local equals t * v_hat exactly (unit test MC-AP)."""

    def __init__(self, art: nn.Module, prior: str = "last", pred_len: int = 12, gate_bias_last: float = 2.0) -> None:
        super().__init__()
        assert prior in ("last", "phi6")
        self.art, self.prior = art, prior
        if prior == "phi6":
            self.gate_head = _gate_head(6, gate_bias_last)
        self.register_buffer("tvec", torch.arange(1, pred_len + 1, dtype=torch.float32).view(1, 1, 1, pred_len, 1))

    def forward(self, E: Tensor, frame_info, v_bank: Tensor, kin_extra: Tensor | None = None):
        _, logits, Y_art = self.art(E, frame_info)
        p_ref, R = frame_info
        vb_loc = torch.einsum("bnji,bnvj->bnvi", R, v_bank)
        w = None
        if self.prior == "last":
            v = vb_loc[..., 1, :]
        else:
            if kin_extra is None:
                raise ValueError("phi6 prior needs kin_extra")
            w = torch.softmax(self.gate_head(kin_features(vb_loc, kin_extra)), dim=-1)
            v = (w.unsqueeze(-1) * vb_loc).sum(-2)
        Y_local = Y_art + self.tvec * v[:, :, None, None, :]
        Y_world = p_ref[:, :, None, None, :] + torch.einsum("bnij,bnktj->bnkti", R, Y_local)
        return Y_world, logits, Y_local, {"gate_w": w, "v_hat_local": v}

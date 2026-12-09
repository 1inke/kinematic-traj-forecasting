"""EXP-BZ-OPT core module: free Bezier head v2 (prior/center/spread variants).

Drop-in replacement for the Phase 52 A1/A1B free head (cp_codebook_decoder.CPCBDecoder, head="free").
Only the decoder changes; encoder, loss (L_v2b + I-B vel/dir), data, schedule are identical to Phase 52.

P_k (local frame, P0 = 0 dropped, m = n free control points):

    c      = prior(v_bank, gate)  [+ dmu(E)            if center_head]
    r_k    = free_head(trunk(E + mode_emb_k))
    r_k    = r_k - mean_k r_k                           if center_head   (identifiable centre)
    P_k    = c + s(E) * r_k                             (s = 1 unless spread_scale)
    Y_k[t] = sum_c B[t, c] P_k[c]

prior(.) = coef * v_hat (local), coef = T*i/n, so with r = dmu = 0 the output is exactly t * v_hat.
v_hat   = one of {0, last, mean2, mean4, ls8} (fixed) or a softmax-gated mix of them ("gate").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

VEL_NAMES = ("zero", "last", "mean2", "mean4", "ls8")          # order of v_bank along dim -2
LS_WIN = 8                                                      # frames used by ls8 (incl. t_last)


@dataclass(frozen=True)
class BZConfig:
    d_model: int = 64
    num_modes: int = 20
    pred_len: int = 12
    dt: float = 0.4
    bezier_order: int = 5               # S1: 4, S2: 6
    prior: str = "last"                 # "none" | "last" | "mean2" | "mean4" | "ls8" | "gate"
    gate_bias_last: float = 2.0         # init: softmax weight on 'last' = e^2/(e^2+4) = 0.649
    gate_feat_eps: float = 0.02         # m/frame, inside log() of the gate's kinematic features
    center_head: bool = False           # C4/C5: shared centre offset dmu(E), zero-mean residuals
    spread_scale: bool = False          # S3: P_k = c + s(E) r_k, s = softplus(.) + s_min, s(init) = 1
    s_min: float = 0.05
    dropout: float = 0.1


# ----------------------------------------------------------------------------- velocity bank


def velocity_bank(P: Tensor, avail_mask: Tensor, t_last: Tensor) -> Tensor:
    """World-frame velocity estimates at t_last, m/frame. P [B,N,T,2], avail_mask [B,N,T] bool,
    t_last [B,N] long. Returns [B,N,5,2] in VEL_NAMES order. Only available frames are used; if fewer
    frames exist than an estimator needs, it uses all available frames (k_eff = min(k, n_avail-1));
    with a single available frame every estimator is 0.
    'last' equals encoder_v22s V[t_last] (V[:, :, 0] := V[:, :, 1] convention included)."""
    b, n, T, _ = P.shape
    dev = P.device
    t_idx = torch.arange(T, device=dev).view(1, 1, T)
    # frames inside [t_last - LS_WIN + 1, t_last] that are available
    in_win = (t_idx <= t_last.unsqueeze(-1)) & (t_idx > (t_last.unsqueeze(-1) - LS_WIN)) & avail_mask
    n_av = in_win.sum(-1)                                                  # [B,N]

    def at(t: Tensor) -> Tensor:
        return torch.gather(P, 2, t.clamp(0, T - 1).view(b, n, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)

    p_last = at(t_last)
    out = [torch.zeros_like(p_last)]
    for k in (1, 2, 4):
        k_eff = torch.minimum(torch.full_like(t_last, k), (n_av - 1).clamp(min=0))
        v = (p_last - at(t_last - k_eff)) / k_eff.clamp(min=1).unsqueeze(-1).to(P.dtype)
        out.append(torch.where((k_eff > 0).unsqueeze(-1), v, torch.zeros_like(v)))
    # ls8: least-squares slope over available frames in the window
    w = in_win.to(P.dtype)                                                 # [B,N,T]
    tt = t_idx.to(P.dtype).expand(b, n, T)
    sw = w.sum(-1, keepdim=True).clamp(min=1.0)
    t_bar = (w * tt).sum(-1, keepdim=True) / sw
    p_bar = (w.unsqueeze(-1) * P).sum(-2, keepdim=True) / sw.unsqueeze(-1)
    dt_ = (tt - t_bar) * w
    num = (dt_.unsqueeze(-1) * (P - p_bar)).sum(-2)
    den = (dt_ * (tt - t_bar)).sum(-1, keepdim=True)
    v_ls = torch.where(den > 1e-6, num / den.clamp(min=1e-6), torch.zeros_like(num))
    out.append(v_ls)
    return torch.stack(out, dim=-2)                                        # [B,N,5,2]


# ----------------------------------------------------------------------------- bases


def _bernstein(n: int, t: np.ndarray) -> np.ndarray:
    i = np.arange(n + 1)
    comb = np.array([math.comb(n, k) for k in i], dtype=np.float64)
    return comb[None] * (1 - t[:, None]) ** (n - i[None]) * t[:, None] ** i[None]


def build_bases(n: int, T: int) -> dict[str, Tensor]:
    """Same definitions as cp_codebook_decoder.build_bases (output='bezier')."""
    t = np.arange(1, T + 1) / T
    B = _bernstein(n, t)[:, 1:]
    tm = (np.arange(1, T + 1) - 0.5) / T
    Bm = _bernstein(n - 1, tm)
    M = np.zeros((n, n + 1))
    M[np.arange(n), np.arange(n)] = -1.0
    M[np.arange(n), np.arange(1, n + 1)] = 1.0
    Dv = (n / T) * Bm @ M[:, 1:]
    coef = T * np.arange(1, n + 1) / n
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    return {"B": f(B), "Dv": f(Dv), "coef": f(coef)}


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


# ----------------------------------------------------------------------------- decoder


class BezierFreeDecoderV2(nn.Module):
    def __init__(self, cfg: BZConfig = BZConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        d, K, n = cfg.d_model, cfg.num_modes, cfg.bezier_order
        for k, v in build_bases(n, cfg.pred_len).items():
            self.register_buffer(k, v)
        self.m = n
        self.end_row = n - 1
        # identical to Phase 52 free head
        self.trunk = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(cfg.dropout), nn.Linear(d, d), nn.GELU()
        )
        self.mode_emb = nn.Parameter(torch.randn(K, d) * 0.05)
        self.free_head = nn.Linear(d, n * 2)
        self.conf_head = nn.Linear(d, 1)
        # new pieces (created only when used, so parameter counts are exact per arm)
        if cfg.prior == "gate":
            self.gate_head = nn.Linear(d + 5, len(VEL_NAMES))
            nn.init.zeros_(self.gate_head.weight)
            with torch.no_grad():
                self.gate_head.bias.zero_()
                self.gate_head.bias[VEL_NAMES.index("last")] = cfg.gate_bias_last
        if cfg.center_head:
            self.center = nn.Linear(d, n * 2)
            nn.init.zeros_(self.center.weight)
            nn.init.zeros_(self.center.bias)
        if cfg.spread_scale:
            self.scale_head = nn.Linear(d, 1)
            nn.init.zeros_(self.scale_head.weight)
            nn.init.constant_(self.scale_head.bias, _inv_softplus(1.0 - cfg.s_min))

    # ---------------------------------------------------------------- pieces
    def gate_features(self, vb: Tensor) -> Tensor:
        """Rotation-invariant kinematic features [B,N,5]: log speeds of last/mean2/mean4/ls8, log jitter."""
        eps = self.cfg.gate_feat_eps
        sp = vb[..., 1:, :].norm(dim=-1)                                     # [B,N,4]
        jit = (vb[..., 1, :] - vb[..., 4, :]).norm(dim=-1, keepdim=True)     # |last - ls8|
        return torch.log(torch.cat([sp, jit], -1) + eps)

    def v_hat(self, E: Tensor, vb: Tensor) -> tuple[Tensor, Tensor | None]:
        p = self.cfg.prior
        if p == "none":
            return vb[..., 0, :], None
        if p == "gate":
            w = torch.softmax(self.gate_head(torch.cat([E, self.gate_features(vb)], -1)), dim=-1)
            return (w.unsqueeze(-1) * vb).sum(-2), w
        return vb[..., VEL_NAMES.index(p), :], None

    # ---------------------------------------------------------------- forward
    def forward(self, E: Tensor, frame_info: tuple[Tensor, Tensor], v_bank: Tensor):
        """E [B,N,d]; frame_info = (p_ref [B,N,2], R [B,N,2,2]); v_bank [B,N,5,2] world, m/frame."""
        cfg = self.cfg
        p_ref, R = frame_info
        B_, N_ = E.shape[:2]
        vb_loc = torch.einsum("bnji,bnvj->bnvi", R, v_bank)                  # world -> local
        v, gate_w = self.v_hat(E, vb_loc)
        prior = self.coef.view(1, 1, -1, 1) * v.unsqueeze(-2)                # [B,N,m,2]
        dmu = self.center(E).view(B_, N_, self.m, 2) if cfg.center_head else None
        c = prior + dmu if dmu is not None else prior

        hk = self.trunk(E.unsqueeze(2) + self.mode_emb.view(1, 1, cfg.num_modes, -1))
        r = self.free_head(hk).view(B_, N_, cfg.num_modes, self.m, 2)
        if cfg.center_head:
            r = r - r.mean(dim=2, keepdim=True)
        s = None
        if cfg.spread_scale:
            s = F.softplus(self.scale_head(E)) + cfg.s_min                   # [B,N,1]
            r = s[..., None, None] * r
        P_k = c.unsqueeze(2) + r
        logits = self.conf_head(hk).squeeze(-1)

        Y_local = torch.einsum("tc,bnkcd->bnktd", self.B, P_k)
        Y_world = p_ref[:, :, None, None, :] + torch.einsum("bnij,bnktj->bnkti", R, Y_local)
        extra = {"P_k": P_k, "P_mean": c, "prior": prior, "dmu": dmu, "resid": r,
                 "sigma": None, "gate_w": gate_w, "scale": s, "v_hat_local": v,
                 "v_last_local": vb_loc[..., 1, :], "speed": v_bank[..., 1, :].norm(dim=-1) / cfg.dt}
        return Y_world, logits, Y_local, extra

    # ---------------------------------------------------------------- inference folding (MC-G)
    @torch.no_grad()
    def folded(self) -> "FoldedBezierHead":
        return FoldedBezierHead(self)


class FoldedBezierHead(nn.Module):
    """Inference-only equivalent: Bernstein basis folded into the output layers, so the Bezier head
    costs the same as a direct 24-output head. Prior term uses B @ coef = [1..T] (linear precision)."""

    def __init__(self, dec: BezierFreeDecoderV2) -> None:
        super().__init__()
        cfg, T = dec.cfg, dec.cfg.pred_len
        dev, dt = dec.B.device, dec.B.dtype
        self.dec = dec                                                      # shares trunk/gate/scale
        Bk = torch.kron(dec.B, torch.eye(2, device=dev, dtype=dt))          # [(T*2), (m*2)]
        self.out = nn.Linear(cfg.d_model, T * 2, device=dev, dtype=dt)
        self.out.weight.copy_(Bk @ dec.free_head.weight)
        self.out.bias.copy_(Bk @ dec.free_head.bias)
        if cfg.center_head:
            self.cen = nn.Linear(cfg.d_model, T * 2, device=dev, dtype=dt)
            self.cen.weight.copy_(Bk @ dec.center.weight)
            self.cen.bias.copy_(Bk @ dec.center.bias)
        self.register_buffer("tvec", (dec.B @ dec.coef).view(1, 1, T, 1).clone())   # == 1..T

    @torch.no_grad()
    def forward(self, E: Tensor, frame_info: tuple[Tensor, Tensor], v_bank: Tensor):
        d, cfg = self.dec, self.dec.cfg
        p_ref, R = frame_info
        B_, N_ = E.shape[:2]
        T, K = cfg.pred_len, cfg.num_modes
        vb_loc = torch.einsum("bnji,bnvj->bnvi", R, v_bank)
        v, _ = d.v_hat(E, vb_loc)
        y_c = self.tvec * v.unsqueeze(-2)                                   # [B,N,T,2]
        if cfg.center_head:
            y_c = y_c + self.cen(E).view(B_, N_, T, 2)
        hk = d.trunk(E.unsqueeze(2) + d.mode_emb.view(1, 1, K, -1))
        y_r = self.out(hk).view(B_, N_, K, T, 2)
        if cfg.center_head:
            y_r = y_r - y_r.mean(dim=2, keepdim=True)
        if cfg.spread_scale:
            y_r = (F.softplus(d.scale_head(E)) + cfg.s_min)[..., None, None] * y_r
        Y_local = y_c.unsqueeze(2) + y_r
        Y_world = p_ref[:, :, None, None, :] + torch.einsum("bnij,bnktj->bnkti", R, Y_local)
        return Y_world, d.conf_head(hk).squeeze(-1), Y_local


# ----------------------------------------------------------------------------- arms

BASE = BZConfig()
ARMS: dict[str, BZConfig] = {
    # Stage 1 (centre / prior factor)
    "C0_last": BASE,                                                        # == Phase 52 A1B_free_IB
    "C1_noprior": replace(BASE, prior="none"),
    "C2_mean4": replace(BASE, prior="mean4"),                               # diagnostic only
    "C3_gate": replace(BASE, prior="gate"),
    "C4_last_center": replace(BASE, center_head=True),
    "C5_gate_center": replace(BASE, prior="gate", center_head=True),
    # Stage 2 (parameterisation, all on C0)
    "S1_order4": replace(BASE, bezier_order=4),
    "S2_order6": replace(BASE, bezier_order=6),
    "S3_scale": replace(BASE, spread_scale=True),
}
STAGE1 = ["C0_last", "C1_noprior", "C2_mean4", "C3_gate", "C4_last_center", "C5_gate_center"]
STAGE2 = ["S1_order4", "S2_order6", "S3_scale"]
IB_KW = dict(lam_vel=0.5, lam_dir=0.1, use_cal=False)                      # == Phase 52 A1B


def make_decoder(arm: str) -> BezierFreeDecoderV2:
    return BezierFreeDecoderV2(ARMS[arm])

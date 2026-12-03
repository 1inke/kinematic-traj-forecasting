"""Encoder Ref-TopP: Mirror-Self Reference-Admitted Top-p + Score-as-Attention-Logit-Prior (O6)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class EncoderRefTopPConfig:
    obs_len: int = 8
    d_model: int = 64
    n_heads: int = 4
    d_edge: int = 16
    d_scorer: int = 32
    num_layers: int = 1
    k_anchors: int = 4
    s_knn: int = 4
    r_explore: int = 0
    use_causal_targ: bool = False
    geo_dim: int = 5
    retriever_mode: str = "anchor"        # all | anchor | euclidean_knn | fixed_anchor
    selection_mode: str = "ref_topp"      # full | M0 | M1 | M1_no_ste | ref_topp
    ref_mode: str = "mirror"              # mirror | free_scalar
    grad_mode: str = "logit_prior"        # logit_prior | ste | none
    r_c: float = 1.2
    k_max: int = 12
    p_target: float = 0.90
    tau_s: float = 1.0
    b0_init: float = -0.5
    temporal_mode: str = "temporal_self_attn"
    use_time_decay: bool = True
    lam_t: float = 2.0
    dropout: float = 0.1
    eps_v: float = 0.05

    @property
    def pool_size(self) -> int:
        return self.k_anchors * self.s_knn

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_local(R: Tensor, vec: Tensor) -> Tensor:
    return torch.einsum("bnji,bn...j->bn...i", R, vec)


def _to_world(R: Tensor, vec: Tensor) -> Tensor:
    return torch.einsum("bnij,bn...j->bn...i", R, vec)


def _safe_masked_softmax(logits: Tensor, mask: Tensor, dim: int = -1) -> Tensor:
    any_valid = mask.any(dim=dim, keepdim=True)
    safe_logits = logits.masked_fill(~mask, -1.0e4)
    safe_logits = torch.where(any_valid, safe_logits, torch.zeros_like(safe_logits))
    probs = torch.softmax(safe_logits, dim=dim)
    return probs * mask.to(probs.dtype) * any_valid.to(probs.dtype)


class CausalTemporalNode(nn.Module):
    """Module 1 helper: lightweight depthwise-separable causal 1D temporal conv."""

    def __init__(self, d_model: int, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.pad = kernel_size - 1
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=True)
        self.pw_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, avail_mask: Tensor) -> Tensor:
        b, n, t, d = x.shape
        x_in = x.reshape(b * n, t, d).transpose(1, 2)
        x_pad = F.pad(x_in, (self.pad, 0))
        y = self.dw_conv(x_pad).transpose(1, 2).reshape(b, n, t, d)
        y = self.pw_proj(F.gelu(y))
        out = self.norm(x + self.drop(y))
        return out * avail_mask.unsqueeze(-1).to(out.dtype)


class CausalTARG(nn.Module):
    """Optional causal lower-triangular temporal relation attribution on edge tokens."""

    def __init__(self, d_edge: int, obs_len: int) -> None:
        super().__init__()
        self.d_edge = d_edge
        self.wq = nn.Linear(d_edge, d_edge, bias=False)
        self.wk = nn.Linear(d_edge, d_edge, bias=False)
        self.wv = nn.Linear(d_edge, d_edge)
        self.lag_bias = nn.Parameter(torch.zeros(obs_len))
        self.norm = nn.LayerNorm(d_edge)

    def forward(self, eps: Tensor, edge_avail: Tensor) -> Tensor:
        t = eps.shape[-2]
        q, k, v = self.wq(eps), self.wk(eps), self.wv(eps)
        scores = torch.einsum("bnctd,bncsd->bncts", q, k) / math.sqrt(float(self.d_edge))
        idx = torch.arange(t, device=eps.device)
        lag = (idx[:, None] - idx[None, :]).clamp(min=0)
        causal = idx[:, None] >= idx[None, :]
        scores = scores + self.lag_bias[lag].view(1, 1, 1, t, t)
        valid = edge_avail.unsqueeze(-2) & causal.view(1, 1, 1, t, t)
        alpha = _safe_masked_softmax(scores, valid, dim=-1)
        agg = torch.einsum("bncts,bncsd->bnctd", alpha, v)
        out = self.norm(eps + agg)
        return out * edge_avail.unsqueeze(-1).to(out.dtype)


class EdgeSparseInteractionLayerRefTopP(nn.Module):
    """Module 4: Per-timestep edge-aware sparse spatial attention with optional score logit prior."""

    def __init__(self, cfg: EncoderRefTopPConfig, has_edge_update: bool) -> None:
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        assert d % h == 0
        self.d_model = d
        self.n_heads = h
        self.d_head = d // h
        self.de = cfg.d_edge
        self.tau_s = float(cfg.tau_s)
        self.grad_mode = cfg.grad_mode
        self.temporal_mode = cfg.temporal_mode
        self.has_edge_update = has_edge_update

        self.wq = nn.Linear(d, d)
        self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d)
        self.w_ke = nn.Linear(cfg.d_edge, d, bias=False)
        self.w_ve = nn.Linear(cfg.d_edge, d, bias=False)
        self.w_out = nn.Linear(d, d)

        self.norm_msg = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d * 2, d),
        )
        self.drop = nn.Dropout(cfg.dropout)

        if self.temporal_mode == "temporal_self_attn":
            self.t_wq = nn.Linear(d, d)
            self.t_wk = nn.Linear(d, d)
            self.t_wv = nn.Linear(d, d)
            self.t_wout = nn.Linear(d, d)
            self.t_norm1 = nn.LayerNorm(d)
            self.t_norm2 = nn.LayerNorm(d)
            self.t_ffn = nn.Sequential(
                nn.Linear(d, d * 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(d * 2, d),
            )
        elif self.temporal_mode == "gated_recurrence":
            self.wf = nn.Linear(d, d)
            nn.init.constant_(self.wf.bias, 0.5)
            self.wu = nn.Linear(d, d)
            self.norm_t = nn.LayerNorm(d)
        elif self.temporal_mode == "temporal_attn_pool":
            pass
        else:
            raise ValueError(f"Unknown temporal_mode={self.temporal_mode}")

        if has_edge_update:
            self.edge_mlp = nn.Sequential(
                nn.Linear(2 * d + cfg.d_edge, 2 * cfg.d_edge),
                nn.GELU(),
                nn.Linear(2 * cfg.d_edge, cfg.d_edge),
            )
            self.edge_norm = nn.LayerNorm(cfg.d_edge)

    def _masked_pool_attention(
        self,
        h: Tensor,
        e: Tensor,
        pool_idx: Tensor,
        pool_avail: Tensor,
        gamma_nb: Tensor,
        avail_mask: Tensor,
        m_nb: Tensor,
        s_nb: Tensor,
        s_ref: Tensor,
        sparse_eval: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (msg [B, N, T, D], beta_nb [B, N, M, T], attn_entropy [B, N, T])."""
        b, n, t, d = h.shape
        nh, dh = self.n_heads, self.d_head
        q = self.wq(h).reshape(b, n, t, nh, dh)
        k_all = self.wk(h).reshape(b, n, t, nh, dh)
        v_all = self.wv(h).reshape(b, n, t, nh, dh)

        l_self = torch.einsum("bnthd,bnthd->bnth", q, k_all) / math.sqrt(float(dh))
        if self.grad_mode == "logit_prior":
            l_self = l_self + (s_ref / self.tau_s).unsqueeze(-1)
        v_self = v_all
        m = pool_idx.shape[2]

        if m == 0:
            msg = v_self.reshape(b, n, t, d)
            empty_beta = h.new_zeros((b, n, 0, t))
            zero_ent = h.new_zeros((b, n, t))
            return self.w_out(msg) * avail_mask.unsqueeze(-1).to(msg.dtype), empty_beta, zero_ent

        if sparse_eval and not self.training:
            m_bntm = m_nb.permute(0, 1, 3, 2) & pool_avail.permute(0, 1, 3, 2)
            k_active = int(m_bntm.sum(dim=-1).max().item())
            if k_active == 0:
                msg = v_self.reshape(b, n, t, d)
                zero_beta = h.new_zeros((b, n, m, t))
                zero_ent = h.new_zeros((b, n, t))
                return self.w_out(msg) * avail_mask.unsqueeze(-1).to(msg.dtype), zero_beta, zero_ent

            order = (~m_bntm).to(torch.int64).argsort(dim=-1, stable=True)[..., :k_active]
            act_valid = torch.gather(m_bntm, -1, order)
            pool_idx_t = pool_idx.unsqueeze(2).expand(-1, -1, t, -1)
            act_agent_idx = torch.gather(pool_idx_t, -1, order)

            k_bnt = k_all.permute(0, 2, 1, 3, 4).reshape(b * t, n, nh * dh)
            v_bnt = v_all.permute(0, 2, 1, 3, 4).reshape(b * t, n, nh * dh)
            idx_bnt = act_agent_idx.permute(0, 2, 1, 3).reshape(b * t, n * k_active, 1).expand(-1, -1, nh * dh)
            k_nb = torch.gather(k_bnt, 1, idx_bnt).reshape(b, t, n, k_active, nh, dh).permute(0, 2, 1, 3, 4, 5)
            v_nb = torch.gather(v_bnt, 1, idx_bnt).reshape(b, t, n, k_active, nh, dh).permute(0, 2, 1, 3, 4, 5)

            e_bntm = e.permute(0, 1, 3, 2, 4)
            e_act = torch.gather(e_bntm, 3, order.unsqueeze(-1).expand(-1, -1, -1, -1, self.de))
            k_nb = k_nb + self.w_ke(e_act).reshape(b, n, t, k_active, nh, dh)
            v_nb = v_nb + self.w_ve(e_act).reshape(b, n, t, k_active, nh, dh)

            l_nb = torch.einsum("bnthd,bntkhd->bntkh", q, k_nb) / math.sqrt(float(dh))
            if self.grad_mode == "logit_prior":
                s_act = torch.gather(s_nb.permute(0, 1, 3, 2), -1, order)
                l_nb = l_nb + (s_act / self.tau_s).unsqueeze(-1)
            l_nb = l_nb.masked_fill(~act_valid.unsqueeze(-1), -1.0e4)

            l_self_exp = l_self.unsqueeze(3)
            l_active_max = torch.maximum(l_self_exp, l_nb.max(dim=3, keepdim=True).values).detach()
            b_self = torch.exp((l_self_exp - l_active_max).clamp(-20.0, 0.0)) * avail_mask[:, :, :, None, None].to(l_self.dtype)
            b_nb = torch.exp((l_nb - l_active_max).clamp(-20.0, 0.0)) * act_valid.unsqueeze(-1).to(l_nb.dtype)

            denom_raw = (b_self.sum(dim=3) + b_nb.sum(dim=3)).clamp(min=1.0e-8)
            denom = denom_raw.unsqueeze(-1)
            num = b_self.squeeze(3).unsqueeze(-1) * v_self + (b_nb.unsqueeze(-1) * v_nb).sum(dim=3)
            msg = (num / denom).reshape(b, n, t, d)

            with torch.no_grad():
                p_self = b_self.squeeze(3) / denom_raw
                p_nb = b_nb / denom_raw.unsqueeze(3)
                ent = -(p_self * torch.log(p_self.clamp(min=1e-12)) * avail_mask.unsqueeze(-1).to(msg.dtype))
                ent = ent - (p_nb * torch.log(p_nb.clamp(min=1e-12)) * act_valid.unsqueeze(-1).to(msg.dtype)).sum(dim=3)
                attn_ent = ent.mean(dim=-1) * avail_mask.to(msg.dtype)

            beta_act = (b_nb / denom_raw.unsqueeze(3)).mean(dim=-1)
            beta_bntm = h.new_zeros((b, n, t, m)).scatter(-1, order, beta_act)
            beta_nb = beta_bntm.permute(0, 1, 3, 2) * pool_avail.to(msg.dtype)
            return self.w_out(msg) * avail_mask.unsqueeze(-1).to(msg.dtype), beta_nb, attn_ent

        flat_k = pool_idx.reshape(b, n * m, 1, 1).expand(-1, -1, t, nh * dh)
        k_nb = torch.gather(k_all.reshape(b, n, t, nh * dh), 1, flat_k).reshape(b, n, m, t, nh, dh)
        v_nb = torch.gather(v_all.reshape(b, n, t, nh * dh), 1, flat_k).reshape(b, n, m, t, nh, dh)
        ke = self.w_ke(e).reshape(b, n, m, t, nh, dh)
        ve = self.w_ve(e).reshape(b, n, m, t, nh, dh)
        k_nb = (k_nb + ke).permute(0, 1, 3, 2, 4, 5)
        v_nb = (v_nb + ve).permute(0, 1, 3, 2, 4, 5)

        p_av = pool_avail.permute(0, 1, 3, 2)
        act_nb = m_nb.permute(0, 1, 3, 2) & p_av
        l_nb = torch.einsum("bnthd,bntmhd->bntmh", q, k_nb) / math.sqrt(float(dh))
        if self.grad_mode == "logit_prior":
            l_nb = l_nb + (s_nb.permute(0, 1, 3, 2) / self.tau_s).unsqueeze(-1)
        l_nb = l_nb.masked_fill(~p_av.unsqueeze(-1), -1.0e4)

        l_self_exp = l_self.unsqueeze(3)
        l_nb_act_only = l_nb.masked_fill(~act_nb.unsqueeze(-1), -1.0e4)
        l_active_max = torch.maximum(l_self_exp, l_nb_act_only.max(dim=3, keepdim=True).values).detach()

        b_self = torch.exp((l_self_exp - l_active_max).clamp(-20.0, 0.0)) * avail_mask[:, :, :, None, None].to(l_self.dtype)
        rel_l = l_nb - l_active_max
        gamma_act = gamma_nb.permute(0, 1, 3, 2).unsqueeze(-1) * p_av.unsqueeze(-1).to(l_nb.dtype)
        if self.grad_mode == "ste":
            rel_l_clamped = torch.where(act_nb.unsqueeze(-1), rel_l.clamp(-20.0, 0.0), rel_l.clamp(-20.0, 1.5))
            b_nb = torch.exp(rel_l_clamped) * gamma_act
        else:
            # Pure hard mask (logit_prior / M0 / full): inactive slots strictly zeroed cleanly
            b_nb = torch.exp(rel_l.clamp(-20.0, 0.0)) * (act_nb.unsqueeze(-1).to(l_nb.dtype) * gamma_act)

        denom_raw = (b_self.sum(dim=3) + b_nb.sum(dim=3)).clamp(min=1.0e-8)
        denom = denom_raw.unsqueeze(-1)
        num = b_self.squeeze(3).unsqueeze(-1) * v_self + (b_nb.unsqueeze(-1) * v_nb).sum(dim=3)
        msg = (num / denom).reshape(b, n, t, d)

        with torch.no_grad():
            b_nb_hard = b_nb * act_nb.unsqueeze(-1).to(b_nb.dtype)
            d_hard = (b_self.sum(dim=3) + b_nb_hard.sum(dim=3)).clamp(min=1.0e-8)
            p_self = b_self.squeeze(3) / d_hard
            p_nb = b_nb_hard / d_hard.unsqueeze(3)
            ent = -(p_self * torch.log(p_self.clamp(min=1e-12)) * avail_mask.unsqueeze(-1).to(msg.dtype))
            ent = ent - (p_nb * torch.log(p_nb.clamp(min=1e-12)) * act_nb.unsqueeze(-1).to(msg.dtype)).sum(dim=3)
            attn_ent = ent.mean(dim=-1) * avail_mask.to(msg.dtype)

        beta_nb = (b_nb.detach() / denom_raw.detach().unsqueeze(3)).mean(dim=-1).permute(0, 1, 3, 2)
        beta_nb = beta_nb * (m_nb & pool_avail).to(msg.dtype)
        return self.w_out(msg) * avail_mask.unsqueeze(-1).to(msg.dtype), beta_nb, attn_ent

    def _temporal_self_attention(self, h_hat: Tensor, avail_mask: Tensor) -> Tensor:
        b, n, t, d = h_hat.shape
        nh, dh = self.n_heads, self.d_head
        x = h_hat.reshape(b * n, t, d)
        av = avail_mask.reshape(b * n, t)

        q = self.t_wq(x).reshape(b * n, t, nh, dh).transpose(1, 2)
        k = self.t_wk(x).reshape(b * n, t, nh, dh).transpose(1, 2)
        v = self.t_wv(x).reshape(b * n, t, nh, dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(dh))
        key_mask = av.view(b * n, 1, 1, t) & av.view(b * n, 1, t, 1)
        attn = _safe_masked_softmax(scores, key_mask, dim=-1)
        agg = torch.matmul(attn, v).transpose(1, 2).reshape(b * n, t, d)

        x1 = self.t_norm1(x + self.drop(self.t_wout(agg)))
        x2 = self.t_norm2(x1 + self.drop(self.t_ffn(x1)))
        return x2.reshape(b, n, t, d) * avail_mask.unsqueeze(-1).to(x2.dtype)

    def forward(
        self,
        h: Tensor,
        e: Tensor,
        pool_idx: Tensor,
        pool_avail: Tensor,
        gamma_nb: Tensor,
        m_nb: Tensor,
        s_nb: Tensor,
        s_ref: Tensor,
        avail_mask: Tensor,
        sparse_eval: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        msg, beta_nb, attn_ent = self._masked_pool_attention(
            h, e, pool_idx, pool_avail, gamma_nb, avail_mask, m_nb, s_nb, s_ref, sparse_eval=sparse_eval
        )
        h_hat = h + self.drop(self.ffn(self.norm_msg(msg)))
        h_hat = h_hat * avail_mask.unsqueeze(-1).to(h_hat.dtype)

        if self.temporal_mode == "temporal_self_attn":
            h_out = self._temporal_self_attention(h_hat, avail_mask)
        elif self.temporal_mode == "gated_recurrence":
            b, n, t, d = h_hat.shape
            hs = []
            h_prev = h_hat.new_zeros((b, n, d))
            for ti in range(t):
                cur = h_hat[:, :, ti, :]
                ft = torch.sigmoid(self.wf(cur))
                ut = self.wu(cur)
                h_cur = ft * h_prev + (1.0 - ft) * ut
                av = avail_mask[:, :, ti : ti + 1].to(h_cur.dtype)
                h_cur = av * h_cur + (1.0 - av) * h_prev
                h_prev = h_cur
                hs.append(h_cur)
            h_out = self.norm_t(torch.stack(hs, dim=2)) * avail_mask.unsqueeze(-1).to(h_hat.dtype)
        else:
            h_out = h_hat

        if self.has_edge_update and e.shape[2] > 0:
            b, n, t, d = h_out.shape
            m = pool_idx.shape[2]
            flat = pool_idx.reshape(b, n * m, 1, 1).expand(-1, -1, t, d)
            hj = torch.gather(h_out, 1, flat).reshape(b, n, m, t, d)
            hi = h_out.unsqueeze(2).expand_as(hj)
            upd = self.edge_mlp(torch.cat((hi, hj, e), dim=-1))
            e_out = self.edge_norm(e + self.drop(upd)) * pool_avail.unsqueeze(-1).to(e.dtype)
        else:
            e_out = e
        return h_out, e_out, beta_nb, attn_ent


class EncoderRefTopP(nn.Module):
    """Sparse interaction encoder with Mirror-Self Reference-Admitted Top-p & Logit-Prior gradient path."""

    def __init__(self, cfg: EncoderRefTopPConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, de, ds = cfg.d_model, cfg.d_edge, cfg.d_scorer
        self.sparse_eval = False

        # Module 1: Local relative trajectory representation
        self.mlp_node = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.pe_t = nn.Parameter(torch.zeros(1, 1, cfg.obs_len, d))
        nn.init.normal_(self.pe_t, std=0.02)
        self.causal_node = CausalTemporalNode(d, kernel_size=3, dropout=cfg.dropout)
        self.attn_pool_q = nn.Linear(d, 1)

        # Module 2: Dynamic anchor coarse retrieval
        self.offset_head = nn.Linear(d, cfg.k_anchors * 2)
        init_offsets = torch.tensor(
            [[1.5, 0.0], [1.0, 1.0], [1.0, -1.0], [0.0, 0.0]], dtype=torch.float32
        )
        self.register_buffer("fixed_offsets", init_offsets[: cfg.k_anchors].clone())
        nn.init.normal_(self.offset_head.weight, std=0.02)
        with torch.no_grad():
            self.offset_head.bias.copy_(self.fixed_offsets.reshape(-1))
        if cfg.retriever_mode == "fixed_anchor":
            for p in self.offset_head.parameters():
                p.requires_grad_(False)

        # Module 3: Relative geometry edge encoder & shared scorer
        self.mlp_geo = nn.Sequential(nn.Linear(cfg.geo_dim, de), nn.GELU(), nn.Linear(de, de))
        self.causal_targ = CausalTARG(de, cfg.obs_len) if cfg.use_causal_targ else None

        self.sc_w1 = nn.Linear(d, ds)
        self.sc_w2 = nn.Linear(d, ds, bias=False)
        self.sc_w3 = nn.Linear(de, ds, bias=False)
        self.sc_ln = nn.LayerNorm(ds)
        self.sc_ws = nn.Linear(ds, 1)

        if cfg.ref_mode == "mirror":
            rc = float(cfg.r_c)
            lr = math.log1p(rc)
            geo_pm = torch.tensor(
                [[0.0, rc, 0.0, 0.0, lr], [0.0, -rc, 0.0, 0.0, lr]], dtype=torch.float32
            )
            self.register_buffer("geo_ref_pm", geo_pm)
        elif cfg.ref_mode == "free_scalar":
            self.sc_w0 = nn.Linear(d, ds)
            self.sc_ln0 = nn.LayerNorm(ds)
            self.sc_out0 = nn.Linear(ds, 1)
            nn.init.constant_(self.sc_out0.bias, cfg.b0_init)
        else:
            raise ValueError(f"Unknown ref_mode={cfg.ref_mode}")

        # Module 4: Spatial sparse attention + temporal update + output projection
        self.layers = nn.ModuleList(
            [
                EdgeSparseInteractionLayerRefTopP(cfg, has_edge_update=(l < cfg.num_layers - 1))
                for l in range(cfg.num_layers)
            ]
        )
        if cfg.temporal_mode == "temporal_attn_pool":
            self.out_pool_q = nn.Linear(d, 1)
        self.out_proj = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))

    def compute_local_frames(self, P: Tensor, avail_mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b, n, t, _ = P.shape
        V = torch.zeros_like(P)
        V[:, :, 1:] = P[:, :, 1:] - P[:, :, :-1]
        if t > 1:
            V[:, :, 0] = V[:, :, 1]

        t_idx = torch.arange(t, device=P.device).view(1, 1, t)
        t_last = (t_idx * avail_mask.to(torch.int64)).max(dim=-1).values
        first_masked = torch.where(avail_mask, t_idx, torch.full_like(t_idx, t))
        t_first = first_masked.min(dim=-1).values.clamp(max=t - 1)

        p_ref = torch.gather(P, 2, t_last.view(b, n, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)
        v_ref = torch.gather(V, 2, t_last.view(b, n, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)
        p_first = torch.gather(P, 2, t_first.view(b, n, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)

        disp_fb = p_ref - p_first
        norm_v = torch.linalg.vector_norm(v_ref, dim=-1)
        norm_d = torch.linalg.vector_norm(disp_fb, dim=-1)
        use_v = norm_v >= self.cfg.eps_v
        use_d = (~use_v) & (norm_d >= self.cfg.eps_v)

        heading = P.new_zeros((b, n, 2))
        heading[..., 0] = 1.0
        heading = torch.where(use_d.unsqueeze(-1), disp_fb / norm_d.clamp(min=1e-6).unsqueeze(-1), heading)
        heading = torch.where(use_v.unsqueeze(-1), v_ref / norm_v.clamp(min=1e-6).unsqueeze(-1), heading)
        cos_h, sin_h = heading[..., 0], heading[..., 1]
        R = torch.stack(
            (torch.stack((cos_h, -sin_h), dim=-1), torch.stack((sin_h, cos_h), dim=-1)),
            dim=-2,
        )
        return V, p_ref, R, t_last

    def retrieve_pool(
        self,
        p_ref: Tensor,
        R: Tensor,
        z: Tensor,
        agent_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        b, n, _ = p_ref.shape
        m_cap = self.cfg.pool_size
        if self.cfg.retriever_mode == "fixed_anchor":
            deltas = self.fixed_offsets.view(1, 1, self.cfg.k_anchors, 2).expand(b, n, -1, -1)
        else:
            deltas = self.offset_head(z.detach()).reshape(b, n, self.cfg.k_anchors, 2)
        anchors_world = p_ref.unsqueeze(2) + _to_world(R, deltas)

        eye = torch.eye(n, dtype=torch.bool, device=p_ref.device).unsqueeze(0)
        other_valid = agent_mask.unsqueeze(1) & agent_mask.unsqueeze(2) & (~eye)
        max_others = max(n - 1, 0)
        dist_euc = torch.linalg.vector_norm(p_ref.unsqueeze(1) - p_ref.unsqueeze(2), dim=-1)

        if self.cfg.retriever_mode == "all" or max_others <= m_cap:
            if max_others == 0:
                empty_i = torch.zeros((b, n, 0), dtype=torch.int64, device=p_ref.device)
                empty_m = torch.zeros((b, n, 0), dtype=torch.bool, device=p_ref.device)
                return deltas, empty_i, empty_m, empty_i, empty_m
            cap = max_others if self.cfg.retriever_mode == "all" else min(m_cap, max_others)
            d_m = dist_euc.masked_fill(~other_valid, 1.0e9)
            vals, pool_idx = d_m.topk(cap, dim=-1, largest=False, sorted=True)
            pool_valid = vals < 5.0e8
            empty_i = torch.zeros((b, n, 0), dtype=torch.int64, device=p_ref.device)
            empty_m = torch.zeros((b, n, 0), dtype=torch.bool, device=p_ref.device)
            return deltas, pool_idx, pool_valid, empty_i, empty_m

        if self.cfg.retriever_mode == "euclidean_knn":
            d_m = dist_euc.masked_fill(~other_valid, 1.0e9)
            vals, pool_idx = d_m.topk(m_cap, dim=-1, largest=False, sorted=True)
            pool_valid = vals < 5.0e8
        else:
            diff = anchors_world.unsqueeze(3) - p_ref[:, None, None, :, :]
            d2 = (diff * diff).sum(dim=-1).masked_fill(~other_valid.unsqueeze(2), 1.0e12)
            s_fetch = min(m_cap, max_others)
            vals, raw_idx = d2.topk(s_fetch, dim=-1, largest=False, sorted=True)
            flat_idx = raw_idx.permute(0, 1, 3, 2).reshape(b, n, -1)
            flat_valid = (vals < 5.0e11).permute(0, 1, 3, 2).reshape(b, n, -1)

            m_raw = flat_idx.shape[-1]
            same = flat_idx.unsqueeze(-1) == flat_idx.unsqueeze(-2)
            tril = torch.tril(torch.ones((m_raw, m_raw), dtype=torch.bool, device=p_ref.device), diagonal=-1)
            is_dup = (same & tril.view(1, 1, m_raw, m_raw)).any(dim=-1)
            keep = flat_valid & (~is_dup)

            sort_ord = (~keep).to(torch.int64).argsort(dim=-1, stable=True)
            pool_idx = torch.gather(flat_idx, -1, sort_ord)[..., :m_cap]
            pool_valid = torch.gather(keep, -1, sort_ord)[..., :m_cap]

        r_cap = self.cfg.r_explore
        if self.training and r_cap > 0 and max_others > m_cap:
            in_pool = torch.zeros((b, n, n), dtype=torch.bool, device=p_ref.device)
            in_pool.scatter_(-1, pool_idx.clamp(min=0), pool_valid)
            outside_valid = other_valid & (~in_pool)
            w_inv = 1.0 / (dist_euc + 0.5)
            u_rand = torch.rand((b, n, n), device=p_ref.device).clamp(min=1.0e-6, max=1.0 - 1.0e-6)
            keys = (-torch.log(u_rand)) / w_inv
            keys = keys.masked_fill(~outside_valid, 1.0e9)
            r_take = min(r_cap, max_others)
            r_vals, explore_idx = keys.topk(r_take, dim=-1, largest=False)
            explore_valid = r_vals < 5.0e8
        else:
            explore_idx = torch.zeros((b, n, 0), dtype=torch.int64, device=p_ref.device)
            explore_valid = torch.zeros((b, n, 0), dtype=torch.bool, device=p_ref.device)

        return deltas, pool_idx, pool_valid, explore_idx, explore_valid

    def score_candidates(
        self,
        P: Tensor,
        V: Tensor,
        R: Tensor,
        h0: Tensor,
        avail_mask: Tensor,
        cand_idx: Tensor,
        cand_valid: Tensor,
        precomputed_w1: Tensor | None = None,
        precomputed_w2: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        b, n, t, _ = h0.shape
        c = cand_idx.shape[2]
        if c == 0:
            de = self.cfg.d_edge
            return (
                h0.new_zeros((b, n, 0, t, de)),
                h0.new_zeros((b, n, 0, t)),
                torch.zeros((b, n, 0, t), dtype=torch.bool, device=h0.device),
            )

        idx_t2 = cand_idx.reshape(b, n * c, 1, 1).expand(-1, -1, t, 2)
        p_j = torch.gather(P, 1, idx_t2).reshape(b, n, c, t, 2)
        v_j = torch.gather(V, 1, idx_t2).reshape(b, n, c, t, 2)
        av_j = torch.gather(avail_mask, 1, cand_idx.reshape(b, n * c, 1).expand(-1, -1, t)).reshape(b, n, c, t)
        cand_avail = cand_valid.unsqueeze(-1) & avail_mask.unsqueeze(2) & av_j

        dp = _to_local(R, p_j - P.unsqueeze(2))
        dv = _to_local(R, v_j - V.unsqueeze(2))
        dist = torch.sqrt((dp * dp).sum(dim=-1, keepdim=True) + 1.0e-8)
        geo = torch.cat((dp, dv, torch.log1p(dist)), dim=-1) * cand_avail.unsqueeze(-1).to(h0.dtype)
        eps = self.mlp_geo(geo) * cand_avail.unsqueeze(-1).to(h0.dtype)
        e = self.causal_targ(eps, cand_avail) if self.causal_targ is not None else eps

        w1_i = self.sc_w1(h0) if precomputed_w1 is None else precomputed_w1
        w2_all = self.sc_w2(h0) if precomputed_w2 is None else precomputed_w2
        ds = w2_all.shape[-1]
        w2_j = torch.gather(w2_all, 1, cand_idx.reshape(b, n * c, 1, 1).expand(-1, -1, t, ds)).reshape(b, n, c, t, ds)
        w3_e = self.sc_w3(e)
        sc_hidden = F.gelu(self.sc_ln(w1_i.unsqueeze(2) + w2_j + w3_e))
        s_cand = self.sc_ws(sc_hidden).squeeze(-1) * cand_avail.to(h0.dtype)
        return e, s_cand, cand_avail

    def compute_ref_score(
        self,
        h0: Tensor,
        avail_mask: Tensor,
        w1_pre: Tensor,
        w2_pre: Tensor,
    ) -> Tensor:
        if self.cfg.ref_mode == "mirror":
            b, n, t, _ = h0.shape
            e_ref = self.mlp_geo(self.geo_ref_pm.to(h0.dtype))  # [2, de]
            ds = w1_pre.shape[-1]
            if self.causal_targ is not None:
                e_seq = e_ref.view(1, 1, 2, 1, -1).expand(b, n, 2, t, -1)
                av_ref = avail_mask.unsqueeze(2).expand(-1, -1, 2, -1)
                e_seq = self.causal_targ(e_seq, av_ref)
                w3_ref = self.sc_w3(e_seq)
            else:
                w3_ref = self.sc_w3(e_ref).view(1, 1, 2, 1, ds)
            base_ii = (w1_pre + w2_pre).unsqueeze(2)  # [B, N, 1, T, ds]
            s_pm = self.sc_ws(F.gelu(self.sc_ln(base_ii + w3_ref))).squeeze(-1)  # [B, N, 2, T]
            return 0.5 * (s_pm[:, :, 0] + s_pm[:, :, 1]) * avail_mask.to(h0.dtype)

        return self.sc_out0(F.gelu(self.sc_ln0(self.sc_w0(h0)))).squeeze(-1) * avail_mask.to(h0.dtype)

    def _select_gate(
        self,
        s_nb: Tensor,
        s_ref: Tensor,
        pool_avail: Tensor,
        avail_mask: Tensor,
        p_cur: float,
        ref_gate_active: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor]:
        """Returns (m_nb, gamma_nb, pi_self, q_prob, stop_reason [B,N,T] int8: 0=exh,1=ref,2=topp,3=kmax)."""
        b, n, m, t = s_nb.shape
        tau_s = self.cfg.tau_s
        mode = self.cfg.selection_mode
        grad_mode = self.cfg.grad_mode

        if m == 0:
            ones_self = torch.ones((b, n, t), dtype=s_ref.dtype, device=s_ref.device)
            zeros_sr = torch.zeros((b, n, t), dtype=torch.int8, device=s_ref.device)
            return (
                torch.zeros((b, n, 0, t), dtype=torch.bool, device=s_nb.device),
                torch.zeros((b, n, 0, t), dtype=s_nb.dtype, device=s_nb.device),
                ones_self,
                None,
                zeros_sr,
            )

        if mode == "full":
            zeros_sr = torch.zeros((b, n, t), dtype=torch.int8, device=s_ref.device)
            return pool_avail, pool_avail.to(s_nb.dtype), s_ref.new_zeros((b, n, t)), None, zeros_sr

        if mode == "M0":
            nb_bntm = s_nb.permute(0, 1, 3, 2)
            av_bntm = pool_avail.permute(0, 1, 3, 2)
            pi_nb = _safe_masked_softmax(nb_bntm / tau_s, av_bntm, dim=-1)
            if p_cur >= 1.0 - 1e-7:
                m_bntm = av_bntm
            else:
                pi_s, s_idx = pi_nb.sort(dim=-1, descending=True)
                av_s = torch.gather(av_bntm, -1, s_idx)
                keep_s = av_s & ((pi_s.cumsum(dim=-1) - pi_s) < p_cur)
                m_bntm = torch.zeros_like(av_bntm).scatter(-1, s_idx, keep_s)
            m_nb = m_bntm.permute(0, 1, 3, 2) & pool_avail
            k_sel = m_bntm.sum(dim=-1)
            n_val = av_bntm.sum(dim=-1)
            sr = torch.where((k_sel < n_val) & (p_cur < 1.0 - 1e-7), torch.full_like(k_sel, 2, dtype=torch.int8), torch.zeros_like(k_sel, dtype=torch.int8))
            return m_nb, m_nb.to(s_nb.dtype), s_ref.new_zeros((b, n, t)), None, sr

        if mode in ("M1", "M1_no_ste"):
            self_bnt = s_ref.unsqueeze(-1)
            nb_bntm = s_nb.permute(0, 1, 3, 2)
            av_self = avail_mask.unsqueeze(-1)
            av_nb = pool_avail.permute(0, 1, 3, 2)

            logits_all = torch.cat((self_bnt, nb_bntm), dim=-1) / tau_s
            valid_all = torch.cat((av_self, av_nb), dim=-1)
            pi_all = _safe_masked_softmax(logits_all, valid_all, dim=-1)
            pi_self = pi_all[..., 0]

            if p_cur >= 1.0 - 1e-7:
                m_nb = pool_avail
                sr = torch.zeros((b, n, t), dtype=torch.int8, device=s_nb.device)
            else:
                pi_s, s_idx = pi_all.sort(dim=-1, descending=True)
                val_s = torch.gather(valid_all, -1, s_idx)
                keep_s = val_s & ((pi_s.cumsum(dim=-1) - pi_s) < p_cur)
                m_all = torch.zeros_like(valid_all).scatter(-1, s_idx, keep_s)
                m_nb = m_all[..., 1:].permute(0, 1, 3, 2) & pool_avail
                k_sel = m_nb.permute(0, 1, 3, 2).sum(dim=-1)
                n_val = av_nb.sum(dim=-1)
                sr = torch.where(k_sel < n_val, torch.full_like(k_sel, 2, dtype=torch.int8), torch.zeros_like(k_sel, dtype=torch.int8))

            delta = (s_nb - s_ref.unsqueeze(2)) / tau_s
            q_prob = torch.sigmoid(delta)
            if mode == "M1_no_ste" or grad_mode != "ste":
                gamma_nb = m_nb.to(s_nb.dtype)
                q_ret = None
            else:
                gamma_nb = (m_nb.to(s_nb.dtype) + q_prob - q_prob.detach()) * pool_avail.to(s_nb.dtype)
                q_ret = q_prob
            return m_nb, gamma_nb, pi_self, q_ret, sr

        if mode == "ref_topp":
            self_bnt = s_ref.unsqueeze(-1)
            nb_bntm = s_nb.permute(0, 1, 3, 2)
            av_self = avail_mask.unsqueeze(-1)
            av_nb = pool_avail.permute(0, 1, 3, 2)

            logits_all = torch.cat((self_bnt, nb_bntm), dim=-1) / tau_s
            valid_all = torch.cat((av_self, av_nb), dim=-1)
            pi_all = _safe_masked_softmax(logits_all, valid_all, dim=-1)
            pi_self = pi_all[..., 0]

            if not ref_gate_active:
                m_nb = pool_avail
                sr = torch.zeros((b, n, t), dtype=torch.int8, device=s_nb.device)
            else:
                sort_scores = logits_all.masked_fill(~valid_all, -1.0e9)
                _, s_idx = sort_scores.sort(dim=-1, descending=True, stable=True)
                pi_s = torch.gather(pi_all, -1, s_idx)
                val_s = torch.gather(valid_all, -1, s_idx)
                rank_ref = (s_idx == 0).to(torch.int64).argmax(dim=-1, keepdim=True)
                pos = torch.arange(1 + m, device=s_nb.device).view(1, 1, 1, 1 + m)

                cond_ref = pos < rank_ref
                if p_cur >= 1.0 - 1e-7:
                    cond_topp = torch.ones_like(val_s)
                else:
                    cond_topp = (pi_s.cumsum(dim=-1) - pi_s) < p_cur
                cond_kmax = pos < int(self.cfg.k_max)

                keep_s = val_s & (s_idx != 0) & cond_ref & cond_topp & cond_kmax
                m_all = torch.zeros_like(valid_all).scatter(-1, s_idx, keep_s)
                m_nb = m_all[..., 1:].permute(0, 1, 3, 2) & pool_avail

                with torch.no_grad():
                    k_sel = keep_s.sum(dim=-1)  # [B, N, T]
                    n_val = av_nb.sum(dim=-1)   # [B, N, T]
                    rank_ref_sq = rank_ref.squeeze(-1)
                    cumsum_before = pi_s.cumsum(dim=-1) - pi_s
                    cb_next = torch.gather(cumsum_before, -1, k_sel.clamp(max=m).unsqueeze(-1)).squeeze(-1)

                    is_exh = k_sel >= n_val
                    is_ref = (~is_exh) & (k_sel == rank_ref_sq)
                    kmax_i = int(self.cfg.k_max)
                    is_topp = (~is_exh) & (~is_ref) & (p_cur < 1.0 - 1e-7) & (cb_next >= p_cur) & (k_sel < kmax_i)
                    sr = torch.where(
                        is_exh,
                        torch.zeros_like(k_sel, dtype=torch.int8),
                        torch.where(
                            is_ref,
                            torch.ones_like(k_sel, dtype=torch.int8),
                            torch.where(
                                is_topp,
                                torch.full_like(k_sel, 2, dtype=torch.int8),
                                torch.full_like(k_sel, 3, dtype=torch.int8),
                            ),
                        ),
                    )
                    sr = sr * avail_mask.to(torch.int8)

            if grad_mode == "ste":
                delta = (s_nb - s_ref.unsqueeze(2)) / tau_s
                q_prob = torch.sigmoid(delta)
                gamma_nb = (m_nb.to(s_nb.dtype) + q_prob - q_prob.detach()) * pool_avail.to(s_nb.dtype)
                q_ret = q_prob
            else:
                gamma_nb = m_nb.to(s_nb.dtype)
                q_ret = None
            return m_nb, gamma_nb, pi_self, q_ret, sr

        raise ValueError(f"Unknown selection_mode={mode}")

    def forward(
        self,
        P: Tensor,
        avail_mask: Tensor,
        agent_mask: Tensor,
        p_cur: float | None = None,
        ref_gate_active: bool = True,
    ) -> tuple[Tensor, tuple[Tensor, Tensor], dict[str, Any]]:
        if p_cur is None:
            p_cur = self.cfg.p_target
        b, n, t, _ = P.shape

        V, p_ref, R, t_last = self.compute_local_frames(P, avail_mask)
        dp_self = _to_local(R, P - p_ref.unsqueeze(2))
        dv_self = _to_local(R, V)
        spd_self = torch.sqrt((dv_self * dv_self).sum(dim=-1, keepdim=True) + 1.0e-8) * avail_mask.unsqueeze(-1).to(P.dtype)
        u = torch.cat((dp_self, dv_self, spd_self), dim=-1) * avail_mask.unsqueeze(-1).to(P.dtype)
        h_tilde = (self.mlp_node(u) + self.pe_t) * avail_mask.unsqueeze(-1).to(P.dtype)
        h0 = self.causal_node(h_tilde, avail_mask)
        pool_attn = _safe_masked_softmax(self.attn_pool_q(h0).squeeze(-1), avail_mask, dim=-1)
        z = (pool_attn.unsqueeze(-1) * h0).sum(dim=2)

        deltas, pool_idx, pool_valid, explore_idx, explore_valid = self.retrieve_pool(p_ref, R, z, agent_mask)

        w1_pre, w2_pre = self.sc_w1(h0), self.sc_w2(h0)
        e, s_nb, pool_avail = self.score_candidates(
            P, V, R, h0, avail_mask, pool_idx, pool_valid, precomputed_w1=w1_pre, precomputed_w2=w2_pre
        )
        s_ref = self.compute_ref_score(h0, avail_mask, w1_pre, w2_pre)

        m_nb, gamma_nb, pi_self, q_prob, stop_reason = self._select_gate(
            s_nb, s_ref, pool_avail, avail_mask, float(p_cur), ref_gate_active=ref_gate_active
        )

        jaccard_diff = h0.new_zeros((b, n, t))
        if m_nb.shape[2] > 0 and t > 1:
            m_cur, m_prev = m_nb[:, :, :, 1:], m_nb[:, :, :, :-1]
            inter = (m_cur & m_prev).to(h0.dtype).sum(dim=2)
            union = (m_cur | m_prev).to(h0.dtype).sum(dim=2)
            jacc = torch.where(union > 0, inter / union.clamp(min=1.0), torch.ones_like(union))
            jaccard_diff[:, :, 1:] = 1.0 - jacc

        h, e_cur = h0, e
        beta_nb = h0.new_zeros((b, n, pool_idx.shape[2], t))
        attn_entropy = h0.new_zeros((b, n, t))
        for layer in self.layers:
            h, e_cur, beta_nb, attn_entropy = layer(
                h, e_cur, pool_idx, pool_avail, gamma_nb, m_nb, s_nb, s_ref, avail_mask, sparse_eval=self.sparse_eval
            )

        if self.cfg.temporal_mode == "temporal_attn_pool":
            out_attn = _safe_masked_softmax(self.out_pool_q(h).squeeze(-1), avail_mask, dim=-1)
            h_readout = (out_attn.unsqueeze(-1) * h).sum(dim=2)
        else:
            h_readout = torch.gather(h, 2, t_last.view(b, n, 1, 1).expand(-1, -1, 1, self.cfg.d_model)).squeeze(2)

        E = self.out_proj(torch.cat((z, h_readout), dim=-1)) * agent_mask.unsqueeze(-1).to(h0.dtype)

        aux: dict[str, Any] = {
            "P": P, "V": V, "R": R, "p_ref": p_ref, "t_last": t_last, "h0": h0, "h_seq": h, "z": z,
            "avail_mask": avail_mask, "deltas": deltas,
            "pool_idx": pool_idx, "pool_valid": pool_valid, "pool_avail": pool_avail,
            "explore_idx": explore_idx, "explore_valid": explore_valid,
            "s_nb": s_nb, "s_self": s_ref, "s_ref": s_ref, "m_nb": m_nb, "gamma_nb": gamma_nb,
            "beta_nb": beta_nb, "pi_self": pi_self, "q_prob": q_prob, "jaccard_diff": jaccard_diff,
            "stop_reason": stop_reason, "attn_entropy": attn_entropy,
            "w1_pre": w1_pre, "w2_pre": w2_pre,
        }
        return E, (p_ref, R), aux

    @torch.no_grad()
    def dense_audit_recall(self, P: Tensor, avail_mask: Tensor, agent_mask: Tensor, aux: dict[str, Any], top_r: int = 5) -> dict[str, float]:
        b, n, _ = aux["p_ref"].shape
        m_cap = self.cfg.pool_size
        if n - 1 <= m_cap:
            return {"crowded_agents": 0, "recall_top5": float("nan"), "win_mass_recall": float("nan")}
        eye = torch.eye(n, dtype=torch.bool, device=P.device).unsqueeze(0)
        all_idx = torch.arange(n, device=P.device).view(1, 1, n).expand(b, n, n)
        other_valid = agent_mask.unsqueeze(1) & agent_mask.unsqueeze(2) & (~eye)
        n_valid_scene = agent_mask.sum(dim=1)
        crowded_mask = (n_valid_scene - 1 > m_cap).unsqueeze(1) & agent_mask
        if not crowded_mask.any():
            return {"crowded_agents": 0, "recall_top5": float("nan"), "win_mass_recall": float("nan")}

        _, s_all, av_all = self.score_candidates(
            P, aux["V"], aux["R"], aux["h0"], avail_mask, all_idx, other_valid
        )
        score_max = ((s_all - aux["s_ref"].unsqueeze(2)) / self.cfg.tau_s).masked_fill(~av_all, -1.0e4).max(dim=-1).values
        rho_all = _safe_masked_softmax(score_max / 0.5, other_valid, dim=-1)

        in_pool = torch.zeros((b, n, n), dtype=torch.bool, device=P.device)
        in_pool.scatter_(-1, aux["pool_idx"].clamp(min=0), aux["pool_valid"])

        top_k = min(top_r, n - 1)
        _, top_idx = score_max.masked_fill(~other_valid, -1.0e4).topk(top_k, dim=-1)
        hit = torch.gather(in_pool, -1, top_idx).to(P.dtype).mean(dim=-1)
        mass_rec = (rho_all * in_pool.to(P.dtype)).sum(dim=-1)

        return {
            "crowded_agents": int(crowded_mask.sum().item()),
            "recall_top5": float(hit[crowded_mask].mean().item()),
            "win_mass_recall": float(mass_rec[crowded_mask].mean().item()),
        }

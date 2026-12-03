"""Encoder v2.1: Retrieve-then-Rerank Dynamic Sparse Interaction Encoder."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class EncoderV21Config:
    obs_len: int = 8
    d_model: int = 64
    n_heads: int = 4
    d_edge: int = 16
    d_scorer: int = 32
    num_layers: int = 1
    k_anchors: int = 4
    s_knn: int = 4
    r_explore: int = 4
    use_causal_targ: bool = False
    geo_dim: int = 5  # 5 core: [dx, dy, dvx, dvy, log(1+d)]; 8 adds closing + heading cos/sin
    retriever_mode: str = "anchor"  # all | anchor | euclidean_knn | fixed_anchor | anchor_no_distill
    selection_mode: str = "M1"  # full | M0 | M1_no_ste | M1 | M2
    p_target: float = 0.90
    tau_s: float = 1.0
    b0_init: float = -0.5
    linear_tail_eps: float = 0.0
    temporal_mode: str = "gated_recurrence"  # gated_recurrence | gated_recurrence_jaccard | causal_attn | none
    teacher_mode: str = "time_decay"  # time_decay | max_t
    lam_t: float = 2.0
    dropout: float = 0.1
    eps_v: float = 0.05

    @property
    def pool_size(self) -> int:
        return self.k_anchors * self.s_knn

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_local(R: Tensor, vec: Tensor) -> Tensor:
    # R: [B, N, 2, 2], vec: [B, N, ..., 2] -> R^T @ vec
    return torch.einsum("bnji,bn...j->bn...i", R, vec)


def _to_world(R: Tensor, vec: Tensor) -> Tensor:
    # R: [B, N, 2, 2], vec: [B, N, ..., 2] -> R @ vec
    return torch.einsum("bnij,bn...j->bn...i", R, vec)


def _safe_masked_softmax(logits: Tensor, mask: Tensor, dim: int = -1) -> Tensor:
    any_valid = mask.any(dim=dim, keepdim=True)
    safe_logits = logits.masked_fill(~mask, -1.0e4)
    # Zero out logits completely when a row has no valid entries so exp doesn't produce NaN
    safe_logits = torch.where(any_valid, safe_logits, torch.zeros_like(safe_logits))
    probs = torch.softmax(safe_logits, dim=dim)
    return probs * mask.to(probs.dtype) * any_valid.to(probs.dtype)


class CausalTemporalNode(nn.Module):
    """Lightweight O(NTd) depthwise-separable causal 1D temporal encoder."""

    def __init__(self, d_model: int, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.pad = kernel_size - 1
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=True)
        self.pw_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, avail_mask: Tensor) -> Tensor:
        # x: [B, N, T, D], avail_mask: [B, N, T]
        b, n, t, d = x.shape
        x_in = x.reshape(b * n, t, d).transpose(1, 2)  # [BN, D, T]
        x_pad = F.pad(x_in, (self.pad, 0))
        y = self.dw_conv(x_pad).transpose(1, 2).reshape(b, n, t, d)
        y = self.pw_proj(F.gelu(y))
        out = self.norm(x + self.drop(y))
        return out * avail_mask.unsqueeze(-1).to(out.dtype)


class CausalTempSelfAttn(nn.Module):
    """Causal temporal self-attention ablation option in Step 4."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, avail_mask: Tensor) -> Tensor:
        b, n, t, d = x.shape
        qkv = self.qkv(x).reshape(b * n, t, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
        causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=x.device))
        kv_valid = avail_mask.reshape(b * n, t)[:, None, None, :] & causal[None, None, :, :]
        attn = _safe_masked_softmax(scores, kv_valid, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, t, d)
        res = self.norm(x + self.drop(self.out(out)))
        return res * avail_mask.unsqueeze(-1).to(res.dtype)


class CausalTARG(nn.Module):
    """Causal lower-triangular temporal relation attribution on edge tokens."""

    def __init__(self, d_edge: int, obs_len: int) -> None:
        super().__init__()
        self.d_edge = d_edge
        self.wq = nn.Linear(d_edge, d_edge, bias=False)
        self.wk = nn.Linear(d_edge, d_edge, bias=False)
        self.wv = nn.Linear(d_edge, d_edge)
        self.lag_bias = nn.Parameter(torch.zeros(obs_len))
        self.norm = nn.LayerNorm(d_edge)

    def forward(self, eps: Tensor, edge_avail: Tensor) -> Tensor:
        # eps: [B, N, C, T, d_e], edge_avail: [B, N, C, T]
        t = eps.shape[-2]
        q = self.wq(eps)
        k = self.wk(eps)
        v = self.wv(eps)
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


class EdgeSparseInteractionLayer(nn.Module):
    """Step 4: Edge-aware multi-head gated attention + temporal update (+ optional edge update)."""

    def __init__(self, cfg: EncoderV21Config, has_edge_update: bool) -> None:
        super().__init__()
        d = cfg.d_model
        h = cfg.n_heads
        assert d % h == 0
        self.d_model = d
        self.n_heads = h
        self.d_head = d // h
        self.de = cfg.d_edge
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

        if self.temporal_mode in ("gated_recurrence", "gated_recurrence_jaccard"):
            in_f = d + 1 if self.temporal_mode == "gated_recurrence_jaccard" else d
            self.wf = nn.Linear(in_f, d)
            nn.init.constant_(self.wf.bias, 0.5)
            self.wu = nn.Linear(d, d)
            self.norm_t = nn.LayerNorm(d)
        elif self.temporal_mode == "causal_attn":
            self.temp_attn = CausalTempSelfAttn(d, h, cfg.dropout)

        if has_edge_update:
            self.edge_mlp = nn.Sequential(
                nn.Linear(2 * d + cfg.d_edge, 2 * cfg.d_edge),
                nn.GELU(),
                nn.Linear(2 * cfg.d_edge, cfg.d_edge),
            )
            self.edge_norm = nn.LayerNorm(cfg.d_edge)

    def _gather_pool_h(self, h: Tensor, pool_idx: Tensor) -> Tensor:
        # h: [B, N, T, D], pool_idx: [B, N, M]
        b, n, t, d = h.shape
        m = pool_idx.shape[2]
        flat = pool_idx.reshape(b, n * m, 1, 1).expand(-1, -1, t, d)
        return torch.gather(h, 1, flat).reshape(b, n, m, t, d)

    def _masked_pool_attention(
        self,
        h: Tensor,
        e: Tensor,
        pool_idx: Tensor,
        pool_avail: Tensor,
        gamma_nb: Tensor,
        avail_mask: Tensor,
        m_nb: Tensor,
        sparse_eval: bool,
    ) -> Tensor:
        b, n, t, d = h.shape
        nh, dh = self.n_heads, self.d_head
        q = self.wq(h).reshape(b, n, t, nh, dh)  # [B, N, T, H, dh]
        k_all = self.wk(h).reshape(b, n, t, nh, dh)
        v_all = self.wv(h).reshape(b, n, t, nh, dh)

        # Self terms [B, N, T, H, dh]
        l_self = torch.einsum("bnthd,bnthd->bnth", q, k_all) / math.sqrt(float(dh))
        v_self = v_all

        if pool_idx.shape[2] == 0:
            msg = v_self.reshape(b, n, t, d)
            return self.w_out(msg) * avail_mask.unsqueeze(-1).to(msg.dtype)

        if sparse_eval and not self.training:
            # Sparse eval: only gather & project active slots where m_nb == True
            # Permute to [B, N, T, M] so active count max is per-(b, n, t)
            m_bntm = m_nb.permute(0, 1, 3, 2) & pool_avail.permute(0, 1, 3, 2)
            k_active = int(m_bntm.sum(dim=-1).max().item())
            if k_active == 0:
                msg = v_self.reshape(b, n, t, d)
                return self.w_out(msg) * avail_mask.unsqueeze(-1).to(msg.dtype)

            # Compact active slots to front k_active positions per (b, n, t)
            order = (~m_bntm).to(torch.int64).argsort(dim=-1, stable=True)[..., :k_active]  # [B, N, T, k_act]
            act_valid = torch.gather(m_bntm, -1, order)  # [B, N, T, k_act]
            pool_idx_t = pool_idx.unsqueeze(2).expand(-1, -1, t, -1)  # [B, N, T, M]
            act_agent_idx = torch.gather(pool_idx_t, -1, order)  # [B, N, T, k_act]

            # Gather k_all, v_all along N for each (b, t)
            k_bnt = k_all.permute(0, 2, 1, 3, 4).reshape(b * t, n, nh * dh)
            v_bnt = v_all.permute(0, 2, 1, 3, 4).reshape(b * t, n, nh * dh)
            idx_bnt = act_agent_idx.permute(0, 2, 1, 3).reshape(b * t, n * k_active, 1).expand(-1, -1, nh * dh)
            k_nb = torch.gather(k_bnt, 1, idx_bnt).reshape(b, t, n, k_active, nh, dh).permute(0, 2, 1, 3, 4, 5)
            v_nb = torch.gather(v_bnt, 1, idx_bnt).reshape(b, t, n, k_active, nh, dh).permute(0, 2, 1, 3, 4, 5)

            e_bntm = e.permute(0, 1, 3, 2, 4)  # [B, N, T, M, de]
            e_act = torch.gather(e_bntm, 3, order.unsqueeze(-1).expand(-1, -1, -1, -1, self.de))
            ke = self.w_ke(e_act).reshape(b, n, t, k_active, nh, dh)
            ve = self.w_ve(e_act).reshape(b, n, t, k_active, nh, dh)
            k_nb = k_nb + ke
            v_nb = v_nb + ve

            l_nb = torch.einsum("bnthd,bntkhd->bntkh", q, k_nb) / math.sqrt(float(dh))
            l_nb = l_nb.masked_fill(~act_valid.unsqueeze(-1), -1.0e4)
            gamma_act = act_valid.to(l_nb.dtype).unsqueeze(-1)
        else:
            # Full-pool computation (used during training for STE gradients, and as exact ref for sparse check)
            m = pool_idx.shape[2]
            flat_k = pool_idx.reshape(b, n * m, 1, 1).expand(-1, -1, t, nh * dh)
            k_nb = torch.gather(k_all.reshape(b, n, t, nh * dh), 1, flat_k).reshape(b, n, m, t, nh, dh)
            v_nb = torch.gather(v_all.reshape(b, n, t, nh * dh), 1, flat_k).reshape(b, n, m, t, nh, dh)
            ke = self.w_ke(e).reshape(b, n, m, t, nh, dh)
            ve = self.w_ve(e).reshape(b, n, m, t, nh, dh)
            k_nb = (k_nb + ke).permute(0, 1, 3, 2, 4, 5)  # [B, N, T, M, H, dh]
            v_nb = (v_nb + ve).permute(0, 1, 3, 2, 4, 5)

            p_av = pool_avail.permute(0, 1, 3, 2)  # [B, N, T, M]
            l_nb = torch.einsum("bnthd,bntmhd->bntmh", q, k_nb) / math.sqrt(float(dh))
            l_nb = l_nb.masked_fill(~p_av.unsqueeze(-1), -1.0e4)
            gamma_act = gamma_nb.permute(0, 1, 3, 2).unsqueeze(-1) * p_av.unsqueeze(-1).to(l_nb.dtype)

        # Numerically stable multiplicative-gate attention (§2.2)
        l_self_exp = l_self.unsqueeze(3)  # [B, N, T, 1, H]
        l_all = torch.cat((l_self_exp, l_nb), dim=3)
        l_max = l_all.max(dim=3, keepdim=True).values.detach()
        b_self = torch.exp((l_self_exp - l_max).clamp(max=20.0)) * avail_mask[:, :, :, None, None].to(l_self.dtype)
        b_nb = torch.exp((l_nb - l_max).clamp(max=20.0)) * gamma_act
        denom = (b_self.sum(dim=3) + b_nb.sum(dim=3)).clamp(min=1e-8).unsqueeze(-1)  # [B, N, T, H, 1]
        num = b_self.squeeze(3).unsqueeze(-1) * v_self + (b_nb.unsqueeze(-1) * v_nb).sum(dim=3)
        msg = (num / denom).reshape(b, n, t, d)
        return self.w_out(msg) * avail_mask.unsqueeze(-1).to(msg.dtype)

    def forward(
        self,
        h: Tensor,
        e: Tensor,
        pool_idx: Tensor,
        pool_avail: Tensor,
        gamma_nb: Tensor,
        m_nb: Tensor,
        avail_mask: Tensor,
        jaccard_diff: Tensor | None = None,
        sparse_eval: bool = False,
    ) -> tuple[Tensor, Tensor]:
        msg = self._masked_pool_attention(
            h, e, pool_idx, pool_avail, gamma_nb, avail_mask, m_nb, sparse_eval=sparse_eval
        )
        h_hat = h + self.drop(self.ffn(self.norm_msg(msg)))
        h_hat = h_hat * avail_mask.unsqueeze(-1).to(h_hat.dtype)

        # Temporal recurrence / update
        if self.temporal_mode in ("gated_recurrence", "gated_recurrence_jaccard"):
            b, n, t, d = h_hat.shape
            hs = []
            h_prev = h_hat.new_zeros((b, n, d))
            for ti in range(t):
                cur = h_hat[:, :, ti, :]
                f_in = (
                    torch.cat((cur, jaccard_diff[:, :, ti : ti + 1]), dim=-1)
                    if (self.temporal_mode == "gated_recurrence_jaccard" and jaccard_diff is not None)
                    else cur
                )
                ft = torch.sigmoid(self.wf(f_in))
                ut = self.wu(cur)
                h_cur = ft * h_prev + (1.0 - ft) * ut
                av = avail_mask[:, :, ti : ti + 1].to(h_cur.dtype)
                h_cur = av * h_cur + (1.0 - av) * h_prev
                h_prev = h_cur
                hs.append(h_cur)
            h_out = self.norm_t(torch.stack(hs, dim=2)) * avail_mask.unsqueeze(-1).to(h_hat.dtype)
        elif self.temporal_mode == "causal_attn":
            h_out = self.temp_attn(h_hat, avail_mask)
        else:
            h_out = h_hat

        # Edge update (L >= 2 only)
        if self.has_edge_update and e.shape[2] > 0:
            hj = self._gather_pool_h(h_out, pool_idx)
            hi = h_out.unsqueeze(2).expand_as(hj)
            upd = self.edge_mlp(torch.cat((hi, hj, e), dim=-1))
            e_out = self.edge_norm(e + self.drop(upd)) * pool_avail.unsqueeze(-1).to(e.dtype)
        else:
            e_out = e
        return h_out, e_out


class EncoderV21(nn.Module):
    """Encoder v2.1: Retrieve-then-Rerank dynamic sparse interaction encoder."""

    def __init__(self, cfg: EncoderV21Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        de = cfg.d_edge
        ds = cfg.d_scorer
        self.sparse_eval = False

        # Step 0
        self.mlp_node = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.pe_t = nn.Parameter(torch.zeros(1, 1, cfg.obs_len, d))
        nn.init.normal_(self.pe_t, std=0.02)
        self.causal_node = CausalTemporalNode(d, kernel_size=3, dropout=cfg.dropout)
        self.attn_pool_q = nn.Linear(d, 1)

        # Step 1: Local anchor offset head
        self.offset_head = nn.Linear(d, cfg.k_anchors * 2)
        init_offsets = torch.tensor(
            [[1.5, 0.0], [1.0, 1.0], [1.0, -1.0], [0.0, 0.0]], dtype=torch.float32
        )
        if cfg.k_anchors <= len(init_offsets):
            pts = init_offsets[: cfg.k_anchors]
        else:
            ang = torch.linspace(0.0, 2 * math.pi, cfg.k_anchors + 1)[:-1]
            pts = torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1)
        nn.init.normal_(self.offset_head.weight, std=0.02)
        with torch.no_grad():
            self.offset_head.bias.copy_(pts.reshape(-1))
        if cfg.retriever_mode == "fixed_anchor":
            nn.init.zeros_(self.offset_head.weight)
            self.offset_head.weight.requires_grad_(False)
            self.offset_head.bias.requires_grad_(False)

        # Step 2: Edge geometry + optional causal TARG + Scorer
        self.mlp_geo = nn.Sequential(nn.Linear(cfg.geo_dim, de), nn.GELU(), nn.Linear(de, de))
        self.causal_targ = CausalTARG(de, cfg.obs_len) if cfg.use_causal_targ else None

        self.sc_w1 = nn.Linear(d, ds)
        self.sc_w2 = nn.Linear(d, ds, bias=False)
        self.sc_w3 = nn.Linear(de, ds, bias=False)
        self.sc_ln = nn.LayerNorm(ds)
        self.sc_ws = nn.Linear(ds, 1)

        self.sc_w0 = nn.Linear(d, ds)
        self.sc_ln0 = nn.LayerNorm(ds)
        self.sc_out0 = nn.Linear(ds, 1)
        nn.init.constant_(self.sc_out0.bias, cfg.b0_init)

        # Step 4: L interaction layers
        self.layers = nn.ModuleList(
            [
                EdgeSparseInteractionLayer(cfg, has_edge_update=(l < cfg.num_layers - 1))
                for l in range(cfg.num_layers)
            ]
        )
        self.out_proj = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

    def compute_local_frames(self, P: Tensor, avail_mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute velocities, anchor positions p_ref, SE(2) rotation matrices R_i, and t_ref."""
        b, n, t, _ = P.shape
        V = torch.zeros_like(P)
        V[:, :, 1:] = P[:, :, 1:] - P[:, :, :-1]
        if t > 1:
            V[:, :, 0] = V[:, :, 1]

        t_idx = torch.arange(t, device=P.device).view(1, 1, t)
        t_last = (t_idx * avail_mask.to(torch.int64)).max(dim=-1).values  # [B, N]
        first_masked = torch.where(avail_mask, t_idx, torch.full_like(t_idx, t))
        t_first = first_masked.min(dim=-1).values.clamp(max=t - 1)

        gather_last = t_last.view(b, n, 1, 1).expand(-1, -1, 1, 2)
        gather_first = t_first.view(b, n, 1, 1).expand(-1, -1, 1, 2)
        p_ref = torch.gather(P, 2, gather_last).squeeze(2)
        v_ref = torch.gather(V, 2, gather_last).squeeze(2)
        p_first = torch.gather(P, 2, gather_first).squeeze(2)

        disp_fallback = p_ref - p_first
        norm_v = torch.linalg.vector_norm(v_ref, dim=-1)
        norm_d = torch.linalg.vector_norm(disp_fallback, dim=-1)
        use_v = norm_v >= self.cfg.eps_v
        use_d = (~use_v) & (norm_d >= self.cfg.eps_v)

        heading = P.new_zeros((b, n, 2))
        heading[..., 0] = 1.0
        heading = torch.where(use_d.unsqueeze(-1), disp_fallback / norm_d.clamp(min=1e-6).unsqueeze(-1), heading)
        heading = torch.where(use_v.unsqueeze(-1), v_ref / norm_v.clamp(min=1e-6).unsqueeze(-1), heading)
        cos_h, sin_h = heading[..., 0], heading[..., 1]
        R = torch.stack(
            (torch.stack((cos_h, -sin_h), dim=-1), torch.stack((sin_h, cos_h), dim=-1)),
            dim=-2,
        )  # [B, N, 2, 2]
        return V, p_ref, R, t_last

    def retrieve_pool(
        self,
        p_ref: Tensor,
        R: Tensor,
        z: Tensor,
        agent_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Step 1: Compute local anchors and deduplicated candidate pool C_i (+ optional E_i)."""
        b, n, _ = p_ref.shape
        m_cap = self.cfg.pool_size
        deltas = self.offset_head(z.detach()).reshape(b, n, self.cfg.k_anchors, 2)
        anchors_world = p_ref.unsqueeze(2) + _to_world(R, deltas)  # [B, N, K, 2]

        eye = torch.eye(n, dtype=torch.bool, device=p_ref.device).unsqueeze(0)
        other_valid = agent_mask.unsqueeze(1) & agent_mask.unsqueeze(2) & (~eye)  # [B, N, N]
        max_others = max(n - 1, 0)

        # Case 1: Full dense baseline or small scenes where N-1 <= M (identity bypass)
        if self.cfg.retriever_mode == "all" or max_others <= m_cap:
            if max_others == 0:
                empty_idx = torch.zeros((b, n, 0), dtype=torch.int64, device=p_ref.device)
                empty_mask = torch.zeros((b, n, 0), dtype=torch.bool, device=p_ref.device)
                empty_exp_idx = torch.zeros((b, n, 0), dtype=torch.int64, device=p_ref.device)
                empty_exp_mask = torch.zeros((b, n, 0), dtype=torch.bool, device=p_ref.device)
                return deltas, empty_idx, empty_mask, empty_exp_idx, empty_exp_mask

            cap = max_others if self.cfg.retriever_mode == "all" else min(m_cap, max_others)
            # Sort so all valid j != i come first deterministically
            dist = torch.linalg.vector_norm(p_ref.unsqueeze(1) - p_ref.unsqueeze(2), dim=-1)
            dist = dist.masked_fill(~other_valid, 1.0e9)
            pool_vals, pool_idx = dist.topk(cap, dim=-1, largest=False, sorted=True)
            pool_valid = pool_vals < 5.0e8
            empty_exp_idx = torch.zeros((b, n, 0), dtype=torch.int64, device=p_ref.device)
            empty_exp_mask = torch.zeros((b, n, 0), dtype=torch.bool, device=p_ref.device)
            return deltas, pool_idx, pool_valid, empty_exp_idx, empty_exp_mask

        # Case 2: Euclidean kNN retriever ablation
        if self.cfg.retriever_mode == "euclidean_knn":
            dist = torch.linalg.vector_norm(p_ref.unsqueeze(1) - p_ref.unsqueeze(2), dim=-1)
            dist = dist.masked_fill(~other_valid, 1.0e9)
            vals, pool_idx = dist.topk(m_cap, dim=-1, largest=False, sorted=True)
            pool_valid = vals < 5.0e8
        else:
            # Case 3: Anchor kNN union + deduplication (anchor / fixed_anchor / anchor_no_distill)
            # anchors_world: [B, N, K, 2], p_ref: [B, N, 2]
            diff = anchors_world.unsqueeze(3) - p_ref[:, None, None, :, :]  # [B, N, K, N, 2]
            d2 = (diff * diff).sum(dim=-1)
            d2 = d2.masked_fill(~other_valid.unsqueeze(2), 1.0e12)
            s_k = min(self.cfg.s_knn, max_others)
            vals, raw_idx = d2.topk(s_k, dim=-1, largest=False, sorted=True)  # [B, N, K, s_k]
            flat_idx = raw_idx.reshape(b, n, -1)  # [B, N, M_raw]
            flat_valid = (vals < 5.0e11).reshape(b, n, -1)

            m_raw = flat_idx.shape[-1]
            same = flat_idx.unsqueeze(-1) == flat_idx.unsqueeze(-2)  # [B, N, M_raw, M_raw]
            tril = torch.tril(torch.ones((m_raw, m_raw), dtype=torch.bool, device=p_ref.device), diagonal=-1)
            is_dup = (same & tril.view(1, 1, m_raw, m_raw)).any(dim=-1)
            keep = flat_valid & (~is_dup)

            # Compact deduplicated candidates to front
            sort_ord = (~keep).to(torch.int64).argsort(dim=-1, stable=True)
            pool_idx = torch.gather(flat_idx, -1, sort_ord)[..., :m_cap]
            pool_valid = torch.gather(keep, -1, sort_ord)[..., :m_cap]

        # Training-time outside-pool exploration E_i (R candidates)
        r_cap = self.cfg.r_explore
        if self.training and r_cap > 0 and max_others > m_cap:
            in_pool = torch.zeros((b, n, n), dtype=torch.bool, device=p_ref.device)
            in_pool.scatter_(-1, pool_idx.clamp(min=0), pool_valid)
            outside_valid = other_valid & (~in_pool)
            # Uniform random sampling over valid outside-pool candidates
            rand_keys = torch.rand((b, n, n), device=p_ref.device)
            rand_keys = rand_keys.masked_fill(~outside_valid, 2.0)
            r_take = min(r_cap, max_others)
            r_vals, explore_idx = rand_keys.topk(r_take, dim=-1, largest=False)
            explore_valid = r_vals < 1.5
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
        """Compute edge tokens e_ij(t) and selection scores s_ij(t) for arbitrary candidate index tensor."""
        b, n, t, d = h0.shape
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

        dp = _to_local(R, p_j - P.unsqueeze(2))  # [B, N, C, T, 2]
        dv = _to_local(R, v_j - V.unsqueeze(2))  # [B, N, C, T, 2]
        dist = torch.sqrt((dp * dp).sum(dim=-1, keepdim=True) + 1.0e-8)
        log_d = torch.log1p(dist)

        if self.cfg.geo_dim == 5:
            geo = torch.cat((dp, dv, log_d), dim=-1)
        elif self.cfg.geo_dim == 8:
            closing = -(dp * dv).sum(dim=-1, keepdim=True) / (dist + 1.0e-4)
            vi_loc = _to_local(R, V).unsqueeze(2).expand(-1, -1, c, -1, -1)
            vj_loc = _to_local(R, v_j)
            vi_u = vi_loc / torch.sqrt((vi_loc * vi_loc).sum(dim=-1, keepdim=True) + 1.0e-6)
            vj_u = vj_loc / torch.sqrt((vj_loc * vj_loc).sum(dim=-1, keepdim=True) + 1.0e-6)
            cos_a = (vi_u * vj_u).sum(dim=-1, keepdim=True)
            sin_a = vi_u[..., 0:1] * vj_u[..., 1:2] - vi_u[..., 1:2] * vj_u[..., 0:1]
            geo = torch.cat((dp, dv, log_d, closing, cos_a, sin_a), dim=-1)
        else:
            raise ValueError(f"Unsupported geo_dim={self.cfg.geo_dim}")

        geo = geo * cand_avail.unsqueeze(-1).to(geo.dtype)
        eps = self.mlp_geo(geo) * cand_avail.unsqueeze(-1).to(geo.dtype)
        e = self.causal_targ(eps, cand_avail) if self.causal_targ is not None else eps

        w1_i = self.sc_w1(h0) if precomputed_w1 is None else precomputed_w1
        w2_all = self.sc_w2(h0) if precomputed_w2 is None else precomputed_w2
        ds = w2_all.shape[-1]
        w2_j = torch.gather(w2_all, 1, cand_idx.reshape(b, n * c, 1, 1).expand(-1, -1, t, ds)).reshape(b, n, c, t, ds)
        w3_e = self.sc_w3(e)
        sc_hidden = F.gelu(self.sc_ln(w1_i.unsqueeze(2) + w2_j + w3_e))
        s_cand = self.sc_ws(sc_hidden).squeeze(-1) * cand_avail.to(h0.dtype)
        return e, s_cand, cand_avail

    def _select_gate(
        self,
        s_nb: Tensor,
        s_self: Tensor,
        pool_avail: Tensor,
        avail_mask: Tensor,
        p_cur: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Step 3: Self-loop sink Top-p + Pairwise Win-Rate STE (M1) or baseline variants."""
        b, n, m, t = s_nb.shape
        tau_s = self.cfg.tau_s
        mode = self.cfg.selection_mode

        if m == 0:
            ones_self = torch.ones((b, n, t), dtype=s_self.dtype, device=s_self.device)
            return (
                torch.zeros((b, n, 0, t), dtype=torch.bool, device=s_nb.device),
                torch.zeros((b, n, 0, t), dtype=s_nb.dtype, device=s_nb.device),
                ones_self,
                None,
            )

        if mode == "full":
            m_nb = pool_avail
            gamma_nb = pool_avail.to(s_nb.dtype)
            pi_self = s_self.new_zeros((b, n, t))
            return m_nb, gamma_nb, pi_self, None

        if mode == "M0":
            # ART original Top-p over neighbors only (no self-loop sink, no STE)
            nb_bntm = s_nb.permute(0, 1, 3, 2)
            av_bntm = pool_avail.permute(0, 1, 3, 2)
            pi_nb = _safe_masked_softmax(nb_bntm / tau_s, av_bntm, dim=-1)
            if p_cur >= 1.0 - 1e-7:
                m_bntm = av_bntm
            else:
                pi_s, s_idx = pi_nb.sort(dim=-1, descending=True)
                av_s = torch.gather(av_bntm, -1, s_idx)
                csum_excl = pi_s.cumsum(dim=-1) - pi_s
                keep_s = av_s & (csum_excl < p_cur)
                m_bntm = torch.zeros_like(av_bntm).scatter(-1, s_idx, keep_s)
            m_nb = m_bntm.permute(0, 1, 3, 2) & pool_avail
            gamma_nb = m_nb.to(s_nb.dtype)
            pi_self = s_self.new_zeros((b, n, t))
            return m_nb, gamma_nb, pi_self, None

        if mode in ("M1", "M1_no_ste"):
            # Self-loop sink distribution [self, nb_1..nb_M]
            self_bnt = s_self.unsqueeze(-1)  # [B, N, T, 1]
            nb_bntm = s_nb.permute(0, 1, 3, 2)  # [B, N, T, M]
            av_self = avail_mask.unsqueeze(-1)
            av_nb = pool_avail.permute(0, 1, 3, 2)

            logits_all = torch.cat((self_bnt, nb_bntm), dim=-1) / tau_s
            valid_all = torch.cat((av_self, av_nb), dim=-1)
            pi_all = _safe_masked_softmax(logits_all, valid_all, dim=-1)
            pi_self = pi_all[..., 0]

            if p_cur >= 1.0 - 1e-7:
                m_nb = pool_avail
            else:
                pi_s, s_idx = pi_all.sort(dim=-1, descending=True)
                val_s = torch.gather(valid_all, -1, s_idx)
                csum_excl = pi_s.cumsum(dim=-1) - pi_s
                keep_s = val_s & (csum_excl < p_cur)
                m_all = torch.zeros_like(valid_all).scatter(-1, s_idx, keep_s)
                m_nb = m_all[..., 1:].permute(0, 1, 3, 2) & pool_avail

            if mode == "M1_no_ste":
                gamma_nb = m_nb.to(s_nb.dtype)
            else:
                delta = (s_nb - s_self.unsqueeze(2)) / tau_s
                q = torch.sigmoid(delta)
                if self.cfg.linear_tail_eps > 0.0:
                    eps_l = self.cfg.linear_tail_eps
                    q_grad = (1.0 - eps_l) * q + eps_l * delta
                else:
                    q_grad = q
                gamma_nb = (m_nb.to(s_nb.dtype) + q_grad - q_grad.detach()) * pool_avail.to(s_nb.dtype)
            return m_nb, gamma_nb, pi_self, None

        if mode == "M2":
            # Hard-concrete stochastic gate + L0 penalty (Louizos et al. 2018)
            log_alpha = (s_nb - s_self.unsqueeze(2)) / tau_s
            beta = 2.0 / 3.0
            gam, zeta = -0.1, 1.1
            if self.training:
                u = torch.rand_like(log_alpha).clamp(1e-5, 1.0 - 1e-5)
                s_hc = torch.sigmoid((torch.log(u) - torch.log1p(-u) + log_alpha) / beta)
            else:
                s_hc = torch.sigmoid(log_alpha)
            s_bar = s_hc * (zeta - gam) + gam
            gamma_nb = s_bar.clamp(0.0, 1.0) * pool_avail.to(s_nb.dtype)
            m_nb = (gamma_nb > 0.0) & pool_avail
            # Expected L0 probability
            p_nz = torch.sigmoid(log_alpha - beta * math.log(-gam / zeta)) * pool_avail.to(s_nb.dtype)
            n_av = pool_avail.to(s_nb.dtype).sum().clamp(min=1.0)
            l0_loss = p_nz.sum() / n_av
            pi_self = torch.sigmoid(-log_alpha).masked_fill(~pool_avail, 0.0).mean(dim=2)
            return m_nb, gamma_nb, pi_self, l0_loss

        raise ValueError(f"Unknown selection_mode={mode}")

    def forward(
        self,
        P: Tensor,
        avail_mask: Tensor,
        agent_mask: Tensor,
        p_cur: float | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor], dict[str, Any]]:
        if p_cur is None:
            p_cur = self.cfg.p_target
        b, n, t, _ = P.shape

        # Step 0: Local frame + causal single-node temporal encoding
        V, p_ref, R, t_last = self.compute_local_frames(P, avail_mask)
        dp_self = _to_local(R, P - p_ref.unsqueeze(2))
        dv_self = _to_local(R, V)
        spd_self = torch.sqrt((dv_self * dv_self).sum(dim=-1, keepdim=True) + 1.0e-8) * avail_mask.unsqueeze(-1).to(P.dtype)
        u = torch.cat((dp_self, dv_self, spd_self), dim=-1) * avail_mask.unsqueeze(-1).to(P.dtype)
        h_tilde = (self.mlp_node(u) + self.pe_t) * avail_mask.unsqueeze(-1).to(P.dtype)
        h0 = self.causal_node(h_tilde, avail_mask)
        pool_attn = _safe_masked_softmax(self.attn_pool_q(h0).squeeze(-1), avail_mask, dim=-1)
        z = (pool_attn.unsqueeze(-1) * h0).sum(dim=2)  # [B, N, D]

        # Step 1: Retrieve pool + optional training exploration
        deltas, pool_idx, pool_valid, explore_idx, explore_valid = self.retrieve_pool(p_ref, R, z, agent_mask)

        # Step 2: Edge tokens + scores
        w1_pre = self.sc_w1(h0)
        w2_pre = self.sc_w2(h0)
        e, s_nb, pool_avail = self.score_candidates(
            P, V, R, h0, avail_mask, pool_idx, pool_valid, precomputed_w1=w1_pre, precomputed_w2=w2_pre
        )
        s_self = self.sc_out0(F.gelu(self.sc_ln0(self.sc_w0(h0)))).squeeze(-1) * avail_mask.to(h0.dtype)

        # Step 3: Gate selection
        m_nb, gamma_nb, pi_self, l0_loss = self._select_gate(s_nb, s_self, pool_avail, avail_mask, float(p_cur))

        # Adjacent-frame Jaccard change rate (for diagnostics & optional Step 4 input)
        jaccard_diff = h0.new_zeros((b, n, t))
        if m_nb.shape[2] > 0 and t > 1:
            m_cur = m_nb[:, :, :, 1:]
            m_prev = m_nb[:, :, :, :-1]
            inter = (m_cur & m_prev).to(h0.dtype).sum(dim=2)
            union = (m_cur | m_prev).to(h0.dtype).sum(dim=2)
            jacc = torch.where(union > 0, inter / union.clamp(min=1.0), torch.ones_like(union))
            jaccard_diff[:, :, 1:] = 1.0 - jacc

        # Step 4: L interaction layers
        h = h0
        e_cur = e
        for layer in self.layers:
            h, e_cur = layer(
                h, e_cur, pool_idx, pool_avail, gamma_nb, m_nb, avail_mask,
                jaccard_diff=jaccard_diff, sparse_eval=self.sparse_eval,
            )

        h_final = torch.gather(h, 2, t_last.view(b, n, 1, 1).expand(-1, -1, 1, self.cfg.d_model)).squeeze(2)
        E = self.out_proj(torch.cat((z, h_final), dim=-1)) * agent_mask.unsqueeze(-1).to(h0.dtype)

        aux: dict[str, Any] = {
            "P": P,
            "V": V,
            "R": R,
            "p_ref": p_ref,
            "t_last": t_last,
            "h0": h0,
            "z": z,
            "avail_mask": avail_mask,
            "deltas": deltas,
            "pool_idx": pool_idx,
            "pool_valid": pool_valid,
            "pool_avail": pool_avail,
            "explore_idx": explore_idx,
            "explore_valid": explore_valid,
            "s_nb": s_nb,
            "s_self": s_self,
            "m_nb": m_nb,
            "gamma_nb": gamma_nb,
            "pi_self": pi_self,
            "jaccard_diff": jaccard_diff,
            "l0_loss": l0_loss,
            "w1_pre": w1_pre,
            "w2_pre": w2_pre,
        }
        return E, (p_ref, R), aux

    @torch.no_grad()
    def dense_audit_recall(self, P: Tensor, avail_mask: Tensor, agent_mask: Tensor, aux: dict[str, Any], top_r: int = 5) -> dict[str, float]:
        """Score ALL N-1 agents at eval time on dense scenes (N-1 > M) to measure true pool recall."""
        b, n, _ = aux["p_ref"].shape
        m_cap = self.cfg.pool_size
        if n - 1 <= m_cap:
            return {"crowded_agents": 0, "recall_top5": float("nan"), "win_mass_recall": float("nan")}
        eye = torch.eye(n, dtype=torch.bool, device=P.device).unsqueeze(0)
        all_idx = torch.arange(n, device=P.device).view(1, 1, n).expand(b, n, n)
        other_valid = agent_mask.unsqueeze(1) & agent_mask.unsqueeze(2) & (~eye)
        # Filter to scenes actually exceeding M
        n_valid_scene = agent_mask.sum(dim=1)  # [B]
        crowded_mask = (n_valid_scene - 1 > m_cap).unsqueeze(1) & agent_mask  # [B, N]
        if not crowded_mask.any():
            return {"crowded_agents": 0, "recall_top5": float("nan"), "win_mass_recall": float("nan")}

        _, s_all, av_all = self.score_candidates(
            P, aux["V"], aux["R"], aux["h0"], avail_mask, all_idx, other_valid
        )
        # Time-decayed importance weight rho over all N-1 others
        t = P.shape[2]
        w_t = torch.exp(-torch.arange(t - 1, -1, -1, device=P.device, dtype=P.dtype) / self.cfg.lam_t).view(1, 1, 1, t)
        q_all = torch.sigmoid((s_all - aux["s_self"].unsqueeze(2)) / self.cfg.tau_s) * av_all.to(P.dtype)
        w_eff = w_t * av_all.to(P.dtype)
        rho_all = (w_eff * q_all).sum(dim=-1) / w_eff.sum(dim=-1).clamp(min=1.0e-6)
        rho_all = rho_all.masked_fill(~other_valid, -1.0)

        in_pool = torch.zeros((b, n, n), dtype=torch.bool, device=P.device)
        in_pool.scatter_(-1, aux["pool_idx"].clamp(min=0), aux["pool_valid"])

        top_k = min(top_r, n - 1)
        _, top_idx = rho_all.topk(top_k, dim=-1)
        hit = torch.gather(in_pool, -1, top_idx).to(P.dtype).mean(dim=-1)  # [B, N]

        pos_rho = rho_all.clamp(min=0.0)
        pool_mass = (pos_rho * in_pool.to(P.dtype)).sum(dim=-1)
        tot_mass = pos_rho.sum(dim=-1).clamp(min=1.0e-6)
        mass_rec = pool_mass / tot_mass

        return {
            "crowded_agents": int(crowded_mask.sum().item()),
            "recall_top5": float(hit[crowded_mask].mean().item()),
            "win_mass_recall": float(mass_rec[crowded_mask].mean().item()),
        }

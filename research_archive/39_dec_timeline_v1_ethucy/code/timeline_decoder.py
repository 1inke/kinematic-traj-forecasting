"""Timeline-Continuation Intent-State Decoupled Decoder (D0 / D1 / D2 / D3 + ART wrapper)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from art_decoder import ARTNonARDecoder
from encoder_v22s import _safe_masked_softmax


@dataclass
class TimelineDecoderConfig:
    variant: str = "D3"          # ART | D0 | D1 | D2 | D3
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    obs_len: int = 8
    pred_len: int = 12
    num_modes: int = 20
    n_state_layers: int = 2
    n_couple_layers: int = 1
    output_mode: str = "vel"     # pos | vel
    dt: float = 0.4
    dropout: float = 0.1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultiHeadAttn(nn.Module):
    """Explicit multi-head attention using _safe_masked_softmax to stay NaN-free under arbitrary padding."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        q_in: Tensor,
        k_in: Tensor,
        v_in: Tensor,
        key_mask: Tensor | None = None,
    ) -> Tensor:
        # q_in: [M, Lq, D], k_in/v_in: [M, Lk, D], key_mask: [M, Lq, Lk] or [M, Lk]
        m, lq, _ = q_in.shape
        lk = k_in.shape[1]
        nh, dh = self.n_heads, self.d_head

        q = self.wq(q_in).reshape(m, lq, nh, dh).transpose(1, 2)
        k = self.wk(k_in).reshape(m, lk, nh, dh).transpose(1, 2)
        v = self.wv(v_in).reshape(m, lk, nh, dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(dh))
        if key_mask is not None:
            if key_mask.ndim == 2:
                km = key_mask[:, None, None, :].expand(-1, nh, lq, -1)
            else:
                km = key_mask.unsqueeze(1).expand(-1, nh, -1, -1)
            attn = _safe_masked_softmax(scores, km, dim=-1)
        else:
            attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(m, lq, self.d_model)
        return self.wo(out)


class SelfAttnBlock(nn.Module):
    """Pre-LN bidirectional self-attention + FFN block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttn(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        if valid_mask is not None:
            pair_mask = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)
        else:
            pair_mask = None
        h1 = self.norm1(x)
        x = x + self.drop1(self.attn(h1, h1, h1, key_mask=pair_mask))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class CrossAttnBlock(nn.Module):
    """Pre-LN cross-attention + FFN block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttn(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, q_x: Tensor, kv_x: Tensor, kv_mask: Tensor | None = None) -> Tensor:
        qn = self.norm_q(q_x)
        kvn = self.norm_kv(kv_x)
        q_x = q_x + self.drop1(self.attn(qn, kvn, kvn, key_mask=kv_mask))
        q_x = q_x + self.drop2(self.ffn(self.norm2(q_x)))
        return q_x


class CouplingAxialBlock(nn.Module):
    """Bidirectional within-mode temporal attention + cross-mode per-step attention on [M, K, T, D]."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.temp_sa = SelfAttnBlock(d_model, n_heads, d_ff, dropout=dropout)
        self.mode_sa = SelfAttnBlock(d_model, n_heads, d_ff, dropout=dropout)

    def forward(self, h: Tensor) -> Tensor:
        m, k, t, d = h.shape
        ht = self.temp_sa(h.reshape(m * k, t, d)).reshape(m, k, t, d)
        hm = self.mode_sa(ht.permute(0, 2, 1, 3).reshape(m * t, k, d)).reshape(m, t, k, d).permute(0, 2, 1, 3)
        return hm


class TimelineIntentStateDecoder(nn.Module):
    """Intent-State Decoupled Decoder with Timeline Continuation & Kinematic Velocity Integration."""

    def __init__(self, cfg: TimelineDecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        k = cfg.num_modes
        t_obs = cfg.obs_len
        t_pred = cfg.pred_len

        if cfg.variant not in ("D0", "D1", "D2", "D3"):
            raise ValueError(f"Unsupported variant={cfg.variant} in TimelineIntentStateDecoder")

        # Intent branch (shared across D0, D1, D2, D3): reads 1+T_obs memory tokens + E_i
        self.intent_queries = nn.Parameter(torch.empty(1, k, d))
        nn.init.normal_(self.intent_queries, std=0.02)
        self.mem_pos_emb = nn.Parameter(torch.empty(1, 1 + t_obs, d))
        nn.init.normal_(self.mem_pos_emb, std=0.02)
        self.intent_cross = CrossAttnBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout)
        self.intent_self = SelfAttnBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout)

        if cfg.variant == "D0":
            self.head_d0 = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, t_pred * 2),
            )
            self.conf_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
            )
            return

        # Auxiliary intent head (for L_m)
        self.head_m = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, t_pred * 2),
        )

        # State branch: D1 (DeMo-style) vs D2/D3 (Timeline continuation)
        if cfg.variant == "D1":
            tau = torch.arange(1, t_pred + 1, dtype=torch.float32).unsqueeze(-1) / float(t_pred)
            self.register_buffer("tau", tau)
            self.ts_init_mlp = nn.Sequential(
                nn.Linear(1, d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            self.hist_pos_emb = nn.Parameter(torch.empty(1, t_obs, d))
            nn.init.normal_(self.hist_pos_emb, std=0.02)
            self.state_cross = CrossAttnBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout)
            self.state_self_layers = nn.ModuleList(
                [SelfAttnBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout) for _ in range(max(0, cfg.n_state_layers - 1))]
            )
        else:
            self.future_prompts = nn.Parameter(torch.empty(1, t_pred, d))
            nn.init.normal_(self.future_prompts, std=0.02)
            self.time_pos_emb = nn.Parameter(torch.empty(1, t_obs + t_pred, d))
            nn.init.normal_(self.time_pos_emb, std=0.02)
            self.state_layers = nn.ModuleList(
                [SelfAttnBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout) for _ in range(cfg.n_state_layers)]
            )

        # State auxiliary head (L_ts)
        self.head_ts = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 2),
        )

        # Coupling axial layers (D1, D2, D3)
        self.couple_layers = nn.ModuleList(
            [CouplingAxialBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout) for _ in range(cfg.n_couple_layers)]
        )
        self.head_main = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 2),
        )
        self.conf_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    def _to_positions(self, raw: Tensor) -> Tensor:
        if self.cfg.output_mode == "vel":
            return torch.cumsum(raw * float(self.cfg.dt), dim=-2)
        return raw

    def forward(
        self,
        E: Tensor,
        h_seq: Tensor,
        z: Tensor,
        avail_mask: Tensor,
        p_ref: Tensor,
        R: Tensor,
    ) -> dict[str, Tensor | None]:
        """Decode [M, D] / [M, T_obs, D] agent representations into local & world predictions."""
        m = E.shape[0]
        if m == 0:
            t_pred, k = self.cfg.pred_len, self.cfg.num_modes
            empty_y = E.new_zeros((0, k, t_pred, 2))
            empty_l = E.new_zeros((0, k))
            return {
                "Y_world": empty_y,
                "Y_local": empty_y,
                "logits": empty_l,
                "Y_ts_local": None,
                "Y_m_local": None,
            }

        # Intent branch
        mem = torch.cat((z.unsqueeze(1), h_seq), dim=1) + self.mem_pos_emb
        ones_z = torch.ones((m, 1), dtype=torch.bool, device=E.device)
        mem_mask = torch.cat((ones_z, avail_mask), dim=1)
        q_int = self.intent_queries.expand(m, -1, -1) + E.unsqueeze(1)
        m_tok = self.intent_cross(q_int, mem, kv_mask=mem_mask)
        m_tok = self.intent_self(m_tok)  # [M, K, D]

        if self.cfg.variant == "D0":
            raw_d0 = self.head_d0(m_tok).reshape(m, self.cfg.num_modes, self.cfg.pred_len, 2)
            y_local = self._to_positions(raw_d0)
            y_world = p_ref[:, None, None, :] + torch.einsum("mij,mktj->mkti", R, y_local)
            logits = self.conf_head(m_tok).squeeze(-1)
            return {
                "Y_world": y_world,
                "Y_local": y_local,
                "logits": logits,
                "Y_ts_local": None,
                "Y_m_local": None,
            }

        # Auxiliary intent trajectory [M, K, T_pred, 2] (always direct pos to supervise "where to go")
        y_m_local = self.head_m(m_tok).reshape(m, self.cfg.num_modes, self.cfg.pred_len, 2)

        # State branch
        if self.cfg.variant == "D1":
            s = self.ts_init_mlp(self.tau).unsqueeze(0).expand(m, -1, -1)
            h_hist = (h_seq + self.hist_pos_emb) * avail_mask.unsqueeze(-1).to(h_seq.dtype)
            s = self.state_cross(s, h_hist, kv_mask=avail_mask)
            for layer in self.state_self_layers:
                s = layer(s)
        else:
            prompts = self.future_prompts.expand(m, -1, -1)
            seq = torch.cat((h_seq, prompts), dim=1) + self.time_pos_emb
            ones_fut = torch.ones((m, self.cfg.pred_len), dtype=torch.bool, device=E.device)
            seq_mask = torch.cat((avail_mask, ones_fut), dim=1)
            for layer in self.state_layers:
                seq = layer(seq, valid_mask=seq_mask)
            s = seq[:, self.cfg.obs_len :, :]  # [M, T_pred, D]

        y_ts_local = self._to_positions(self.head_ts(s))  # [M, T_pred, 2]

        # Coupling layer
        grid = m_tok.unsqueeze(2) + s.unsqueeze(1)  # [M, K, T_pred, D]
        for layer in self.couple_layers:
            grid = layer(grid)

        y_local = self._to_positions(self.head_main(grid))
        y_world = p_ref[:, None, None, :] + torch.einsum("mij,mktj->mkti", R, y_local)
        logits = self.conf_head(grid.mean(dim=2)).squeeze(-1)
        return {
            "Y_world": y_world,
            "Y_local": y_local,
            "logits": logits,
            "Y_ts_local": y_ts_local,
            "Y_m_local": y_m_local,
        }


class TrajectoryTimelineModel(nn.Module):
    """Unified wrapper combining EncoderV22Spec with either TimelineIntentStateDecoder or ARTNonARDecoder."""

    def __init__(self, encoder: nn.Module, dec_cfg: TimelineDecoderConfig) -> None:
        super().__init__()
        self.encoder = encoder
        self.dec_cfg = dec_cfg
        if dec_cfg.variant == "ART":
            self.decoder = ARTNonARDecoder(
                d_model=dec_cfg.d_model,
                num_modes=dec_cfg.num_modes,
                pred_len=dec_cfg.pred_len,
                dropout=dec_cfg.dropout,
            )
        else:
            self.decoder = TimelineIntentStateDecoder(dec_cfg)

    def forward(
        self,
        P: Tensor,
        avail_mask: Tensor,
        agent_mask: Tensor,
        p_cur: float | None = None,
        target_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        E, (p_ref, R), aux = self.encoder(P, avail_mask, agent_mask, p_cur=p_cur)
        b, n, _ = E.shape
        k, t_pred = self.dec_cfg.num_modes, self.dec_cfg.pred_len

        if self.dec_cfg.variant == "ART":
            if target_mask is None:
                Y_world, logits, Y_local = self.decoder(E, (p_ref, R))
                aux["dec_tgt"] = None
                aux["Y_local"] = Y_local
                return Y_world, logits, aux

            E_tgt = E[target_mask]
            p_tgt = p_ref[target_mask]
            R_tgt = R[target_mask]
            if E_tgt.shape[0] == 0:
                Y_world = E.new_zeros((b, n, k, t_pred, 2))
                logits = E.new_zeros((b, n, k))
                aux["dec_tgt"] = {
                    "Y_local": E.new_zeros((0, k, t_pred, 2)),
                    "logits": E.new_zeros((0, k)),
                    "Y_ts_local": None,
                    "Y_m_local": None,
                    "p_ref": p_tgt,
                    "R": R_tgt,
                }
                return Y_world, logits, aux

            Yw_t, lg_t, Yl_t = self.decoder(E_tgt.unsqueeze(1), (p_tgt.unsqueeze(1), R_tgt.unsqueeze(1)))
            Yw_t = Yw_t.squeeze(1)
            lg_t = lg_t.squeeze(1)
            Yl_t = Yl_t.squeeze(1)
            Y_world = E.new_zeros((b, n, k, t_pred, 2))
            logits = E.new_zeros((b, n, k))
            Y_world[target_mask] = Yw_t
            logits[target_mask] = lg_t
            aux["dec_tgt"] = {
                "Y_local": Yl_t,
                "logits": lg_t,
                "Y_ts_local": None,
                "Y_m_local": None,
                "p_ref": p_tgt,
                "R": R_tgt,
            }
            return Y_world, logits, aux

        h_seq = aux["h_seq"]
        z = aux["z"]
        if target_mask is None:
            out = self.decoder(
                E.reshape(b * n, -1),
                h_seq.reshape(b * n, self.dec_cfg.obs_len, -1),
                z.reshape(b * n, -1),
                avail_mask.reshape(b * n, self.dec_cfg.obs_len),
                p_ref.reshape(b * n, 2),
                R.reshape(b * n, 2, 2),
            )
            Y_world = out["Y_world"].reshape(b, n, k, t_pred, 2)
            logits = out["logits"].reshape(b, n, k)
            aux["Y_local"] = out["Y_local"].reshape(b, n, k, t_pred, 2)
            aux["dec_tgt"] = None
            return Y_world, logits, aux

        E_t = E[target_mask]
        h_t = h_seq[target_mask]
        z_t = z[target_mask]
        av_t = avail_mask[target_mask]
        p_t = p_ref[target_mask]
        R_t = R[target_mask]
        out = self.decoder(E_t, h_t, z_t, av_t, p_t, R_t)

        Y_world = E.new_zeros((b, n, k, t_pred, 2))
        logits = E.new_zeros((b, n, k))
        Y_world[target_mask] = out["Y_world"]
        logits[target_mask] = out["logits"]
        aux["dec_tgt"] = {
            "Y_local": out["Y_local"],
            "logits": out["logits"],
            "Y_ts_local": out["Y_ts_local"],
            "Y_m_local": out["Y_m_local"],
            "p_ref": p_t,
            "R": R_t,
        }
        return Y_world, logits, aux

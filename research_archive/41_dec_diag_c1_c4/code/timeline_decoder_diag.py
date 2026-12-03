"""Diagnostic decoders: Phase 40 Route B (with C2 residual bypass hooks) + C3 variants (D0_E_only, ART_h_pool)."""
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
class TimelineDecoderDiagConfig:
    variant: str = "D3"          # ART | ART_h_pool | D0 | D0_E_only | D1 | D2 | D3
    d_model: int = 64
    n_heads: int = 4
    d_ff_state: int = 64
    d_couple: int = 32
    n_heads_couple: int = 4
    d_ff_couple: int = 64
    obs_len: int = 8
    pred_len: int = 12
    num_modes: int = 20
    n_state_layers: int = 2
    n_couple_layers: int = 1
    output_mode: str = "vel"     # pos | vel
    dt: float = 0.4
    dropout: float = 0.1
    layerscale_init: float = 0.1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MultiHeadAttn(nn.Module):
    """Explicit multi-head attention using _safe_masked_softmax to stay NaN-free under padding."""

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
    """Pre-LN bidirectional self-attention + FFN with LayerScale."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        layerscale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttn(d_model, n_heads, dropout=dropout)
        self.gamma1 = nn.Parameter(torch.full((d_model,), float(layerscale_init)))
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.gamma2 = nn.Parameter(torch.full((d_model,), float(layerscale_init)))
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        pair_mask = (valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)) if valid_mask is not None else None
        h1 = self.norm1(x)
        x = x + self.drop1(self.gamma1 * self.attn(h1, h1, h1, key_mask=pair_mask))
        x = x + self.drop2(self.gamma2 * self.ffn(self.norm2(x)))
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class CrossAttnBlock(nn.Module):
    """Pre-LN cross-attention + FFN with LayerScale."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        layerscale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttn(d_model, n_heads, dropout=dropout)
        self.gamma1 = nn.Parameter(torch.full((d_model,), float(layerscale_init)))
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.gamma2 = nn.Parameter(torch.full((d_model,), float(layerscale_init)))
        self.drop2 = nn.Dropout(dropout)

    def forward(self, q_x: Tensor, kv_x: Tensor, kv_mask: Tensor | None = None) -> Tensor:
        qn = self.norm_q(q_x)
        kvn = self.norm_kv(kv_x)
        q_x = q_x + self.drop1(self.gamma1 * self.attn(qn, kvn, kvn, key_mask=kv_mask))
        q_x = q_x + self.drop2(self.gamma2 * self.ffn(self.norm2(q_x)))
        return q_x


class CouplingAxialBlock(nn.Module):
    """Bottleneck axial coupling on [M, K, T, d_couple] (temporal SA + mode SA)."""

    def __init__(
        self,
        d_couple: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        layerscale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.temp_sa = SelfAttnBlock(d_couple, n_heads, d_ff, dropout=dropout, layerscale_init=layerscale_init)
        self.mode_sa = SelfAttnBlock(d_couple, n_heads, d_ff, dropout=dropout, layerscale_init=layerscale_init)

    def forward(self, h: Tensor) -> Tensor:
        m, k, t, d = h.shape
        ht = self.temp_sa(h.reshape(m * k, t, d)).reshape(m, k, t, d)
        hm = self.mode_sa(ht.permute(0, 2, 1, 3).reshape(m * t, k, d)).reshape(m, t, k, d).permute(0, 2, 1, 3)
        return hm


class TimelineIntentStateDecoderV2B(nn.Module):
    """Checkpoint-compatible Phase 40 Route B decoder with C2 diagnostic hooks + C3 D0_E_only variant."""

    def __init__(self, cfg: TimelineDecoderDiagConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        dc = cfg.d_couple
        k = cfg.num_modes
        t_obs = cfg.obs_len
        t_pred = cfg.pred_len

        if cfg.variant not in ("D0", "D0_E_only", "D1", "D2", "D3"):
            raise ValueError(f"Unsupported variant={cfg.variant} in TimelineIntentStateDecoderV2B")

        self.intent_queries = nn.Parameter(torch.empty(1, k, d))
        nn.init.normal_(self.intent_queries, std=0.20)
        if cfg.variant == "D0_E_only":
            self.mem_pos_emb_e = nn.Parameter(torch.empty(1, 1, d))
            nn.init.normal_(self.mem_pos_emb_e, std=0.02)
        else:
            self.mem_pos_emb = nn.Parameter(torch.empty(1, 1 + t_obs, d))
            nn.init.normal_(self.mem_pos_emb, std=0.02)

        self.intent_cross = CrossAttnBlock(
            d, cfg.n_heads, cfg.d_ff_state, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init
        )
        self.intent_self = SelfAttnBlock(
            d, cfg.n_heads, cfg.d_ff_state, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init
        )

        self.head_m = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, t_pred * 2),
        )

        if cfg.variant in ("D0", "D0_E_only"):
            self.conf_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
            )
            return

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
            self.state_cross = CrossAttnBlock(
                d, cfg.n_heads, cfg.d_ff_state, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init
            )
            self.state_self_layers = nn.ModuleList(
                [
                    SelfAttnBlock(
                        d, cfg.n_heads, cfg.d_ff_state, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init
                    )
                    for _ in range(max(0, cfg.n_state_layers - 1))
                ]
            )
        else:
            self.future_prompts = nn.Parameter(torch.empty(1, t_pred, d))
            nn.init.normal_(self.future_prompts, std=0.05)
            self.time_pos_emb = nn.Parameter(torch.empty(1, t_obs + t_pred, d))
            nn.init.normal_(self.time_pos_emb, std=0.02)
            self.state_layers = nn.ModuleList(
                [
                    SelfAttnBlock(
                        d, cfg.n_heads, cfg.d_ff_state, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init
                    )
                    for _ in range(cfg.n_state_layers)
                ]
            )

        self.head_ts = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 2),
        )

        self.proj_in = nn.Linear(d, dc)
        self.couple_layers = nn.ModuleList(
            [
                CouplingAxialBlock(
                    dc, cfg.n_heads_couple, cfg.d_ff_couple, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init
                )
                for _ in range(cfg.n_couple_layers)
            ]
        )
        res_out = nn.Linear(dc, 2)
        nn.init.normal_(res_out.weight, std=0.01)
        nn.init.zeros_(res_out.bias)
        self.head_res = nn.Sequential(
            nn.Linear(dc, dc),
            nn.GELU(),
            res_out,
        )

        self.conf_head = nn.Sequential(
            nn.Linear(d + dc, d),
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
        *,
        zero_res: bool = False,
        zero_grid_for_conf: bool = False,
        return_diag: bool = False,
    ) -> dict[str, Tensor | None]:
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
        if self.cfg.variant == "D0_E_only":
            mem = E.unsqueeze(1) + self.mem_pos_emb_e
            mem_mask = torch.ones((m, 1), dtype=torch.bool, device=E.device)
        else:
            mem = torch.cat((z.unsqueeze(1), h_seq), dim=1) + self.mem_pos_emb
            ones_z = torch.ones((m, 1), dtype=torch.bool, device=E.device)
            mem_mask = torch.cat((ones_z, avail_mask), dim=1)

        q_int = self.intent_queries.expand(m, -1, -1) + E.unsqueeze(1)
        m_tok = self.intent_self(self.intent_cross(q_int, mem, kv_mask=mem_mask))  # [M, K, D]

        raw_m = self.head_m(m_tok).reshape(m, self.cfg.num_modes, self.cfg.pred_len, 2)
        y_m_local = self._to_positions(raw_m)

        if self.cfg.variant in ("D0", "D0_E_only"):
            y_world = p_ref[:, None, None, :] + torch.einsum("mij,mktj->mkti", R, y_m_local)
            logits = self.conf_head(m_tok.detach()).squeeze(-1)
            return {
                "Y_world": y_world,
                "Y_local": y_m_local,
                "logits": logits,
                "Y_ts_local": None,
                "Y_m_local": None,
            }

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

        grid = self.proj_in(m_tok.unsqueeze(2) + s.unsqueeze(1))  # [M, K, T_pred, d_couple]
        for layer in self.couple_layers:
            grid = layer(grid)

        raw_res = self.head_res(grid)
        eff_res = torch.zeros_like(raw_res) if zero_res else raw_res
        if self.cfg.output_mode == "vel":
            y_local = torch.cumsum((raw_m + eff_res) * float(self.cfg.dt), dim=-2)
        else:
            y_local = y_m_local + eff_res

        y_world = p_ref[:, None, None, :] + torch.einsum("mij,mktj->mkti", R, y_local)
        grid_pool = torch.zeros_like(grid.mean(dim=2)) if zero_grid_for_conf else grid.mean(dim=2)
        conf_feat = torch.cat((m_tok, grid_pool), dim=-1).detach()
        logits = self.conf_head(conf_feat).squeeze(-1)

        res_dict: dict[str, Tensor | None] = {
            "Y_world": y_world,
            "Y_local": y_local,
            "logits": logits,
            "Y_ts_local": y_ts_local,
            "Y_m_local": y_m_local,
        }
        if return_diag:
            res_dict["raw_m"] = raw_m
            res_dict["raw_res"] = raw_res
        return res_dict


class ARTHPoolDecoder(nn.Module):
    """C3 diagnostic decoder: ART MLP fed by fusion of E and masked mean-pooled h_seq."""

    def __init__(
        self,
        d_model: int = 64,
        num_modes: int = 20,
        pred_len: int = 12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.eh_proj = nn.Linear(2 * d_model, d_model)
        self.art = ARTNonARDecoder(
            d_model=d_model,
            num_modes=num_modes,
            pred_len=pred_len,
            dropout=dropout,
        )

    def forward(
        self,
        E: Tensor,
        h_seq: Tensor,
        avail_mask: Tensor,
        p_ref: Tensor,
        R: Tensor,
    ) -> dict[str, Tensor | None]:
        m = E.shape[0]
        if m == 0:
            k, t_pred = self.art.num_modes, self.art.pred_len
            empty_y = E.new_zeros((0, k, t_pred, 2))
            empty_l = E.new_zeros((0, k))
            return {"Y_world": empty_y, "Y_local": empty_y, "logits": empty_l, "Y_ts_local": None, "Y_m_local": None}

        mask_f = avail_mask.unsqueeze(-1).to(h_seq.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        h_pool = (h_seq * mask_f).sum(dim=1) / denom  # [M, D]
        fused = F.gelu(self.eh_proj(torch.cat((E, h_pool), dim=-1)))  # [M, D]
        Yw_t, lg_t, Yl_t = self.art(fused.unsqueeze(1), (p_ref.unsqueeze(1), R.unsqueeze(1)))
        return {
            "Y_world": Yw_t.squeeze(1),
            "Y_local": Yl_t.squeeze(1),
            "logits": lg_t.squeeze(1),
            "Y_ts_local": None,
            "Y_m_local": None,
        }


class TrajectoryDiagModel(nn.Module):
    """Unified wrapper supporting ART, ART_h_pool, D0, D0_E_only, D1, D2, D3 (checkpoint-compatible with Phase 40)."""

    def __init__(self, encoder: nn.Module, dec_cfg: TimelineDecoderDiagConfig) -> None:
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
        elif dec_cfg.variant == "ART_h_pool":
            self.decoder = ARTHPoolDecoder(
                d_model=dec_cfg.d_model,
                num_modes=dec_cfg.num_modes,
                pred_len=dec_cfg.pred_len,
                dropout=dec_cfg.dropout,
            )
        else:
            self.decoder = TimelineIntentStateDecoderV2B(dec_cfg)

    def forward(
        self,
        P: Tensor,
        avail_mask: Tensor,
        agent_mask: Tensor,
        p_cur: float | None = None,
        target_mask: Tensor | None = None,
        *,
        zero_res: bool = False,
        zero_grid_for_conf: bool = False,
        return_diag: bool = False,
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
            Yw_t, lg_t, Yl_t = Yw_t.squeeze(1), lg_t.squeeze(1), Yl_t.squeeze(1)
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
        if self.dec_cfg.variant == "ART_h_pool":
            if target_mask is None:
                out = self.decoder(
                    E.reshape(b * n, -1),
                    h_seq.reshape(b * n, self.dec_cfg.obs_len, -1),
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
            av_t = avail_mask[target_mask]
            p_t = p_ref[target_mask]
            R_t = R[target_mask]
            out = self.decoder(E_t, h_t, av_t, p_t, R_t)
            Y_world = E.new_zeros((b, n, k, t_pred, 2))
            logits = E.new_zeros((b, n, k))
            Y_world[target_mask] = out["Y_world"]
            logits[target_mask] = out["logits"]
            aux["dec_tgt"] = {
                "Y_local": out["Y_local"],
                "logits": out["logits"],
                "Y_ts_local": None,
                "Y_m_local": None,
                "p_ref": p_t,
                "R": R_t,
            }
            return Y_world, logits, aux

        if target_mask is None:
            out = self.decoder(
                E.reshape(b * n, -1),
                h_seq.reshape(b * n, self.dec_cfg.obs_len, -1),
                z.reshape(b * n, -1),
                avail_mask.reshape(b * n, self.dec_cfg.obs_len),
                p_ref.reshape(b * n, 2),
                R.reshape(b * n, 2, 2),
                zero_res=zero_res,
                zero_grid_for_conf=zero_grid_for_conf,
                return_diag=return_diag,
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
        out = self.decoder(
            E_t, h_t, z_t, av_t, p_t, R_t,
            zero_res=zero_res,
            zero_grid_for_conf=zero_grid_for_conf,
            return_diag=return_diag,
        )

        Y_world = E.new_zeros((b, n, k, t_pred, 2))
        logits = E.new_zeros((b, n, k))
        Y_world[target_mask] = out["Y_world"]
        logits[target_mask] = out["logits"]
        dec_tgt: dict[str, Any] = {
            "Y_local": out["Y_local"],
            "logits": out["logits"],
            "Y_ts_local": out["Y_ts_local"],
            "Y_m_local": out["Y_m_local"],
            "p_ref": p_t,
            "R": R_t,
        }
        if return_diag:
            dec_tgt["raw_m"] = out.get("raw_m")
            dec_tgt["raw_res"] = out.get("raw_res")
        aux["dec_tgt"] = dec_tgt
        return Y_world, logits, aux

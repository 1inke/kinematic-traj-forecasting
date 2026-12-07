"""Fair DeMo-style Social-Context Decoupled Decoder (EXP-DEMO-FAIR)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from art_decoder import ARTNonARDecoder
from encoder_v22s import _safe_masked_softmax


@dataclass
class DemoFairDecoderConfig:
    variant: str = "S_D1"          # ART | R_D0 | S_D0 | S_D0_wide | S_D1 | S_D1_byp | H_D1 | S_D1_noaux
    context_mode: str = "social"     # none | history | social
    has_state_branch: bool = True
    use_bypass: bool = False
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 64
    d_ff_mode: int = 64
    n_mode_sa_layers: int = 1
    n_state_sa_layers: int = 1
    n_couple_layers: int = 1
    obs_len: int = 8
    pred_len: int = 12
    num_modes: int = 20
    output_mode: str = "pos"         # all D arms use pos to avoid integration confound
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


class CouplingDeMoBlock(nn.Module):
    """DeMo eq.(4) without BiMamba: CrossAttn(context) -> Temporal SA -> Mode SA (64-dim, no bottleneck)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        layerscale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.cross = CrossAttnBlock(d_model, n_heads, d_ff, dropout=dropout, layerscale_init=layerscale_init)
        self.temp_sa = SelfAttnBlock(d_model, n_heads, d_ff, dropout=dropout, layerscale_init=layerscale_init)
        self.mode_sa = SelfAttnBlock(d_model, n_heads, d_ff, dropout=dropout, layerscale_init=layerscale_init)

    def forward(self, h: Tensor, ctx: Tensor, ctx_mask: Tensor) -> Tensor:
        m, k, t, d = h.shape
        hc = self.cross(h.reshape(m, k * t, d), ctx, kv_mask=ctx_mask).reshape(m, k, t, d)
        ht = self.temp_sa(hc.reshape(m * k, t, d)).reshape(m, k, t, d)
        hm = self.mode_sa(ht.permute(0, 2, 1, 3).reshape(m * t, k, d)).reshape(m, t, k, d).permute(0, 2, 1, 3)
        return hm


class SocialContextBuilder(nn.Module):
    """Builds F_i = [2 self tokens (z_i, h_i(t_last)) ; 0..16 admitted neighbor tokens at t_last]."""

    def __init__(self, d_model: int = 64) -> None:
        super().__init__()
        self.type_emb = nn.Parameter(torch.empty(3, d_model))
        nn.init.normal_(self.type_emb, std=0.02)
        self.w_n = nn.Linear(d_model, d_model)
        self.mlp_g = nn.Sequential(
            nn.Linear(5, 16),
            nn.GELU(),
            nn.Linear(16, d_model),
        )

    def forward(self, aux: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor]:
        z = aux["z"]                    # [B, N, D]
        h_seq = aux["h_seq"]            # [B, N, T, D]
        t_last = aux["t_last"]          # [B, N]
        P = aux["P"]                    # [B, N, T, 2]
        V = aux["V"]                    # [B, N, T, 2]
        R = aux["R"]                    # [B, N, 2, 2]
        pool_idx = aux["pool_idx"]      # [B, N, M]
        pool_valid = aux["pool_valid"]  # [B, N, M]
        pool_avail = aux["pool_avail"]  # [B, N, M, T]
        m_nb = aux["m_nb"]              # [B, N, M, T]

        b, n, _, d = h_seq.shape
        m = pool_idx.shape[2]

        # 2 self tokens: z_i and h_i^(L)(t_last_i)
        idx_t_d = t_last.view(b, n, 1, 1).expand(-1, -1, 1, d)
        h_last = torch.gather(h_seq, 2, idx_t_d).squeeze(2)  # [B, N, D]
        self_tok = torch.stack((z, h_last), dim=2) + self.type_emb[:2].view(1, 1, 2, d)
        self_mask = torch.ones((b, n, 2), dtype=torch.bool, device=z.device)

        if m == 0:
            return self_tok, self_mask, torch.zeros((b, n), dtype=torch.float32, device=z.device)

        # Neighbor encoder readouts at each neighbor's own last observed step t_last_j
        nb_h = torch.gather(h_last, 1, pool_idx.reshape(b, n * m, 1).expand(-1, -1, d)).reshape(b, n, m, d)

        # 5D local geometry at target i's t_last_i, matching encoder geo_core
        idx_t_2 = t_last.view(b, n, 1, 1).expand(-1, -1, 1, 2)
        p_i = torch.gather(P, 2, idx_t_2).squeeze(2)  # [B, N, 2]
        v_i = torch.gather(V, 2, idx_t_2).squeeze(2)  # [B, N, 2]

        t_obs = P.shape[2]
        idx_p = pool_idx.reshape(b, n * m, 1, 1).expand(-1, -1, t_obs, 2)
        p_pool = torch.gather(P, 1, idx_p).reshape(b, n, m, t_obs, 2)
        v_pool = torch.gather(V, 1, idx_p).reshape(b, n, m, t_obs, 2)

        idx_ti_m = t_last.view(b, n, 1, 1, 1).expand(-1, -1, m, 1, 2)
        p_j = torch.gather(p_pool, 3, idx_ti_m).squeeze(3)  # [B, N, M, 2]
        v_j = torch.gather(v_pool, 3, idx_ti_m).squeeze(3)  # [B, N, M, 2]

        dp = torch.einsum("bnji,bnmj->bnmi", R, p_j - p_i.unsqueeze(2))
        dv = torch.einsum("bnji,bnmj->bnmi", R, v_j - v_i.unsqueeze(2))
        dist = torch.sqrt((dp * dp).sum(dim=-1, keepdim=True) + 1.0e-8)
        g_ij = torch.cat((dp, dv, torch.log1p(dist)), dim=-1)  # [B, N, M, 5]

        # Admitted at target i's t_last_i
        idx_ti_gate = t_last.view(b, n, 1, 1).expand(-1, -1, m, 1)
        m_last = torch.gather(m_nb, 3, idx_ti_gate).squeeze(3)
        pav_last = torch.gather(pool_avail, 3, idx_ti_gate).squeeze(3)
        nb_ok = m_last & pav_last & pool_valid  # [B, N, M]

        nb_tok = (self.w_n(nb_h) + self.mlp_g(g_ij) + self.type_emb[2].view(1, 1, 1, d)) * nb_ok.unsqueeze(-1).to(z.dtype)
        F = torch.cat((self_tok, nb_tok), dim=2)
        F_mask = torch.cat((self_mask, nb_ok), dim=2)
        nb_cnt = nb_ok.to(torch.float32).sum(dim=-1)
        return F, F_mask, nb_cnt


class DemoFairDecoder(nn.Module):
    """Unified decoder for R_D0, S_D0, S_D0_wide, S_D1, S_D1_byp, H_D1, S_D1_noaux."""

    def __init__(self, cfg: DemoFairDecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        k = cfg.num_modes
        t_obs = cfg.obs_len
        t_pred = cfg.pred_len

        if cfg.context_mode == "social":
            self.social_ctx = SocialContextBuilder(d_model=d)
        elif cfg.context_mode == "history":
            self.mem_pos_emb = nn.Parameter(torch.empty(1, 1 + t_obs, d))
            nn.init.normal_(self.mem_pos_emb, std=0.02)
        else:
            raise ValueError(f"Unsupported context_mode={cfg.context_mode}")

        # Intent branch
        self.intent_queries = nn.Parameter(torch.empty(1, k, d))
        nn.init.normal_(self.intent_queries, std=0.20)
        self.intent_cross = CrossAttnBlock(
            d, cfg.n_heads, cfg.d_ff_mode, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init
        )
        self.intent_self_layers = nn.ModuleList(
            [
                SelfAttnBlock(
                    d, cfg.n_heads, cfg.d_ff_mode, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init
                )
                for _ in range(cfg.n_mode_sa_layers)
            ]
        )

        # Intent trajectory head (main head for D0 arms; auxiliary head / residual base for D1 arms)
        self.head_m = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, t_pred * 2),
        )

        # Confidence head always reads detached Q_m (aligned cleanly across D0 & D1)
        self.conf_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

        if not cfg.has_state_branch:
            return

        # State branch (DeMo-style time queries)
        tau = torch.arange(1, t_pred + 1, dtype=torch.float32).unsqueeze(-1) / float(t_pred)
        self.register_buffer("tau", tau)
        self.ts_init_mlp = nn.Sequential(
            nn.Linear(1, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        if cfg.context_mode == "history":
            self.hist_pos_emb = nn.Parameter(torch.empty(1, t_obs, d))
            nn.init.normal_(self.hist_pos_emb, std=0.02)

        self.state_cross = CrossAttnBlock(
            d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init
        )
        self.state_self_layers = nn.ModuleList(
            [
                SelfAttnBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init)
                for _ in range(cfg.n_state_sa_layers)
            ]
        )
        self.head_ts = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 2),
        )

        # Coupling: 64-dim, NO bottleneck, re-reads context via CrossAttn
        self.couple_layers = nn.ModuleList(
            [
                CouplingDeMoBlock(
                    d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout, layerscale_init=cfg.layerscale_init
                )
                for _ in range(cfg.n_couple_layers)
            ]
        )

        if cfg.use_bypass:
            res_out = nn.Linear(d, 2)
            nn.init.normal_(res_out.weight, std=0.01)
            nn.init.zeros_(res_out.bias)
            self.head_res = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                res_out,
            )
            self.gamma_res = nn.Parameter(torch.full((2,), float(cfg.layerscale_init)))
        else:
            self.head_main = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 2),
            )

    def forward(
        self,
        E: Tensor,
        h_seq: Tensor,
        z: Tensor,
        avail_mask: Tensor,
        p_ref: Tensor,
        R: Tensor,
        ctx_social: Tensor | None = None,
        ctx_social_mask: Tensor | None = None,
        *,
        state_ablation: str | None = None,
        return_queries: bool = False,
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
                "res_rms_ratio": None,
            }

        if self.cfg.context_mode == "social":
            assert ctx_social is not None and ctx_social_mask is not None
            ctx_m, ctx_m_mask = ctx_social, ctx_social_mask
        else:
            mem = torch.cat((z.unsqueeze(1), h_seq), dim=1) + self.mem_pos_emb
            ones_z = torch.ones((m, 1), dtype=torch.bool, device=E.device)
            mem_mask = torch.cat((ones_z, avail_mask), dim=1)
            ctx_m, ctx_m_mask = mem, mem_mask

        # Intent branch
        q_int = self.intent_queries.expand(m, -1, -1) + E.unsqueeze(1)
        q_m = self.intent_cross(q_int, ctx_m, kv_mask=ctx_m_mask)
        for layer in self.intent_self_layers:
            q_m = layer(q_m)
        if return_queries:
            q_m.retain_grad()

        y_m_local = self.head_m(q_m).reshape(m, self.cfg.num_modes, self.cfg.pred_len, 2)
        logits = self.conf_head(q_m.detach()).squeeze(-1)

        if not self.cfg.has_state_branch:
            y_world = p_ref[:, None, None, :] + torch.einsum("mij,mktj->mkti", R, y_m_local)
            out: dict[str, Tensor | None] = {
                "Y_world": y_world,
                "Y_local": y_m_local,
                "logits": logits,
                "Y_ts_local": None,
                "Y_m_local": None,
                "res_rms_ratio": None,
            }
            if return_queries:
                out["Q_m"] = q_m
            return out

        if self.cfg.context_mode == "social":
            ctx_s, ctx_s_mask = ctx_social, ctx_social_mask
            ctx_c, ctx_c_mask = ctx_social, ctx_social_mask
        else:
            ctx_s = (h_seq + self.hist_pos_emb) * avail_mask.unsqueeze(-1).to(h_seq.dtype)
            ctx_s_mask = avail_mask
            ctx_c, ctx_c_mask = mem, mem_mask

        # State branch
        q_s = self.ts_init_mlp(self.tau).unsqueeze(0).expand(m, -1, -1)
        q_s = self.state_cross(q_s, ctx_s, kv_mask=ctx_s_mask)
        for layer in self.state_self_layers:
            q_s = layer(q_s)
        y_ts_local = self.head_ts(q_s)  # [M, T_pred, 2]

        if state_ablation == "time_mean":
            q_s = q_s.mean(dim=1, keepdim=True).expand_as(q_s)
        elif state_ablation == "shuffle_batch" and m > 1:
            q_s = torch.roll(q_s, shifts=1, dims=0)

        if return_queries:
            q_s.retain_grad()

        # Coupling: Q_h = Q_m + Q_s, no bottleneck, re-reads context
        q_h = q_m.unsqueeze(2) + q_s.unsqueeze(1)  # [M, K, T_pred, D]
        for layer in self.couple_layers:
            q_h = layer(q_h, ctx_c, ctx_c_mask)

        res_rms_ratio = None
        if self.cfg.use_bypass:
            raw_res = self.gamma_res * self.head_res(q_h)
            y_local = y_m_local + raw_res
            res_rms = torch.sqrt((raw_res.detach() ** 2).mean() + 1.0e-12)
            traj_rms = torch.sqrt((y_local.detach() ** 2).mean() + 1.0e-12)
            res_rms_ratio = res_rms / traj_rms
        else:
            y_local = self.head_main(q_h)

        y_world = p_ref[:, None, None, :] + torch.einsum("mij,mktj->mkti", R, y_local)
        out = {
            "Y_world": y_world,
            "Y_local": y_local,
            "logits": logits,
            "Y_ts_local": y_ts_local,
            "Y_m_local": y_m_local,
            "res_rms_ratio": res_rms_ratio,
        }
        if return_queries:
            out["Q_m"] = q_m
            out["Q_s"] = q_s
        return out


class TrajectoryDemoFairModel(nn.Module):
    """EncoderV22Spec (A0) + ARTNonARDecoder or DemoFairDecoder."""

    def __init__(self, encoder: nn.Module, dec_cfg: DemoFairDecoderConfig) -> None:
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
            self.decoder = DemoFairDecoder(dec_cfg)

    def forward(
        self,
        P: Tensor,
        avail_mask: Tensor,
        agent_mask: Tensor,
        p_cur: float | None = None,
        target_mask: Tensor | None = None,
        *,
        state_ablation: str | None = None,
        return_queries: bool = False,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        E, (p_ref, R), aux = self.encoder(P, avail_mask, agent_mask, p_cur=p_cur)
        b, n, _ = E.shape
        k, t_pred = self.dec_cfg.num_modes, self.dec_cfg.pred_len

        if self.dec_cfg.variant == "ART":
            if target_mask is None:
                Y_world, logits, Y_local = self.decoder(E, (p_ref, R))
                aux["dec_tgt"] = None
                aux["Y_local"] = Y_local
                aux["nb_tok_cnt"] = None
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
                    "res_rms_ratio": None,
                }
                aux["nb_tok_cnt"] = E.new_zeros((0,))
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
                "res_rms_ratio": None,
            }
            aux["nb_tok_cnt"] = None
            return Y_world, logits, aux

        # Build social context if required
        if self.dec_cfg.context_mode == "social":
            ctx_full, ctx_mask_full, nb_cnt_full = self.decoder.social_ctx(aux)
        else:
            ctx_full = ctx_mask_full = nb_cnt_full = None

        h_seq = aux["h_seq"]
        z = aux["z"]
        if target_mask is None:
            m_tot = b * n
            out = self.decoder(
                E.reshape(m_tot, -1),
                h_seq.reshape(m_tot, self.dec_cfg.obs_len, -1),
                z.reshape(m_tot, -1),
                avail_mask.reshape(m_tot, self.dec_cfg.obs_len),
                p_ref.reshape(m_tot, 2),
                R.reshape(m_tot, 2, 2),
                ctx_social=ctx_full.reshape(m_tot, ctx_full.shape[2], -1) if ctx_full is not None else None,
                ctx_social_mask=ctx_mask_full.reshape(m_tot, -1) if ctx_mask_full is not None else None,
                state_ablation=state_ablation,
                return_queries=return_queries,
            )
            Y_world = out["Y_world"].reshape(b, n, k, t_pred, 2)
            logits = out["logits"].reshape(b, n, k)
            aux["Y_local"] = out["Y_local"].reshape(b, n, k, t_pred, 2)
            aux["dec_tgt"] = out if return_queries else None
            aux["nb_tok_cnt"] = nb_cnt_full.reshape(-1) if nb_cnt_full is not None else None
            return Y_world, logits, aux

        E_t = E[target_mask]
        h_t = h_seq[target_mask]
        z_t = z[target_mask]
        av_t = avail_mask[target_mask]
        p_t = p_ref[target_mask]
        R_t = R[target_mask]
        ctx_t = ctx_full[target_mask] if ctx_full is not None else None
        ctx_m_t = ctx_mask_full[target_mask] if ctx_mask_full is not None else None
        nb_cnt_t = nb_cnt_full[target_mask] if nb_cnt_full is not None else None

        out = self.decoder(
            E_t,
            h_t,
            z_t,
            av_t,
            p_t,
            R_t,
            ctx_social=ctx_t,
            ctx_social_mask=ctx_m_t,
            state_ablation=state_ablation,
            return_queries=return_queries,
        )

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
            "res_rms_ratio": out.get("res_rms_ratio"),
            "Q_m": out.get("Q_m"),
            "Q_s": out.get("Q_s"),
        }
        aux["nb_tok_cnt"] = nb_cnt_t
        return Y_world, logits, aux

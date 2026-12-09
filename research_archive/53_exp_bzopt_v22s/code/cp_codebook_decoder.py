"""PA-CPCB decoder: SIMPL-style Bezier control-point head with
mean / dispersion / codebook decomposition (I-A) + pedestrian hodograph losses (I-B).

Drop-in replacement for ARTNonARDecoder:
    forward(E, frame_info, v_ref) -> (Y_world, logits, Y_local, extra)
E: [B,N,d]; frame_info = (p_ref [B,N,2], R [B,N,2,2] local->world); v_ref: last-step velocity in world
coords, m/frame [B,N,2] (gather aux["V"] at aux["t_last"]).

All numeric constants are listed in CFG_DEFAULT and in the design document (section "参数表").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ----------------------------------------------------------------------------- config


@dataclass(frozen=True)
class CPCBConfig:
    d_model: int = 64
    num_modes: int = 20                 # K
    pred_len: int = 12                  # T (2.5 Hz, 4.8 s)
    dt: float = 0.4                     # s / frame
    output: str = "bezier"              # "bezier" | "direct"            (A6 uses "direct")
    bezier_order: int = 5               # n; P0 anchored at current position, n free control points
    use_pmean: bool = True              # False -> P_mean fixed to constant-velocity prior (A4)
    head: str = "codebook"              # "codebook" (I-A) | "free" (A1/A1B: per-mode MLP, no codebook)
    codebook_mode: str = "regime"       # "regime" (static/moving codebooks mixed by alpha) | "shared"
    sigma_mode: str = "aniso"           # "aniso" | "iso" | "global" | "off"
    sigma_min: float = 0.05             # m
    sigma_init: float = 0.70            # m, initial Laplace scale of the endpoint residual
    gate_v_c: float = 0.10              # m/s, centre of the low-speed gate
    gate_width: float = 0.03            # m/s
    dC_rank: int = 8                    # low-rank residual codebook head
    dC_scale_init: float = 0.10         # learnable scale gamma of Delta C
    dropout: float = 0.1


CFG_DEFAULT = CPCBConfig()

# ----------------------------------------------------------------------------- bases


def _bernstein(n: int, t: np.ndarray) -> np.ndarray:
    i = np.arange(n + 1)
    comb = np.array([math.comb(n, k) for k in i], dtype=np.float64)
    return comb[None] * (1 - t[:, None]) ** (n - i[None]) * t[:, None] ** i[None]  # [len(t), n+1]


def build_bases(cfg: CPCBConfig) -> dict[str, Tensor]:
    """Position basis B [T, m], per-frame velocity basis Dv [T, m], CV-prior coefficients c [m].

    m = number of free control points (P0 = 0 in the local frame is dropped).
    Y_local[t] = sum_c B[t,c] P[c];  v[t] (m/frame, centred at t-0.5) = sum_c Dv[t,c] P[c].
    CV prior: P[c] = coef[c] * v_local reproduces Y[t] = t * v exactly.
    """
    T = cfg.pred_len
    if cfg.output == "bezier":
        n = cfg.bezier_order
        t = np.arange(1, T + 1) / T
        B = _bernstein(n, t)[:, 1:]                                  # [T, n]
        tm = (np.arange(1, T + 1) - 0.5) / T
        Bm = _bernstein(n - 1, tm)                                   # [T, n]  (degree n-1 basis)
        M = np.zeros((n, n + 1))
        M[np.arange(n), np.arange(n)] = -1.0
        M[np.arange(n), np.arange(1, n + 1)] = 1.0                   # P_{i+1} - P_i
        Dv = (n / T) * Bm @ M[:, 1:]                                 # P0 = 0 -> drop its column
        coef = T * np.arange(1, n + 1) / n
    elif cfg.output == "direct":
        B = np.eye(T)
        Dv = np.eye(T) - np.eye(T, k=-1)                             # v_t = Y_t - Y_{t-1}, Y_0 = 0
        coef = np.arange(1, T + 1, dtype=np.float64)
    else:
        raise ValueError(cfg.output)
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    return {"B": f(B), "Dv": f(Dv), "coef": f(coef)}


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


# ----------------------------------------------------------------------------- module


class CPCBDecoder(nn.Module):
    def __init__(self, cfg: CPCBConfig = CFG_DEFAULT) -> None:
        super().__init__()
        self.cfg = cfg
        d, K = cfg.d_model, cfg.num_modes
        bases = build_bases(cfg)
        for k, v in bases.items():
            self.register_buffer(k, v)
        m = self.B.shape[1]
        self.m = m
        self.end_row = m - 1  # Bezier: P_n is the endpoint; direct: last frame

        self.trunk = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d), nn.Dropout(cfg.dropout), nn.Linear(d, d), nn.GELU()
        )
        self.pmean_head = nn.Linear(d, m * 2)
        nn.init.zeros_(self.pmean_head.weight)
        nn.init.zeros_(self.pmean_head.bias)

        if cfg.head == "free":
            # A1/A1B: ART-style head (shared trunk on E + mode embedding, run K times), Bezier output,
            # CV prior, P0 anchored. No P_mean head: P_mean := CV prior (recorded only).
            del self.pmean_head
            self.mode_emb = nn.Parameter(torch.randn(K, d) * 0.05)
            self.free_head = nn.Linear(d, m * 2)
            self.conf_head = nn.Linear(d, 1)
            return

        # ---- I-A heads
        if not cfg.use_pmean:
            del self.pmean_head                                              # A4: P_mean := CV prior
        self.conf_head = nn.Linear(d, K)
        s0 = _inv_softplus(cfg.sigma_init - cfg.sigma_min)
        if cfg.sigma_mode in ("aniso", "iso"):
            self.sigma_head = nn.Linear(d, 2 if cfg.sigma_mode == "aniso" else 1)
            nn.init.zeros_(self.sigma_head.weight)
            nn.init.constant_(self.sigma_head.bias, s0)
        elif cfg.sigma_mode == "global":
            self.sigma_param = nn.Parameter(torch.full((2,), s0))
        nregime = 2 if cfg.codebook_mode == "regime" else 1
        self.codebook = nn.Parameter(torch.randn(nregime, K, m, 2) * 0.5)   # overwritten by init_codebook_
        r = cfg.dC_rank
        self.dC_in = nn.Linear(d + 1, r)
        self.dC_out = nn.Linear(r, K * m * 2)
        nn.init.zeros_(self.dC_out.weight)
        nn.init.zeros_(self.dC_out.bias)
        self.dC_gamma = nn.Parameter(torch.tensor(cfg.dC_scale_init))

    # ---------------------------------------------------------------- helpers
    def gate(self, speed_mps: Tensor) -> Tensor:
        return torch.sigmoid((speed_mps - self.cfg.gate_v_c) / self.cfg.gate_width)

    def _normalize(self, C: Tensor) -> Tensor:
        """Zero-mean over modes; unit RMS of the endpoint row per axis (gauge fix). C [..., K, m, 2]."""
        C = C - C.mean(dim=-3, keepdim=True)
        if self.cfg.sigma_mode != "off":
            rms = C[..., self.end_row, :].pow(2).mean(dim=-2, keepdim=True).sqrt()      # [..., 1, 2]
            C = C / (rms.unsqueeze(-3) + 1e-6)
        return C

    def codebook_eff(self, alpha: Tensor) -> Tensor:
        """Effective normalized codebook per agent: [B,N,K,m,2]."""
        Cn = self._normalize(self.codebook)                                  # [R,K,m,2]
        if self.cfg.codebook_mode == "regime":
            a = alpha[..., None, None, None]
            return a * Cn[1] + (1 - a) * Cn[0]                              # index 0 static, 1 moving
        return Cn[0].expand(*alpha.shape, -1, -1, -1)

    def sigma(self, h: Tensor, alpha: Tensor) -> Tensor:
        cfg = self.cfg
        if cfg.sigma_mode == "off":
            return h.new_ones(*h.shape[:-1], 2)
        if cfg.sigma_mode == "global":
            raw = self.sigma_param.expand(*h.shape[:-1], 2)
        else:
            raw = self.sigma_head(h)
            if cfg.sigma_mode == "iso":
                raw = raw.expand(*raw.shape[:-1], 2)
        s = F.softplus(raw) + cfg.sigma_min                                  # [B,N,2] (par, perp)
        s_bar = s.mean(dim=-1, keepdim=True)
        a = alpha.unsqueeze(-1)
        return a * s + (1 - a) * s_bar                                       # low-speed -> isotropic

    # ---------------------------------------------------------------- forward
    def forward(self, E: Tensor, frame_info: tuple[Tensor, Tensor], v_ref: Tensor):
        cfg = self.cfg
        p_ref, R = frame_info
        v_loc = torch.einsum("bnji,bnj->bni", R, v_ref)                      # world -> local
        speed = v_ref.norm(dim=-1) / cfg.dt                                  # m/s
        alpha = self.gate(speed)
        prior = self.coef.view(1, 1, -1, 1) * v_loc.unsqueeze(-2)            # [B,N,m,2] CV prior

        if cfg.head == "free":
            P_mean = prior
            hk = self.trunk(E.unsqueeze(2) + self.mode_emb.view(1, 1, cfg.num_modes, -1))
            P_k = P_mean.unsqueeze(2) + self.free_head(hk).view(*E.shape[:2], cfg.num_modes, self.m, 2)
            logits = self.conf_head(hk).squeeze(-1)
            sig = None
        else:
            h = self.trunk(E)                                                # once per agent (not K times)
            P_mean = prior + self.pmean_head(h).view(*E.shape[:2], self.m, 2) if cfg.use_pmean else prior
            sig = self.sigma(h, alpha)                                       # [B,N,2]
            ratio = torch.log(sig[..., :1] / sig[..., 1:]).detach()         # aspect ratio feeds Delta C
            dC = self.dC_out(torch.tanh(self.dC_in(torch.cat([h, ratio], -1))))
            dC = dC.view(*E.shape[:2], cfg.num_modes, self.m, 2)
            dC = self.dC_gamma * (dC - dC.mean(dim=2, keepdim=True))         # zero-mean over modes
            C = self.codebook_eff(alpha)
            P_k = P_mean.unsqueeze(2) + sig[:, :, None, None, :] * (C + dC)
            logits = self.conf_head(h)

        Y_local = torch.einsum("tc,bnkcd->bnktd", self.B, P_k)
        Y_world = p_ref[:, :, None, None, :] + torch.einsum("bnij,bnktj->bnkti", R, Y_local)
        if cfg.sigma_mode == "off":
            sig = None                                                       # A9: no dispersion head
        extra = {"P_k": P_k, "P_mean": P_mean, "prior": prior, "sigma": sig, "alpha": alpha, "speed": speed}
        return Y_world, logits, Y_local, extra

    # ---------------------------------------------------------------- codebook init (train fold only)
    @torch.no_grad()
    def init_codebook_(self, gt_local: Tensor, v_loc: Tensor, speed_mps: Tensor, seed: int = 0) -> dict:
        """k-means init from TRAIN-fold targets. gt_local [M,T,2] (local frame, origin p_ref),
        v_loc [M,2] (local, m/frame), speed_mps [M]. Returns init diagnostics."""
        if self.cfg.head == "free":
            return {}
        B = self.B.cpu().double().numpy()
        Y = gt_local.cpu().double().numpy()
        P = np.einsum("ct,mtd->mcd", np.linalg.pinv(B), Y)                   # LS control points [M,m,2]
        prior = self.coef.cpu().double().numpy()[None, :, None] * v_loc.cpu().double().numpy()[:, None, :]
        res = P - prior
        end = res[:, self.end_row]
        sp = speed_mps.cpu().numpy()
        out = {}
        groups = [sp < self.cfg.gate_v_c, sp >= self.cfg.gate_v_c] if self.cfg.codebook_mode == "regime" \
            else [np.ones_like(sp, dtype=bool)]
        for g, mask in enumerate(groups):
            r = res[mask]
            if self.cfg.sigma_mode != "off":
                scale = 1.4826 * np.median(np.abs(end[mask] - np.median(end[mask], 0)), 0) + 1e-3  # per-axis MAD
                r = r / scale[None, None, :]
            cents = _kmeans(r.reshape(len(r), -1), self.cfg.num_modes, seed=seed + g)
            self.codebook.data[g] = torch.tensor(cents.reshape(-1, self.m, 2), dtype=torch.float32)
            out[f"group{g}_n"] = int(mask.sum())
        return out


def _kmeans(X: np.ndarray, K: int, seed: int = 0, iters: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, K):                                                   # k-means++
        d2 = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), 1)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    C = np.array(C)
    for _ in range(iters):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        for k in range(K):
            if (lab == k).any():
                C[k] = X[lab == k].mean(0)
    return C


# ----------------------------------------------------------------------------- I-B losses


def ib_losses(dec: CPCBDecoder, extra: dict, aux: dict, gt_future: Tensor, target_mask: Tensor, *,
              lam_vel: float = 0.5, lam_dir: float = 0.1, lam_cal: float = 0.1,
              v_dir_min: float = 0.05, smooth_l1_beta: float = 0.5,
              use_vel: bool = True, use_dir: bool = True, use_cal: bool = True) -> tuple[Tensor, dict]:
    """Added on top of decoder_v2b_loss (unchanged). Winner = ADE argmin, identical to L_v2b."""
    P_k = extra["P_k"][target_mask]                                           # [M,K,m,2]
    zero = P_k.sum() * 0.0
    if P_k.shape[0] == 0:
        return zero, {}
    p_ref, R = aux["p_ref"][target_mask], aux["R"][target_mask]
    gt = torch.einsum("mji,mtj->mti", R, gt_future[target_mask] - p_ref.unsqueeze(1))   # [M,T,2]
    Y = torch.einsum("tc,mkcd->mktd", dec.B, P_k)
    best = torch.sqrt(((Y - gt.unsqueeze(1)) ** 2).sum(-1) + 1e-8).mean(-1).detach().argmin(-1)
    rows = torch.arange(P_k.shape[0], device=P_k.device)
    v_pred = torch.einsum("tc,mcd->mtd", dec.Dv, P_k[rows, best])           # m/frame
    v_gt = torch.diff(F.pad(gt, (0, 0, 1, 0)), dim=1)                        # Y_0 = 0 (origin p_ref)
    logs, total = {}, zero
    if use_vel and lam_vel > 0:
        l_vel = F.smooth_l1_loss(v_pred, v_gt, beta=smooth_l1_beta, reduction="none").sum((-2, -1)).mean()
        total = total + lam_vel * l_vel; logs["vel"] = float(l_vel.detach())
    if use_dir and lam_dir > 0:
        valid = v_gt.norm(dim=-1) >= v_dir_min
        cos = F.cosine_similarity(v_pred, v_gt, dim=-1, eps=1e-6)
        l_dir = ((1 - cos) / 2)[valid].mean() if valid.any() else zero
        total = total + lam_dir * l_dir; logs["dir"] = float(l_dir.detach())
    sig = extra.get("sigma")
    if use_cal and lam_cal > 0 and sig is not None and dec.cfg.sigma_mode != "off":
        s = sig[target_mask]                                                  # [M,2]
        e = gt[:, -1] - extra["P_mean"][target_mask][:, dec.end_row]          # endpoint residual (local)
        l_cal = (e.abs() / s + torch.log(s)).sum(-1).mean()                   # Laplace NLL per axis
        total = total + lam_cal * l_cal; logs["cal"] = float(l_cal.detach())
    logs["ib_total"] = float(total.detach())
    return total, logs


# ----------------------------------------------------------------------------- arms


ARMS: dict[str, dict] = {
    # name: (decoder cfg overrides, ib switches)
    "A0_R_ART": {"decoder": "art"},
    "A1_free": {"cfg": dict(head="free"), "ib": dict(use_vel=False, use_dir=False, use_cal=False)},
    "A1B_free_IB": {"cfg": dict(head="free"), "ib": dict(use_cal=False)},
    "A2_full": {"cfg": dict(), "ib": dict()},
    "A2S_shared_cb": {"cfg": dict(codebook_mode="shared"), "ib": dict()},
    "A3_sigma_global": {"cfg": dict(sigma_mode="global"), "ib": dict()},
    "A4_no_pmean": {"cfg": dict(use_pmean=False), "ib": dict()},
    "A5_sigma_iso": {"cfg": dict(sigma_mode="iso"), "ib": dict()},
    "A6_direct": {"cfg": dict(output="direct"), "ib": dict()},
    "A7_no_cal": {"cfg": dict(), "ib": dict(use_cal=False)},
    "A9_sigma_off": {"cfg": dict(sigma_mode="off"), "ib": dict(use_cal=False)},
}
STAGE1 = ["A0_R_ART", "A1B_free_IB", "A2_full", "A2S_shared_cb", "A9_sigma_off"]
STAGE2 = ["A1_free", "A3_sigma_global", "A4_no_pmean", "A5_sigma_iso", "A6_direct", "A7_no_cal"]


def make_decoder(arm: str, **base) -> CPCBDecoder:
    spec = ARMS[arm]
    if spec.get("decoder") == "art":
        raise ValueError("A0 uses the existing ARTNonARDecoder")
    return CPCBDecoder(replace(CFG_DEFAULT, **{**base, **spec["cfg"]}))


def v_ref_from_aux(aux: dict) -> Tensor:
    """Last-step world velocity (m/frame) at t_last, same definition as encoder_v22s.compute_local_frames."""
    V, t_last = aux["V"], aux["t_last"]
    b, n = t_last.shape
    return torch.gather(V, 2, t_last.view(b, n, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)

"""EXP-BZ-NOISE training utilities: observation-noise injection, BIWI re-weighting sampler,
manipulation-check statistics, per-window speed groups, and the arm registry.

All constants used by the pre-registered checks live here (see design doc §6 / §9).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

# ----------------------------------------------------------------------------- constants
DT = 0.4                    # s / frame
NOISE_P = 0.5               # probability that a training scene gets observation noise
SIGMA_N1 = 0.010            # m, matched to training-split BIWI files (sigma_hat 0.80-1.10 cm)
SIGMA_N2 = 0.020            # m, 2x dose
BIWI_SHARE = 0.15           # target share of BIWI scenes per epoch for *_W15 arms
V_STATIC = 0.10             # m/s, static group (last-step speed)
V_MOVING = 0.50             # m/s, moving group
NOISE_SEED_OFFSET = 7919    # separate generator: the SE(2) augmentation stream is identical across arms
BIWI_PREFIX = "biwi"        # recording-name prefix of BIWI files (biwi_eth*, biwi_hotel*)


# ----------------------------------------------------------------------------- noise injection
def add_obs_noise(past: Tensor, avail_mask: Tensor, agent_mask: Tensor, sigma: float, p: float,
                  gen: torch.Generator) -> tuple[Tensor, Tensor]:
    """Per-SCENE Bernoulli(p) selection; i.i.d. N(0, sigma^2) per axis on every available observed
    position of every real agent in a selected scene. Futures are NOT touched (the caller passes only
    `past`). Call AFTER augment_scene_se2, BEFORE the model. Training only; never at val/test.
    past [B,N,T,2]; avail_mask [B,N,T] bool; agent_mask [B,N] bool. Returns (noisy past, sel [B])."""
    b = past.shape[0]
    if sigma <= 0.0 or p <= 0.0:
        return past, torch.zeros(b, dtype=torch.bool, device=past.device)
    sel = torch.rand(b, generator=gen, device=past.device) < p
    eps = torch.randn(past.shape, generator=gen, device=past.device, dtype=past.dtype) * sigma
    m = sel.view(b, 1, 1) & avail_mask & agent_mask.unsqueeze(-1)
    return past + eps * m.unsqueeze(-1).to(past.dtype), sel


@torch.no_grad()
def static_acc_rms(past: Tensor, avail_mask: Tensor, agent_mask: Tensor, scene_sel: Tensor | None = None,
                   v_static: float = V_STATIC, clean_past: Tensor | None = None) -> float:
    """RMS (m) of the 2-D second difference over observed frames, for fully observed real agents whose
    mean observed speed < v_static. scene_sel restricts to selected scenes. Used by MC-N1.
    Pass clean_past (the input before noise) so the static set is chosen on clean speeds; choosing it on
    noisy speeds drops the noisiest agents and biases the RMS low (2 cm: 5.8 vs 7.0 cm expected)."""
    full = avail_mask.all(-1) & agent_mask
    if scene_sel is not None:
        full = full & scene_sel.view(-1, 1)
    d = past.diff(dim=2)
    a = d.diff(dim=2)
    ref = past if clean_past is None else clean_past
    sp = ref.diff(dim=2).norm(dim=-1).mean(-1) / DT
    m = full & (sp < v_static)
    if not m.any():
        return float("nan")
    return float(a[m].pow(2).sum(-1).mean().sqrt())


def expected_static_rms(base_rms: float, sigma: float) -> float:
    """Second difference of i.i.d. 2-D noise has E|a|^2 = 12 sigma^2 (per axis var 6 sigma^2)."""
    return math.sqrt(base_rms ** 2 + 12.0 * sigma ** 2)


# ----------------------------------------------------------------------------- BIWI re-weighting
def is_biwi_scene(scenes: list[dict]) -> np.ndarray:
    return np.array([str(s["recording"]).startswith(BIWI_PREFIX) for s in scenes], dtype=bool)


class ReweightedSceneBatchSampler:
    """Drop-in for SceneBatchSampler(shuffle=True): each epoch draws len(sizes) scene indices, a share
    `share` of them from BIWI scenes (with replacement) and the rest from non-BIWI scenes (without
    replacement), then buckets by agent count exactly as SceneBatchSampler does. Steps per epoch are
    unchanged. If the natural BIWI share already >= share, it falls back to the plain permutation."""

    def __init__(self, sizes, is_biwi: np.ndarray, share: float, batch_size: int, seed: int,
                 bucket_jitter: int = 2) -> None:
        self.sizes = np.asarray(list(sizes), dtype=np.int64)
        self.is_biwi = np.asarray(is_biwi, dtype=bool)
        self.share = float(share)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.bucket_jitter = int(bucket_jitter)
        self.epoch = 0
        self.last_share = float("nan")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _epoch_indices(self, rng: np.random.Generator) -> np.ndarray:
        n = len(self.sizes)
        bi, ui = np.flatnonzero(self.is_biwi), np.flatnonzero(~self.is_biwi)
        if len(bi) == 0 or self.is_biwi.mean() >= self.share:
            return rng.permutation(n)
        nb = int(round(self.share * n))
        return np.concatenate([rng.choice(bi, nb, replace=True), rng.choice(ui, n - nb, replace=False)])

    def _build_batches(self) -> list[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch * 1009 + 17)
        idx = self._epoch_indices(rng)
        self.last_share = float(self.is_biwi[idx].mean())
        keys = self.sizes[idx].astype(np.float64) + rng.uniform(-self.bucket_jitter, self.bucket_jitter + 1e-6,
                                                                size=len(idx))
        order = idx[np.argsort(keys, kind="mergesort")]
        batches = [order[i:i + self.batch_size].tolist() for i in range(0, len(order), self.batch_size)]
        perm = rng.permutation(len(batches))
        return [batches[i] for i in perm]

    def __iter__(self):
        return iter(self._build_batches())

    def __len__(self) -> int:
        return math.ceil(len(self.sizes) / self.batch_size)


# ----------------------------------------------------------------------------- evaluation groups
def speed_group(v_last_world: np.ndarray) -> np.ndarray:
    """0 static (<0.10 m/s), 1 slow (0.10-0.50), 2 moving (>=0.50); last-step speed of the CLEAN input."""
    sp = np.linalg.norm(v_last_world, axis=-1) / DT
    return np.where(sp < V_STATIC, 0, np.where(sp < V_MOVING, 1, 2)).astype(np.int8)


# ----------------------------------------------------------------------------- arm registry
#   dec: "art" (Phase 48 ARTNonARDecoder) | "bz" (bezier_decoder_v3)
#   cfg: BZ3Config overrides; sigma: observation noise (m); share: BIWI share; ib: I-B losses on/off
ARMS: dict[str, dict] = {
    # Stage N: noise augmentation x decoder (core)
    "A0":       dict(dec="art"),
    "A0_N1":    dict(dec="art", sigma=SIGMA_N1),
    "A0_N2":    dict(dec="art", sigma=SIGMA_N2),
    "C0":       dict(dec="bz", cfg=dict()),
    "C0_N1":    dict(dec="bz", cfg=dict(), sigma=SIGMA_N1),
    "C3":       dict(dec="bz", cfg=dict(prior="gate")),
    "C3_N1":    dict(dec="bz", cfg=dict(prior="gate"), sigma=SIGMA_N1),
    "C3_N2":    dict(dec="bz", cfg=dict(prior="gate"), sigma=SIGMA_N2),
    # Stage R: real noise (BIWI re-weighting) and a feature-only gate (exploratory)
    "A0_W15":   dict(dec="art", share=BIWI_SHARE),
    "C3_W15":   dict(dec="bz", cfg=dict(prior="gate"), share=BIWI_SHARE),
    "C3phi":    dict(dec="bz", cfg=dict(prior="gate", gate_input="phi")),
    "C3phi_N1": dict(dec="bz", cfg=dict(prior="gate", gate_input="phi"), sigma=SIGMA_N1),
    # Stage D: why is the prior-free Bezier head worse than ART on univ / eth? (diagnostic)
    "C1":       dict(dec="bz", cfg=dict(prior="none")),
    "C1_inc":   dict(dec="bz", cfg=dict(prior="none", cp_param="inc")),
    "C1_noIB":  dict(dec="bz", cfg=dict(prior="none"), ib=False),
}
STAGE_N = ["A0", "A0_N1", "A0_N2", "C0", "C0_N1", "C3", "C3_N1", "C3_N2"]
STAGE_R = ["A0_W15", "C3_W15", "C3phi", "C3phi_N1"]
STAGE_D = ["C1", "C1_inc", "C1_noIB"]
SEEDS = (42, 43, 44, 45, 46)
FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
IB_ON = dict(lam_vel=0.5, lam_dir=0.1, use_cal=False)       # == Phase 52 A1B / Phase 53
IB_OFF = dict(lam_vel=0.0, lam_dir=0.0, use_vel=False, use_dir=False, use_cal=False)


def arm_spec(arm: str) -> dict:
    s = dict(ARMS[arm])
    s.setdefault("cfg", {})
    s.setdefault("sigma", 0.0)
    s.setdefault("share", 0.0)
    s.setdefault("ib", True)
    s["ib_kw"] = IB_ON if (s["dec"] == "bz" and s["ib"]) else IB_OFF
    return s

"""EXP-BZ-SEL training utilities: arm registry, noise routing (full vs prior-path only), model wrappers,
test-time noise evaluation. Reuses bzn_train_utils (Phase 54) for noise injection and MC statistics."""
from __future__ import annotations

import hashlib

import torch
import torch.nn as nn
from torch import Tensor

import bezier_decoder_v4 as V4
import bzn_train_utils as U   # add_obs_noise, static_acc_rms, NOISE_P, NOISE_SEED_OFFSET, SIGMA_N2, ...

SIGMA_N2 = U.SIGMA_N2          # 0.020 m
SIGMA_N3 = 0.030               # m, dose check for the phi6 gate
TEST_SIGMAS = (0.010, 0.020)   # test-time robustness evaluation (E-stage), clean model, noisy test input
TEST_NOISE_SEED = 20261210     # identical noisy test inputs across arms (paired)
INIT2 = 2.0                    # C1_init2: free_head init x2 (matches measured C1_inc / C1 init RMS ratio 2.02)
SEEDS = (42, 43, 44, 45, 46)
FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")

PHI6 = dict(prior="gate", gate_input="phi", gate_feat="phi6")
PHI5 = dict(prior="gate", gate_input="phi")

#   dec: "bz" (bezier_decoder_v4) | "art" (ARTNonARDecoder) | "art_prior" (V4.ARTWithPrior)
#   cfg: BZ4Config overrides; prior: for art_prior; sigma: training noise (m); path: "full" | "prior"
ARMS: dict[str, dict] = {
    # Stage S: selective gate and noise path
    "C3phi":          dict(dec="bz", cfg=PHI5),
    "C3phi_N2":       dict(dec="bz", cfg=PHI5, sigma=SIGMA_N2),
    "C3phi6":         dict(dec="bz", cfg=PHI6),
    "C3phi6_N2":      dict(dec="bz", cfg=PHI6, sigma=SIGMA_N2),
    "C3phi6_N2p":     dict(dec="bz", cfg=PHI6, sigma=SIGMA_N2, path="prior"),
    "C3phi6_N3":      dict(dec="bz", cfg=PHI6, sigma=SIGMA_N3),
    # Stage I: increment control points with the gate; init-scale diagnostic
    "C3phi_inc":      dict(dec="bz", cfg=dict(PHI5, cp_param="inc")),
    "C3phi6_inc_N2":  dict(dec="bz", cfg=dict(PHI6, cp_param="inc"), sigma=SIGMA_N2),
    "C3phi6_inc_N2p": dict(dec="bz", cfg=dict(PHI6, cp_param="inc"), sigma=SIGMA_N2, path="prior"),
    "C1_inc":         dict(dec="bz", cfg=dict(prior="none", cp_param="inc")),
    "C1_init2":       dict(dec="bz", cfg=dict(prior="none", init_scale=INIT2)),
    # Stage A: is the gated prior Bezier-specific? (ART + the same prior)
    "A0":             dict(dec="art"),
    "A0_N2":          dict(dec="art", sigma=SIGMA_N2),
    "A0_last":        dict(dec="art_prior", prior="last"),
    "A0_phi6_N2":     dict(dec="art_prior", prior="phi6", sigma=SIGMA_N2),
}
STAGE_S = ["C3phi", "C3phi_N2", "C3phi6", "C3phi6_N2", "C3phi6_N2p", "C3phi6_N3"]
STAGE_I = ["C3phi_inc", "C3phi6_inc_N2", "C3phi6_inc_N2p", "C1_inc", "C1_init2"]
STAGE_A = ["A0", "A0_N2", "A0_last", "A0_phi6_N2"]
IB_ON = U.IB_ON                # Bezier arms only (as in Phase 52-54)


def arm_spec(arm: str) -> dict:
    s = dict(ARMS[arm])
    s.setdefault("cfg", {})
    s.setdefault("sigma", 0.0)
    s.setdefault("path", "full")
    s.setdefault("prior", None)
    s["ib_kw"] = IB_ON if s["dec"] == "bz" else None
    return s


# ----------------------------------------------------------------------------- noise routing
def route_noise(past: Tensor, avail_mask: Tensor, agent_mask: Tensor, spec: dict, gen: torch.Generator):
    """Returns (past_enc, past_prior, sel). path="full": both noisy; "prior": encoder clean, prior noisy.
    Call after augment_scene_se2 (training only)."""
    noisy, sel = U.add_obs_noise(past, avail_mask, agent_mask, spec["sigma"], U.NOISE_P, gen)
    if spec["path"] == "prior":
        return past, noisy, sel
    return noisy, noisy, sel


def tensor_hash(x: Tensor) -> str:
    return hashlib.sha256(x.detach().float().cpu().numpy().tobytes()).hexdigest()


# ----------------------------------------------------------------------------- model wrappers
class TrajectoryKinModel(nn.Module):
    """Encoder + a decoder that takes (E, frame_info, v_bank, kin_extra). For "art" arms use the
    Phase 52 TrajectoryDemoFairModel unchanged; this wrapper serves "bz" and "art_prior"."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.encoder, self.decoder = encoder, decoder

    def forward(self, past: Tensor, avail_mask: Tensor, agent_mask: Tensor, *, past_prior: Tensor | None = None,
                p_cur: float = 0.9, target_mask: Tensor | None = None):
        E, frame_info, aux = self.encoder(past, avail_mask, agent_mask, p_cur=p_cur)
        P = aux["P"] if past_prior is None else past_prior
        vb = V4.velocity_bank_auto(P, avail_mask, aux["t_last"])
        kx = V4.rel_second_diff(P, avail_mask)
        Y_world, logits, Y_local, extra = self.decoder(E, frame_info, vb, kx)
        aux["Y_local"], aux["dec_extra"] = Y_local, extra
        return Y_world, logits, aux


# ----------------------------------------------------------------------------- E-stage: test-time noise
def noisy_test_batch(past: Tensor, avail_mask: Tensor, agent_mask: Tensor, sigma: float, gen: torch.Generator) -> Tensor:
    """Every scene, every observed position: + N(0, sigma^2). gen is seeded once per (fold, sigma) with
    TEST_NOISE_SEED and the loader is unshuffled, so all arms see the same noisy inputs."""
    eps = torch.randn(past.shape, generator=gen, device=past.device, dtype=past.dtype) * sigma
    m = (avail_mask & agent_mask.unsqueeze(-1)).unsqueeze(-1).to(past.dtype)
    return past + eps * m

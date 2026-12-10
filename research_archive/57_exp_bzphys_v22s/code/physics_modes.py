"""EXP-BZ-PHYS (Phase 57) core module: physics hypothesis modes inside the K-mode set.

    K = K_learned + K_phys = 20
    learned modes : any base decoder (ARTNonARDecoder, or BezierFreeDecoderV4 with prior="none"),
                    built with num_modes = K_learned
    physics modes : exact kinematic extrapolations from the observed past, no residual, no parameters
                      zero  : Y_t = p_last                         (standing still)
                      last  : Y_t = p_last + t * (p_7 - p_6)       (constant velocity, last step)
                      mean4 : Y_t = p_last + t * (p_7 - p_3) / 4   (constant velocity, 4-step mean)
                    t = 1..12 frames; velocities in m/frame from bezier_decoder_v4 velocity bank order
                    (VEL_NAMES = zero, last, mean2, mean4, ls8)
    logits        : learned modes keep their own conf_head; physics modes get Linear(d_model, K_phys)
                    on E (zero-initialised), so the confidence head can rank them (Top-1, Brier).

Training is unchanged: decoder_v2b_loss picks the ADE winner over all K modes. A window won by a
physics mode gives no regression gradient to the learned modes (physics modes have no parameters),
and the I-B losses of the Bezier base are masked on such windows (learned_win_mask).

Also here: TrajectoryKinModelV5, the minimal-path wrapper for O5 (velocity bank with a device
buffer and no host sync; second differences only when the decoder needs them).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

import bezier_decoder_v4 as V4
import bzsel_train_utils as S
from bezier_decoder_v2 import VEL_NAMES

PHYS_NAMES = ("zero", "last", "mean4")
PRED_LEN = 12


def physics_local(v_bank_world: Tensor, R: Tensor, names: tuple[str, ...], pred_len: int = PRED_LEN) -> Tensor:
    """[B,N,P,T,2] local-frame physics trajectories. v_bank_world [B,N,5,2] (m/frame), R [B,N,2,2]
    with world = R @ local (encoder_v22s convention), so local = R^T world."""
    idx = torch.tensor([VEL_NAMES.index(n) for n in names], device=v_bank_world.device)
    v_sel = v_bank_world.index_select(-2, idx)                                   # [B,N,P,2] world
    v_loc = torch.einsum("bnji,bnpj->bnpi", R, v_sel)                           # world -> local
    t = torch.arange(1, pred_len + 1, device=v_bank_world.device, dtype=v_bank_world.dtype)
    return t.view(1, 1, 1, pred_len, 1) * v_loc.unsqueeze(-2)


class PhysicsModeDecoder(nn.Module):
    """Wraps a learned K_learned-mode decoder and appends exact physics modes.

    forward(E, frame_info, v_bank, kin_extra=None) -> (Y_world, logits, Y_local, extra), K = K_learned + K_phys.
    The physics block is always the LAST K_phys entries along the mode axis.
    """

    def __init__(self, base: nn.Module, phys: tuple[str, ...] = ("zero", "last"), d_model: int = 64,
                 pred_len: int = PRED_LEN) -> None:
        super().__init__()
        assert all(p in PHYS_NAMES for p in phys) and len(set(phys)) == len(phys)
        self.base = base
        self.phys = tuple(phys)
        self.n_phys = len(phys)
        self.n_learned = int(base.num_modes if hasattr(base, "num_modes") else base.cfg.num_modes)
        self.pred_len = pred_len
        self.is_art = not hasattr(base, "cfg")          # ARTNonARDecoder has no cfg; Bezier v4 has one
        self.phys_logit = nn.Linear(d_model, self.n_phys)
        nn.init.zeros_(self.phys_logit.weight)
        nn.init.zeros_(self.phys_logit.bias)

    @property
    def num_modes(self) -> int:
        return self.n_learned + self.n_phys

    def forward(self, E: Tensor, frame_info: tuple[Tensor, Tensor], v_bank: Tensor, kin_extra: Tensor | None = None):
        p_ref, R = frame_info
        if self.is_art:
            Yw, lg, Yl = self.base(E, frame_info)
            extra: dict = {}
        else:
            Yw, lg, Yl, extra = self.base(E, frame_info, v_bank, kin_extra)
            extra = dict(extra)
        Yl_p = physics_local(v_bank, R, self.phys, self.pred_len)                # no parameters, no grad
        Yw_p = p_ref[:, :, None, None, :] + torch.einsum("bnij,bnptj->bnpti", R, Yl_p)
        lg_p = self.phys_logit(E)
        extra["n_learned"] = self.n_learned
        extra["Y_local_learned"] = Yl
        return torch.cat([Yw, Yw_p], 2), torch.cat([lg, lg_p], -1), torch.cat([Yl, Yl_p], 2), extra


def bezier_core(decoder: nn.Module) -> nn.Module:
    """The BezierFreeDecoderV4 inside a PhysicsModeDecoder (for CPCB.ib_losses: needs .B, .Dv, P_k)."""
    return decoder.base if isinstance(decoder, PhysicsModeDecoder) else decoder


@torch.no_grad()
def learned_win_mask(Y_local: Tensor, gt_future_world: Tensor, p_ref: Tensor, R: Tensor, target_mask: Tensor,
                     n_learned: int) -> Tensor:
    """[B,N] bool: target windows whose ADE winner over ALL modes is a learned mode (same winner rule as
    losses_v2b.decoder_v2b_loss: ADE argmin in the local frame). Non-target entries are False."""
    gt_local = torch.einsum("bnji,bntj->bnti", R, gt_future_world - p_ref.unsqueeze(2))
    ade = torch.sqrt(((Y_local - gt_local.unsqueeze(2)) ** 2).sum(-1) + 1.0e-8).mean(-1)   # [B,N,K]
    return (ade.argmin(-1) < n_learned) & target_mask


# ----------------------------------------------------------------------------- evaluation extras
def phys_window_extras(paths: "np.ndarray", logits: "np.ndarray", future: "np.ndarray", n_learned: int) -> dict:
    """Per-window extras for METRICS.npz (numpy, float64). paths [M,K,T,2] world, future [M,T,2].
    winner_fde: index of the FDE winner (>= n_learned means a physics mode);
    minFDE_learned / minADE_learned: best over the learned modes only; top1_is_phys: logits argmax is physics."""
    import numpy as np
    err = np.linalg.norm(np.asarray(paths, np.float64) - np.asarray(future, np.float64)[:, None], axis=-1)
    fde, ade = err[:, :, -1], err.mean(-1)
    out = {
        "winner_fde": fde.argmin(1).astype(np.int16),
        "winner_ade": ade.argmin(1).astype(np.int16),
        "minFDE_learned": fde[:, :n_learned].min(1),
        "minADE_learned": ade[:, :n_learned].min(1),
        "top1_is_phys": (np.asarray(logits).argmax(1) >= n_learned),
    }
    if fde.shape[1] > n_learned:
        out["minFDE_phys"] = fde[:, n_learned:].min(1)
    return out


# ----------------------------------------------------------------------------- O5: minimal-path wrapper
class TrajectoryKinModelV5(S.TrajectoryKinModel):
    """Encoder + decoder(E, frame_info, v_bank, kin_extra). Subclass of bzsel_train_utils.TrajectoryKinModel
    (so the trainer's isinstance checks and evaluation path are unchanged), without per-call host syncs
    or host->device copies:
      * velocity bank = fixed 5x8 matrix (device buffer) applied to P. Valid because the ETH/UCY scene
        builder keeps only agents observed in all 8 frames; assert_full_obs() checks it once per run.
      * rel_second_diff only when needs_kx (phi6 gate)."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, needs_kx: bool = False) -> None:
        super().__init__(encoder, decoder)
        self.needs_kx = needs_kx
        self.register_buffer("M8", V4._fast_matrix(8), persistent=False)

    @staticmethod
    def assert_full_obs(avail_mask: Tensor, agent_mask: Tensor) -> None:
        ok = bool((avail_mask | ~agent_mask.unsqueeze(-1)).all())
        if not ok:
            raise AssertionError("TrajectoryKinModelV5 needs all 8 observed frames for every real agent")

    def kinematics(self, P: Tensor, avail_mask: Tensor):
        vb = torch.einsum("vt,bntd->bnvd", self.M8.to(P.dtype), P)
        kx = V4.rel_second_diff(P, avail_mask) if self.needs_kx else None
        return vb, kx

    def forward(self, past: Tensor, avail_mask: Tensor, agent_mask: Tensor, *, past_prior: Tensor | None = None,
                p_cur: float = 0.9, target_mask: Tensor | None = None):
        E, frame_info, aux = self.encoder(past, avail_mask, agent_mask, p_cur=p_cur)
        P = aux["P"] if past_prior is None else past_prior
        vb, kx = self.kinematics(P, avail_mask)
        Y_world, logits, Y_local, extra = self.decoder(E, frame_info, vb, kx)
        aux["Y_local"], aux["dec_extra"] = Y_local, extra
        return Y_world, logits, aux


class _ARTKin(nn.Module):
    """ARTNonARDecoder with the kin-decoder signature (used for the K18/K20 ART controls in the V5 wrapper)."""

    def __init__(self, art: nn.Module) -> None:
        super().__init__()
        self.art = art

    @property
    def num_modes(self) -> int:
        return self.art.num_modes

    def forward(self, E: Tensor, frame_info, v_bank: Tensor, kin_extra: Tensor | None = None):
        Yw, lg, Yl = self.art(E, frame_info)
        return Yw, lg, Yl, {}

"""EXP-BZ-NOISE decoder: Phase 53 free Bezier head v2 + two options.

  gate_input = "E+phi" (Phase 53 C3, default) | "phi" (kinematic features only, 30 params)
  cp_param   = "abs"   (Phase 53, default)    | "inc" (head outputs control-point increments,
                                                       P_i = sum_{j<=i} d_j; same function class,
                                                       different conditioning; used by C1_inc)

With both options at their defaults the module is bit-identical to bezier_decoder_v2 (unit test MC-V3).
Requires bezier_decoder_v2.py (research_archive/53_exp_bzopt_v22s/code) on sys.path.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn as nn
from torch import Tensor

import bezier_decoder_v2 as V2
from bezier_decoder_v2 import VEL_NAMES, velocity_bank  # noqa: F401  (re-exported)


@dataclass(frozen=True)
class BZ3Config(V2.BZConfig):
    gate_input: str = "E+phi"           # "E+phi" | "phi"
    cp_param: str = "abs"               # "abs" | "inc"


class CumsumLinear(nn.Linear):
    """Linear(d, m*2) whose output is cumulated over the m control points (P_i = sum_{j<=i} d_j)."""

    def __init__(self, d: int, m: int) -> None:
        super().__init__(d, m * 2)
        self.m = m
        self.register_buffer("L", torch.tril(torch.ones(m, m)))

    def forward(self, x: Tensor) -> Tensor:
        y = super().forward(x).unflatten(-1, (self.m, 2))
        return torch.einsum("ij,...jd->...id", self.L, y).flatten(-2)

    @torch.no_grad()
    def effective(self) -> tuple[Tensor, Tensor]:
        Lk = torch.kron(self.L, torch.eye(2, device=self.L.device))       # [(m*2), (m*2)]
        return Lk @ self.weight, Lk @ self.bias


class BezierFreeDecoderV3(V2.BezierFreeDecoderV2):
    def __init__(self, cfg: BZ3Config = BZ3Config()) -> None:
        super().__init__(cfg)
        if cfg.prior == "gate" and cfg.gate_input == "phi":
            self.gate_head = nn.Linear(5, len(VEL_NAMES))                  # replaces the (d+5)->5 head
            nn.init.zeros_(self.gate_head.weight)
            with torch.no_grad():
                self.gate_head.bias.zero_()
                self.gate_head.bias[VEL_NAMES.index("last")] = cfg.gate_bias_last
        if cfg.cp_param == "inc":
            self.free_head = CumsumLinear(cfg.d_model, self.m)

    def v_hat(self, E: Tensor, vb: Tensor):
        if self.cfg.prior == "gate" and self.cfg.gate_input == "phi":
            w = torch.softmax(self.gate_head(self.gate_features(vb)), dim=-1)
            return (w.unsqueeze(-1) * vb).sum(-2), w
        return super().v_hat(E, vb)

    @torch.no_grad()
    def folded(self) -> V2.FoldedBezierHead:
        if not isinstance(self.free_head, CumsumLinear):
            return V2.FoldedBezierHead(self)
        # fold the increment->position map into the output layer as well
        W, b = self.free_head.effective()
        tmp = nn.Linear(self.cfg.d_model, self.m * 2).to(W.device)
        tmp.weight.copy_(W)
        tmp.bias.copy_(b)
        orig = self.free_head
        self.free_head = tmp
        try:
            fh = V2.FoldedBezierHead(self)       # copies B @ free_head into its own output layer
        finally:
            self.free_head = orig
        return fh


def make_decoder(cfg_overrides: dict) -> BezierFreeDecoderV3:
    return BezierFreeDecoderV3(replace(BZ3Config(), **cfg_overrides))

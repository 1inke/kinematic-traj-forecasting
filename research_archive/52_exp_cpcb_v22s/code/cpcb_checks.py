"""Manipulation checks for EXP-CPCB (thresholds in the experiment doc, table "操纵检查")."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import Tensor


@torch.no_grad()
def mc_codebook(dec) -> dict:
    """MC1: zero-mean and endpoint-RMS gauge of the effective codebook at alpha = 0 and 1."""
    if dec.cfg.head == "free":
        return {}
    C = dec.codebook_eff(torch.tensor([[0.0, 1.0]], device=dec.codebook.device))   # [1,2,K,m,2]
    out = {"cb_max_abs_mean": float(C.mean(2).abs().max())}
    if dec.cfg.sigma_mode != "off":
        rms = C[0, :, :, dec.end_row].pow(2).mean(1).sqrt()                          # [2 regimes, 2 axes]
        out["cb_end_rms_max_dev"] = float((rms - 1).abs().max())
    return out


class EvalAccumulator:
    """Feed every test batch: acc.add(extra, Y_local_tgt, gt_local_tgt, target_mask). Then acc.summary()."""

    def __init__(self, dec) -> None:
        self.dec, self.rows = dec, []

    @torch.no_grad()
    def add(self, extra: dict, gt_local: Tensor, target_mask: Tensor, y_local: Tensor) -> None:
        """gt_local [M,T,2] and y_local [M,K,T,2] for the masked targets (local frame)."""
        speed = extra["speed"][target_mask]
        alpha = extra["alpha"][target_mask]
        pm_end = extra["P_mean"][target_mask][:, self.dec.end_row]
        cv_end = extra["prior"][target_mask][:, self.dec.end_row]            # = 12 * v_loc (CV endpoint)
        ade = torch.sqrt(((y_local - gt_local[:, None]) ** 2).sum(-1) + 1e-8).mean(-1)
        best = ade.argmin(-1)
        row = {
            "speed": speed.cpu().numpy(), "alpha": alpha.cpu().numpy(), "best": best.cpu().numpy(),
            "e": (gt_local[:, -1] - pm_end).cpu().numpy(),
            "e_cv": (gt_local[:, -1] - cv_end).cpu().numpy(),
        }
        if extra.get("sigma") is not None:
            row["sigma"] = extra["sigma"][target_mask].cpu().numpy()
        self.rows.append(row)

    def summary(self) -> dict:
        cat = {k: np.concatenate([r[k] for r in self.rows]) for k in self.rows[0]}
        mv = cat["speed"] >= 0.125
        out = {
            "n": int(len(cat["speed"])),
            "frac_alpha_lt_0.5": float((cat["alpha"] < 0.5).mean()),
            "modes_ever_winner": int(len(np.unique(cat["best"]))),
            "winner_entropy_bits": float(_entropy(np.bincount(cat["best"], minlength=self.dec.cfg.num_modes))),
            "pmean_end_err_mean_m": float(np.linalg.norm(cat["e"], axis=1).mean()),
            "cv_end_err_mean_m": float(np.linalg.norm(cat["e_cv"], axis=1).mean()),
        }
        if "sigma" in cat:
            s = cat["sigma"][mv]
            out["sigma_cv_par"] = float(s[:, 0].std() / s[:, 0].mean())
            out["sigma_cv_perp"] = float(s[:, 1].std() / s[:, 1].mean())
            out["spearman_sigma_perp_speed"] = float(spearmanr(s[:, 1], cat["speed"][mv]).correlation)
            # Laplace calibration: P(|e_a| <= sigma_a * ln2) should be 0.5
            cov = (np.abs(cat["e"]) <= cat["sigma"] * math.log(2)).mean(0)
            out["cal_cov_par"], out["cal_cov_perp"] = float(cov[0]), float(cov[1])
        return out


def _entropy(c: np.ndarray) -> float:
    p = c / max(c.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def grad_norms_on_pmean(dec, l_wta: Tensor, l_cal: Tensor) -> dict:
    """Training-time diagnostic (every 200 steps): gradient norm on pmean_head from WTA vs L_cal."""
    if not hasattr(dec, "pmean_head"):
        return {}
    params = list(dec.pmean_head.parameters())
    g1 = torch.autograd.grad(l_wta, params, retain_graph=True, allow_unused=True)
    g2 = torch.autograd.grad(l_cal, params, retain_graph=True, allow_unused=True)
    n = lambda gs: float(torch.sqrt(sum((g ** 2).sum() for g in gs if g is not None)))
    return {"gnorm_pmean_wta": n(g1), "gnorm_pmean_cal": n(g2)}

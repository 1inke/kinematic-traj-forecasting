"""EXP-BZ-WHT (Phase 58): NumPy-only fitting of the head-coordinate transform (no torch needed).

Increment control points (the Phase 54/55 "inc" head), flattened in head order index = 2*i + axis,
axis 0 = along the last-step heading (longitudinal), axis 1 = lateral, i = 1..n (n = 5):

    d* = L^{-1} pinv(B) (Y_local - prior)          targets of the learned head
    d  = s(v) * (A z)                              head output z -> increments (elementwise s)

    mode "global"    : s = 1,  A = kappa * C^{1/2},  C = Cov(d*)
    mode "speed"     : s_j(v) = (clip(v, V_LO, V_HI) / v_ref) ** beta_axis(j)
                       A = kappa * Ct^{1/2},  Ct = Cov(d* / s(v))
    mode "speed_iso" : as "speed" with one pooled exponent for both axes
    kappa            : E_train || s * (A z) ||^2 = 2n for z with iid unit entries, i.e. the mean squared
                       singular value of the map z -> d equals 1 (same mean effective step as the inc head)

Everything is fitted on clean training windows of one fold, mirror-symmetrised (augment_scene_se2 flips x,
which flips the lateral sign in the local frame). Validation and test windows are never used for fitting.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

N_ORDER, T_PRED, DT = 5, 12, 0.4
V_LO, V_HI = 0.10, 2.00        # m/s, clip of the speed law (V_LO = bzn_train_utils.V_STATIC)
V_FIT_MIN = 0.125              # m/s, only windows at or above this speed fit the exponents
N_BINS = 8                     # equal-frequency speed bins for the exponent fit
MIRROR = True
EPS_EIG = 1.0e-10
MODES = ("global", "speed", "speed_iso")
PRIORS = ("none", "cv")


def bernstein_B(n: int = N_ORDER, T: int = T_PRED) -> np.ndarray:
    """[T, n] position basis with the P0 column dropped; identical to bezier_decoder_v2.build_bases(n, T)['B']."""
    t = np.arange(1, T + 1) / T
    i = np.arange(n + 1)
    comb = np.array([math.comb(n, k) for k in i], dtype=np.float64)
    return (comb[None] * (1 - t[:, None]) ** (n - i[None]) * t[:, None] ** i[None])[:, 1:]


def target_increments(y_local: np.ndarray, v_last_local: np.ndarray, prior: str, n: int = N_ORDER) -> np.ndarray:
    """y_local [M,T,2] ground-truth future in the local frame (m); v_last_local [M,2] last-step velocity (m/frame).
    prior "none": the head reproduces the whole future; "cv": the head reproduces Y - t * v_last
    (exact for the fixed last-step prior; an approximation for the gated prior, see design doc §2.1).
    Returns d* [M, 2n] in head order."""
    Y = np.asarray(y_local, np.float64)
    if prior == "cv":
        t = np.arange(1, Y.shape[1] + 1, dtype=np.float64)
        Y = Y - t[None, :, None] * np.asarray(v_last_local, np.float64)[:, None, :]
    elif prior != "none":
        raise ValueError(f"unknown prior {prior!r}")
    B = bernstein_B(n, Y.shape[1])
    P = np.einsum("ct,mtd->mcd", np.linalg.pinv(B), Y)
    d = np.einsum("ij,mjd->mid", np.linalg.inv(np.tril(np.ones((n, n)))), P)
    return d.reshape(len(d), -1)


def cond_of(X: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(np.cov(np.asarray(X, np.float64), rowvar=False))
    return float(ev.max() / max(ev.min(), EPS_EIG))


def _sym_sqrt(C: np.ndarray) -> np.ndarray:
    ev, U = np.linalg.eigh(C)
    return (U * np.sqrt(np.clip(ev, EPS_EIG, None))) @ U.T


def _mirror(d: np.ndarray, speed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dm = d.copy()
    dm[:, 1::2] *= -1.0
    return np.concatenate([d, dm]), np.concatenate([speed, speed])


def fit_speed_law(d: np.ndarray, speed: np.ndarray, pooled: bool) -> dict:
    """log-log fit of the per-bin RMS (after centring each coordinate within the bin) against bin median speed."""
    m = speed >= V_FIT_MIN
    sp, dd = speed[m], d[m]
    edges = np.quantile(sp, np.linspace(0.0, 1.0, N_BINS + 1))
    rows = []
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        k = (sp >= a) & ((sp < b) if j < N_BINS - 1 else (sp <= b))
        x = dd[k] - dd[k].mean(0)
        rows.append({"v_med": float(np.median(sp[k])), "n": int(k.sum()),
                     "rms_long": float(np.sqrt((x[:, 0::2] ** 2).mean())),
                     "rms_lat": float(np.sqrt((x[:, 1::2] ** 2).mean())),
                     "rms_all": float(np.sqrt((x ** 2).mean()))})
    lv = np.log([r["v_med"] for r in rows])
    slope = lambda key: float(np.polyfit(lv, np.log([r[key] for r in rows]), 1)[0])  # noqa: E731
    b_long, b_lat = slope("rms_long"), slope("rms_lat")
    if pooled:
        b_long = b_lat = slope("rms_all")
    return {"beta_long": b_long, "beta_lat": b_lat, "v_ref": float(np.median(sp)), "pooled": bool(pooled), "bins": rows}


def speed_scale(speed: np.ndarray, law: dict | None, n: int = N_ORDER) -> np.ndarray:
    """[M, 2n] elementwise scale s(v); ones when law is None."""
    speed = np.asarray(speed, np.float64)
    if law is None:
        return np.ones((len(speed), 2 * n))
    x = np.clip(speed, V_LO, V_HI) / law["v_ref"]
    s = np.empty((len(speed), 2 * n))
    s[:, 0::2] = x[:, None] ** law["beta_long"]
    s[:, 1::2] = x[:, None] ** law["beta_lat"]
    return s


def fit_whitening(d: np.ndarray, speed: np.ndarray, mode: str) -> dict:
    """d [M, 2n] targets d*, speed [M] last-step speed (m/s). Returns the JSON-able transform."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    d = np.asarray(d, np.float64)
    speed = np.asarray(speed, np.float64)
    if MIRROR:
        d, speed = _mirror(d, speed)
    D = d.shape[1]
    law = None if mode == "global" else fit_speed_law(d, speed, pooled=(mode == "speed_iso"))
    s = speed_scale(speed, law, D // 2)
    dt = d / s
    C = np.cov(dt, rowvar=False)
    A0 = _sym_sqrt(C)
    eff = float(((s ** 2).mean(0) * np.einsum("ij,ij->i", A0, A0)).sum())
    kappa = math.sqrt(D / eff)
    A = kappa * A0
    z = np.linalg.solve(A, dt.T).T
    out = {
        "mode": mode, "A": A.tolist(), "kappa": kappa, "law": law, "mirror": MIRROR,
        "n_windows_fit": int(len(d)),
        "cond_inc": cond_of(d), "cond_scaled": cond_of(dt), "cond_head": cond_of(z),
        "rms_inc": np.sqrt(np.diag(np.cov(d, rowvar=False))).tolist(),
        "mean_sq_singular_A": float(np.mean(np.linalg.svd(A, compute_uv=False) ** 2)),
    }
    out["A_sha256"] = hashlib.sha256(np.asarray(A, np.float64).tobytes()).hexdigest()[:16]
    return out


def head_targets(d: np.ndarray, speed: np.ndarray, W: dict) -> np.ndarray:
    """z* = A^{-1} (d* / s(v)) for any window set (used to report held-out conditioning)."""
    A = np.asarray(W["A"], np.float64)
    s = speed_scale(speed, W["law"], A.shape[0] // 2)
    return np.linalg.solve(A, (np.asarray(d, np.float64) / s).T).T

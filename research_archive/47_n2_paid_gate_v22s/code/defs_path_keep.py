"""Neighbor definitions (D1, D2, D3, D1_ctrv, T, D3_15) and MC5 synthetic verification (from Phase 46)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

DT = 0.4
OBS_LEN = 8
PRED_LEN = 12
PRED_STEPS = np.arange(1, PRED_LEN + 1, dtype=np.float64) * DT
FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
MAIN_DEFS = ("D1", "D2", "D3", "D1_ctrv", "T")


def _ctrv_rollout_poly(past_i: np.ndarray, h_i: np.ndarray, spd_i: float, d8_i: float) -> tuple[np.ndarray, float]:
    """Compute CTRV rollout polyline [<=14, 2] and L_max from last 3 observation steps."""
    p_t = past_i[-1].astype(np.float64)
    disp = np.diff(past_i.astype(np.float64), axis=0)  # [7, 2]
    angles = []
    for k in (5, 6):
        n0 = float(np.linalg.norm(disp[k - 1]))
        n1 = float(np.linalg.norm(disp[k]))
        if n0 >= 0.02 and n1 >= 0.02:
            cross = float(disp[k - 1, 0] * disp[k, 1] - disp[k - 1, 1] * disp[k, 0])
            dot = float(disp[k - 1, 0] * disp[k, 0] + disp[k - 1, 1] * disp[k, 1])
            angles.append(math.atan2(cross, dot))
    omega = float(np.mean(angles)) / DT if angles else 0.0
    omega = max(-1.5, min(1.5, omega))

    v_mag = spd_i if spd_i >= 0.3 else (d8_i / (7.0 * DT))
    l_max = max(3.0, spd_i * 4.8 + 1.0)
    theta = math.atan2(float(h_i[1]), float(h_i[0]))

    pts = [p_t.copy()]
    cur = p_t.copy()
    arc = 0.0
    for _ in range(PRED_LEN):
        if abs(omega) < 1e-4:
            nxt = cur + np.array([math.cos(theta), math.sin(theta)]) * (v_mag * DT)
        else:
            theta_next = theta + omega * DT
            r = v_mag / omega
            nxt = cur + np.array([r * (math.sin(theta_next) - math.sin(theta)), r * (math.cos(theta) - math.cos(theta_next))])
            theta = theta_next
        arc += float(np.linalg.norm(nxt - cur))
        pts.append(nxt)
        cur = nxt
    if arc < l_max:
        rem = l_max - arc
        pts.append(cur + np.array([math.cos(theta), math.sin(theta)]) * rem)
    return np.stack(pts, axis=0), l_max


def point_to_polyline_dist_and_s(pts: np.ndarray, poly: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute min Euclidean distance, polyline arc-length at closest point, and tangent for each point in pts [P, 2]."""
    p64 = np.asarray(pts, dtype=np.float64)
    pl = np.asarray(poly, dtype=np.float64)
    segs = pl[1:] - pl[:-1]
    seg_len = np.linalg.norm(segs, axis=-1)
    cum_s = np.concatenate(([0.0], np.cumsum(seg_len[:-1])))

    valid_s = seg_len > 1e-9
    if not np.any(valid_s):
        d = np.linalg.norm(p64 - pl[0][None, :], axis=-1)
        s = np.zeros((len(p64),), dtype=np.float64)
        th = np.broadcast_to(np.array([[1.0, 0.0]]), (len(p64), 2)).copy()
        return d, s, th

    a = pl[:-1][valid_s]
    ab = segs[valid_s]
    alen = seg_len[valid_s]
    t_hat = ab / alen[:, None]
    c_s = cum_s[valid_s]
    ab2 = alen * alen

    ap = p64[:, None, :] - a[None, :, :]
    u = np.sum(ap * ab[None, :, :], axis=-1) / ab2[None, :]
    u = np.clip(u, 0.0, 1.0)
    proj = a[None, :, :] + u[:, :, None] * ab[None, :, :]
    dists = np.linalg.norm(p64[:, None, :] - proj, axis=-1)

    best_s_idx = np.argmin(dists, axis=-1)
    rows = np.arange(len(p64))
    d_min = dists[rows, best_s_idx]
    s_at_min = c_s[best_s_idx] + u[rows, best_s_idx] * alen[best_s_idx]
    t_hat_min = t_hat[best_s_idx]
    return d_min, s_at_min, t_hat_min


def compute_scene_definitions_for_target(
    past: np.ndarray,
    future_i: np.ndarray,
    i: int,
) -> dict[str, Any]:
    """Compute eligibility, sets (D1, D2, D3, D1_ctrv, T, D3_15), neighbor threats, and co-moving stats."""
    n_sc = past.shape[0]
    p64 = past.astype(np.float64)
    v_last = (p64[:, -1, :] - p64[:, -2, :]) / DT
    spd = np.linalg.norm(v_last, axis=-1)
    disp8 = p64[:, -1, :] - p64[:, 0, :]
    d8 = np.linalg.norm(disp8, axis=-1)

    eligible = (n_sc > 1) and (float(d8[i]) >= 0.5)
    if not eligible:
        return {"eligible": False}

    h_i = (v_last[i] / float(spd[i])) if float(spd[i]) >= 0.3 else (disp8[i] / float(d8[i]))
    l_max = max(3.0, float(spd[i]) * 4.8 + 1.0)
    p_t = p64[i, -1]

    u_valid = (spd >= 0.3) | (d8 >= 0.5)
    u_j = np.zeros((n_sc, 2), dtype=np.float64)
    for j in range(n_sc):
        if spd[j] >= 0.3:
            u_j[j] = v_last[j] / spd[j]
        elif d8[j] >= 0.5:
            u_j[j] = disp8[j] / d8[j]

    rel_all = p64 - p_t[None, None, :]
    long_d = rel_all[:, :, 0] * h_i[0] + rel_all[:, :, 1] * h_i[1]
    lat_d = np.abs(h_i[0] * rel_all[:, :, 1] - h_i[1] * rel_all[:, :, 0])
    in_corr = (long_d >= 1.0) & (long_d <= l_max) & (lat_d <= 1.0)
    d2_mask = np.any(in_corr, axis=1)
    d2_mask[i] = False
    cos_uh = u_j[:, 0] * h_i[0] + u_j[:, 1] * h_i[1]
    d1_mask = d2_mask & u_valid & (cos_uh >= 0.5)
    d1_mask[i] = False

    poly_ctrv, l_max_c = _ctrv_rollout_poly(p64[i], h_i, float(spd[i]), float(d8[i]))
    pts_flat = p64.reshape(n_sc * OBS_LEN, 2)
    dc_m, sc_m, thc_m = point_to_polyline_dist_and_s(pts_flat, poly_ctrv)
    dc_m = dc_m.reshape(n_sc, OBS_LEN)
    sc_m = sc_m.reshape(n_sc, OBS_LEN)
    thc_m = thc_m.reshape(n_sc, OBS_LEN, 2)
    cos_ctrv = np.sum(thc_m * u_j[:, None, :], axis=-1)
    in_ctrv = (dc_m <= 1.0) & (sc_m >= 1.0) & (sc_m <= l_max_c) & u_valid[:, None] & (cos_ctrv >= 0.5)
    d1_ctrv_mask = np.any(in_ctrv, axis=1)
    d1_ctrv_mask[i] = False

    poly_fut = np.concatenate((p_t[None, :], np.asarray(future_i, dtype=np.float64)), axis=0)
    df_m, sf_m, _ = point_to_polyline_dist_and_s(pts_flat, poly_fut)
    df_m = df_m.reshape(n_sc, OBS_LEN)
    sf_m = sf_m.reshape(n_sc, OBS_LEN)
    d3_mask = np.any((df_m <= 1.0) & (sf_m >= 1.0), axis=1)
    d3_mask[i] = False
    d3_15_mask = np.any((df_m <= 1.5) & (sf_m >= 1.0), axis=1)
    d3_15_mask[i] = False

    d0 = np.linalg.norm(p64[:, -1] - p_t[None, :], axis=-1)
    i_proj = p_t[None, :] + PRED_STEPS[:, None] * v_last[i][None, :]
    nb_proj = p64[:, -1][:, None, :] + PRED_STEPS[None, :, None] * v_last[:, None, :]
    cpa_dists = np.linalg.norm(nb_proj - i_proj[None, :, :], axis=-1).min(axis=1)
    t_mask = cpa_dists <= 1.0
    t_mask[i] = False

    threat_bin = np.where(cpa_dists <= 1.0, 0, np.where(cpa_dists <= 2.5, 1, 2))
    comoving = u_valid & (np.linalg.norm(v_last - v_last[i][None, :], axis=-1) <= 0.3) & (cos_uh >= 0.9)
    comoving[i] = False

    return {
        "eligible": True,
        "d0": d0,
        "cpa": cpa_dists,
        "threat_bin": threat_bin,
        "comoving": comoving,
        "D1": d1_mask,
        "D2": d2_mask,
        "D3": d3_mask,
        "D1_ctrv": d1_ctrv_mask,
        "T": t_mask,
        "D3_15": d3_15_mask,
    }


def verify_mc5() -> dict[str, Any]:
    """MC5 synthetic unit verification for D1 and D2 definitions."""
    xs = np.linspace(-7 * 0.52, 0.0, 8)
    past = np.zeros((6, 8, 2), dtype=np.float32)
    past[0, :, 0] = xs
    past[1, :, 0] = xs + 3.0
    past[2, :, 0] = 3.0 - xs
    past[3, :, 0] = xs - 2.0
    past[4, :, 0] = xs
    past[4, :, 1] = 0.5
    past[5, :, 0] = xs + 0.5
    past[5, :, 1] = 0.5

    fut0 = np.stack((np.arange(1, 13) * 0.52, np.zeros(12)), axis=-1).astype(np.float32)
    res = compute_scene_definitions_for_target(past, fut0, 0)
    assert res["eligible"] is True
    d1, d2 = res["D1"], res["D2"]

    checks = {
        "ahead_same_dir": bool(d1[1] and d2[1]),
        "ahead_oncoming": bool((not d1[2]) and d2[2]),
        "behind_2m": bool((not d1[3]) and (not d2[3])),
        "beside_05m_x0": bool((not d1[4]) and (not d2[4])),
        "beside_05m_x05": bool((not d1[5]) and (not d2[5])),
    }
    assert all(checks.values()), f"MC5 failed: {checks} d1={d1.tolist()} d2={d2.tolist()}"
    return {"pass": True, "checks": checks}

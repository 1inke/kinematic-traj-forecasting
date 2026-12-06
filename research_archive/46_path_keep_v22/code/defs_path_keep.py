"""Neighbor definitions (D1, D2, D3, D1_ctrv, T, D3_15), matched controls (C_S, C_S_dth), QC sets, and MC5/MC6/MC8/MC9."""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import sys
from typing import Any

if sys.platform == "win32":
    _lib_bin = Path(sys.executable).parent / "Library" / "bin"
    if _lib_bin.is_dir():
        os.add_dll_directory(str(_lib_bin))
        os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")

import torch  # noqa: E402,F401  (load before numpy on Windows)
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
P42_ROOT = ROOT / "EXP_ENC_REF_TOPP_20261203"
P44_OUT = ROOT / "EXP_SELF_AUDIT_20261206" / "outputs"
OUT_ROOT = ROOT / "EXP_PATH_KEEP_20261206" / "outputs"
DATA_ROOT = Path("datasets/eth_ucy/labels")

if str(P42_ROOT / "source") not in sys.path:
    sys.path.insert(0, str(P42_ROOT / "source"))

from metrics_v21 import turning_hard_mask  # noqa: E402

DT = 0.4
OBS_LEN = 8
PRED_LEN = 12
PRED_STEPS = np.arange(1, PRED_LEN + 1, dtype=np.float64) * DT
FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
MAIN_DEFS = ("D1", "D2", "D3", "D1_ctrv", "T")

INTERVENTION_NAMES = (
    # 20 main: Kp(S), Kp(C_S), Rm(S), Rm(C_S) for D1, D2, D3, D1_ctrv, T
    "Kp_D1", "Kp_C_D1", "Rm_D1", "Rm_C_D1",
    "Kp_D2", "Kp_C_D2", "Rm_D2", "Rm_C_D2",
    "Kp_D3", "Kp_C_D3", "Rm_D3", "Rm_C_D3",
    "Kp_D1_ctrv", "Kp_C_D1_ctrv", "Rm_D1_ctrv", "Rm_C_D1_ctrv",
    "Kp_T", "Kp_C_T", "Rm_T", "Rm_C_T",
    # 4 QC equal-size
    "Kp_D1_eq_T", "Kp_T_eq_D1", "Kp_D3_eq_T", "Kp_T_eq_D3",
    # 4 QC disjoint equal-size (§7 row 6)
    "Kp_D1_noT_eq", "Kp_T_noD1_eq", "Kp_D3_noT_eq", "Kp_T_noD3_eq",
    # 4 §7 sensitivities: distance+threat double-matched controls + D3_15 (1.5m)
    "Kp_C_D1_dth", "Kp_C_D3_dth", "Kp_D3_15", "Kp_C_D3_15",
)
INTV_INDEX = {name: idx for idx, name in enumerate(INTERVENTION_NAMES)}


def disable_win_throttling() -> None:
    if sys.platform != "win32":
        return
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass.restype = ctypes.c_int
    k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k32.SetProcessInformation.restype = ctypes.c_int
    hp = k32.GetCurrentProcess()
    r1 = k32.SetPriorityClass(hp, 0x00008000)

    class _PPT(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_uint32), ("ControlMask", ctypes.c_uint32), ("StateMask", ctypes.c_uint32)]

    ppt = _PPT(1, 1, 0)
    r2 = k32.SetProcessInformation(hp, 4, ctypes.byref(ppt), ctypes.sizeof(ppt))
    print(f"WIN_QOS SetPriorityClass={r1} SetProcessInformation={r2}", flush=True)


def ks_2samp(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    a = np.sort(a)
    b = np.sort(b)
    all_v = np.concatenate((a, b))
    cdf_a = np.searchsorted(a, all_v, side="right") / len(a)
    cdf_b = np.searchsorted(b, all_v, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _ctrv_rollout_poly(past_i: np.ndarray, h_i: np.ndarray, spd_i: float, d8_i: float) -> tuple[np.ndarray, float]:
    """Compute CTRV rollout polyline [<=14, 2] and L_max from last 3 observation steps."""
    p_t = past_i[-1].astype(np.float64)
    disp = np.diff(past_i.astype(np.float64), axis=0)  # [7, 2]
    # Last 3 observation steps are disp[4], disp[5], disp[6] -> 2 consecutive turning angles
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
        # Extend tangentially along final heading so stationary-instant / slow targets reach L_max >= 3m
        rem = l_max - arc
        pts.append(cur + np.array([math.cos(theta), math.sin(theta)]) * rem)
    return np.stack(pts, axis=0), l_max


def point_to_polyline_dist_and_s(pts: np.ndarray, poly: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute min Euclidean distance, polyline arc-length at closest point, and tangent for each point in pts [P, 2]."""
    p64 = np.asarray(pts, dtype=np.float64)
    pl = np.asarray(poly, dtype=np.float64)
    segs = pl[1:] - pl[:-1]  # [S, 2]
    seg_len = np.linalg.norm(segs, axis=-1)  # [S]
    cum_s = np.concatenate(([0.0], np.cumsum(seg_len[:-1])))  # [S]

    # Filter out zero-length segments cleanly
    valid_s = seg_len > 1e-9
    if not np.any(valid_s):
        d = np.linalg.norm(p64 - pl[0][None, :], axis=-1)
        s = np.zeros((len(p64),), dtype=np.float64)
        th = np.broadcast_to(np.array([[1.0, 0.0]]), (len(p64), 2)).copy()
        return d, s, th

    a = pl[:-1][valid_s]  # [Sv, 2]
    ab = segs[valid_s]  # [Sv, 2]
    alen = seg_len[valid_s]  # [Sv]
    t_hat = ab / alen[:, None]  # [Sv, 2]
    c_s = cum_s[valid_s]  # [Sv]
    ab2 = alen * alen  # [Sv]

    ap = p64[:, None, :] - a[None, :, :]  # [P, Sv, 2]
    u = np.sum(ap * ab[None, :, :], axis=-1) / ab2[None, :]  # [P, Sv]
    u = np.clip(u, 0.0, 1.0)
    proj = a[None, :, :] + u[:, :, None] * ab[None, :, :]  # [P, Sv, 2]
    dists = np.linalg.norm(p64[:, None, :] - proj, axis=-1)  # [P, Sv]

    best_s_idx = np.argmin(dists, axis=-1)  # [P]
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
    empty_b = np.zeros((n_sc,), dtype=bool)
    if not eligible:
        return {"eligible": False}

    h_i = (v_last[i] / float(spd[i])) if float(spd[i]) >= 0.3 else (disp8[i] / float(d8[i]))
    l_max = max(3.0, float(spd[i]) * 4.8 + 1.0)
    p_t = p64[i, -1]

    # Neighbor unit headings u_j (None if both spd_j < 0.3 and d8_j < 0.5)
    u_valid = (spd >= 0.3) | (d8 >= 0.5)
    u_j = np.zeros((n_sc, 2), dtype=np.float64)
    for j in range(n_sc):
        if spd[j] >= 0.3:
            u_j[j] = v_last[j] / spd[j]
        elif d8[j] >= 0.5:
            u_j[j] = disp8[j] / d8[j]

    # Linear corridor (D2, D1)
    rel_all = p64 - p_t[None, None, :]  # [N, 8, 2]
    long_d = rel_all[:, :, 0] * h_i[0] + rel_all[:, :, 1] * h_i[1]
    lat_d = np.abs(h_i[0] * rel_all[:, :, 1] - h_i[1] * rel_all[:, :, 0])
    in_corr = (long_d >= 1.0) & (long_d <= l_max) & (lat_d <= 1.0)
    d2_mask = np.any(in_corr, axis=1)
    d2_mask[i] = False
    cos_uh = u_j[:, 0] * h_i[0] + u_j[:, 1] * h_i[1]
    d1_mask = d2_mask & u_valid & (cos_uh >= 0.5)
    d1_mask[i] = False

    # CTRV corridor (D1_ctrv)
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

    # Future route D3 (<=1.0m, s>=1.0m) and D3_15 (<=1.5m, s>=1.0m)
    poly_fut = np.concatenate((p_t[None, :], np.asarray(future_i, dtype=np.float64)), axis=0)
    df_m, sf_m, _ = point_to_polyline_dist_and_s(pts_flat, poly_fut)
    df_m = df_m.reshape(n_sc, OBS_LEN)
    sf_m = sf_m.reshape(n_sc, OBS_LEN)
    d3_mask = np.any((df_m <= 1.0) & (sf_m >= 1.0), axis=1)
    d3_mask[i] = False
    d3_15_mask = np.any((df_m <= 1.5) & (sf_m >= 1.0), axis=1)
    d3_15_mask[i] = False

    # CV encounter T (d_cpa <= 1.0m) and per-neighbor d_cpa + threat bins (H/M/L) + d0
    d0 = np.linalg.norm(p64[:, -1] - p_t[None, :], axis=-1)
    i_proj = p_t[None, :] + PRED_STEPS[:, None] * v_last[i][None, :]  # [12, 2]
    nb_proj = p64[:, -1][:, None, :] + PRED_STEPS[None, :, None] * v_last[:, None, :]  # [N, 12, 2]
    cpa_dists = np.linalg.norm(nb_proj - i_proj[None, :, :], axis=-1).min(axis=1)  # [N]
    t_mask = cpa_dists <= 1.0
    t_mask[i] = False

    # Threat bins: 0=H (<=1.0), 1=M (1.0..2.5], 2=L (>2.5)
    threat_bin = np.where(cpa_dists <= 1.0, 0, np.where(cpa_dists <= 2.5, 1, 2))

    # §7 row 3 co-moving (suspected groupmate): ||v_j - v_i|| <= 0.3 & dot(u_j, h_i) >= 0.9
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
    # Target at (0,0) moving along +x at 1.3 m/s (0.52 m/frame)
    xs = np.linspace(-7 * 0.52, 0.0, 8)
    past = np.zeros((6, 8, 2), dtype=np.float32)
    past[0, :, 0] = xs  # target (i=0)
    # 1: ahead 3m same dir (1.3 m/s) -> D1=True, D2=True
    past[1, :, 0] = xs + 3.0
    # 2: ahead 3m oncoming (-1.3 m/s) -> D2=True, D1=False
    past[2, :, 0] = 3.0 - xs
    # 3: behind 2m same dir -> D1=False, D2=False
    past[3, :, 0] = xs - 2.0
    # 4: beside (0, 0.5) same dir -> D1=False, D2=False
    past[4, :, 0] = xs
    past[4, :, 1] = 0.5
    # 5: beside at x=0.5, y=0.5 -> still < 1.0m longitudinal -> D1=False, D2=False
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


def _greedy_match_control(
    s_mask: np.ndarray,
    d0: np.ndarray,
    i: int,
    rng: np.random.Generator,
    threat_bin: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, float]:
    """Match S without replacement from non_S minimizing |d0_c - d0_s| (optionally matching threat_bin first)."""
    n_sc = len(s_mask)
    non_s = ~s_mask
    non_s[i] = False
    k_s = int(s_mask.sum())
    k_ns = int(non_s.sum())
    if k_s == 0 or k_ns < k_s:
        return np.zeros((n_sc,), dtype=bool), False, 0.0

    s_idx = np.where(s_mask)[0]
    s_order = s_idx[np.argsort(d0[s_idx], kind="mergesort")]
    avail = np.where(non_s)[0].tolist()
    ctrl = np.zeros((n_sc,), dtype=bool)
    th_hits = 0

    for si in s_order.tolist():
        ds = float(d0[si])
        if threat_bin is not None:
            same_tb = [c for c in avail if int(threat_bin[c]) == int(threat_bin[si])]
            pool = same_tb if same_tb else avail
            if same_tb:
                th_hits += 1
        else:
            pool = avail
        diffs = [abs(float(d0[c]) - ds) for c in pool]
        md = min(diffs)
        best = [pool[k] for k, dv in enumerate(diffs) if abs(dv - md) <= 1e-9]
        chosen = best[int(rng.integers(len(best)))]
        ctrl[chosen] = True
        avail.remove(chosen)
    return ctrl, True, float(th_hits / max(k_s, 1))


def _truncate_by_d0(mask: np.ndarray, d0: np.ndarray, k: int) -> np.ndarray:
    idx = np.where(mask)[0]
    if len(idx) <= k:
        return mask.copy()
    keep = idx[np.argsort(d0[idx], kind="mergesort")[:k]]
    out = np.zeros_like(mask)
    out[keep] = True
    return out


def build_fold_keep_specs(scenes: list[dict], fold: str, seed: int = 2028) -> dict[str, Any]:
    """Compute all 32 keep_agent_masks per target in canonical order, plus MC6/MC8/MC9/overlap stats."""
    rng = np.random.default_rng(seed)

    scene_keep_tensors: list[dict[str, Any]] = []
    # Canonical target-level metadata
    wkeys, tracks, recs = [], [], []
    hard_l, curv_l, elig_l, n_other_l = [], [], [], []
    set_sizes: dict[str, list[int]] = {k: [] for k in (*MAIN_DEFS, "D3_15")}
    matched_ok: dict[str, list[bool]] = {k: [] for k in (*MAIN_DEFS, "D3_15")}
    unmatchable: dict[str, list[bool]] = {k: [] for k in (*MAIN_DEFS, "D3_15")}
    comoving_frac: dict[str, list[float]] = {"D1": [], "D3": []}
    qc_eq_ok: dict[str, list[bool]] = {"D1_vs_T": [], "D3_vs_T": [], "D1_noT": [], "D3_noT": []}

    # MC8 distance & threat distributions + overlap tallies (computed over hard_yes AND all eligible)
    mc8_d0_s: dict[str, list[np.ndarray]] = {k: [] for k in (*MAIN_DEFS, "D3_15")}
    mc8_d0_c: dict[str, list[np.ndarray]] = {k: [] for k in (*MAIN_DEFS, "D3_15")}
    threat_counts_s: dict[str, np.ndarray] = {k: np.zeros(3, dtype=np.int64) for k in ("D1", "D3")}
    threat_counts_c: dict[str, np.ndarray] = {k: np.zeros(3, dtype=np.int64) for k in ("D1", "D3")}
    dth_exact_rates: dict[str, list[float]] = {"D1": [], "D3": []}

    def _curv_val(past_i: np.ndarray) -> float:
        disp = np.diff(past_i.astype(np.float64), axis=0)
        tot = 0.0
        norms = np.linalg.norm(disp, axis=-1)
        for t in range(1, len(disp)):
            if norms[t - 1] >= 1e-4 and norms[t] >= 1e-4:
                cross = float(disp[t - 1, 0] * disp[t, 1] - disp[t - 1, 1] * disp[t, 0])
                dot = float(disp[t - 1, 0] * disp[t, 0] + disp[t - 1, 1] * disp[t, 1])
                tot += math.atan2(cross, dot)
        return abs(tot)

    # First collect target past/fut to vectorize turning_hard_mask cleanly
    past_t_l, fut_t_l = [], []
    per_target_defs: list[tuple[int, int, dict[str, Any]]] = []

    for s_idx, sc in enumerate(scenes):
        past = sc["past"]
        fut = sc["future"]
        tmask = sc["target_mask"]
        pids = sc["ped_ids"]
        n_sc = int(sc["n_agents"])
        rec = str(sc["recording"])
        t0 = int(sc["frame_t0"])

        # Shape: [N, 32, N] boolean keep mask initialized True everywhere (so non-target rows don't mask anything)
        keep_mat = np.ones((n_sc, len(INTERVENTION_NAMES), n_sc), dtype=bool)
        # Also store per-agent masks for D1..T for MC7 lookup: [N, 5, N]
        set_mat = np.zeros((n_sc, 5, n_sc), dtype=bool)

        for i in np.where(tmask)[0].tolist():
            ped_i = int(pids[i])
            wkeys.append(f"{rec}|{t0}|{ped_i}")
            tracks.append(f"{rec}|{ped_i}")
            recs.append(rec)
            n_other_l.append(n_sc - 1)
            past_t_l.append(past[i])
            fut_t_l.append(fut[i])
            curv_l.append(_curv_val(past[i]))

            defs = compute_scene_definitions_for_target(past, fut[i], i)
            per_target_defs.append((s_idx, i, defs))
            if not defs["eligible"]:
                elig_l.append(False)
                for sk in (*MAIN_DEFS, "D3_15"):
                    set_sizes[sk].append(0)
                    matched_ok[sk].append(False)
                    unmatchable[sk].append(False)
                comoving_frac["D1"].append(float("nan"))
                comoving_frac["D3"].append(float("nan"))
                for qk in qc_eq_ok:
                    qc_eq_ok[qk].append(False)
                continue

            elig_l.append(True)
            d0 = defs["d0"]
            tb = defs["threat_bin"]
            other = np.ones((n_sc,), dtype=bool)
            other[i] = False

            for d_idx, dk in enumerate(MAIN_DEFS):
                set_mat[i, d_idx] = defs[dk]

            ctrls: dict[str, np.ndarray] = {}
            for sk in (*MAIN_DEFS, "D3_15"):
                sm = defs[sk]
                ks = int(sm.sum())
                set_sizes[sk].append(ks)
                cm, mok, _ = _greedy_match_control(sm, d0, i, rng, threat_bin=None)
                ctrls[sk] = cm
                matched_ok[sk].append(mok)
                unmatchable[sk].append(bool(ks > 0 and not mok))
                if mok:
                    mc8_d0_s[sk].append(d0[sm])
                    mc8_d0_c[sk].append(d0[cm])
                if sk in MAIN_DEFS:
                    keep_mat[i, INTV_INDEX[f"Kp_{sk}"]] = sm
                    keep_mat[i, INTV_INDEX[f"Kp_C_{sk}"]] = cm
                    keep_mat[i, INTV_INDEX[f"Rm_{sk}"]] = other & (~sm)
                    keep_mat[i, INTV_INDEX[f"Rm_C_{sk}"]] = other & (~cm)

            # D3_15 interventions
            keep_mat[i, INTV_INDEX["Kp_D3_15"]] = defs["D3_15"]
            keep_mat[i, INTV_INDEX["Kp_C_D3_15"]] = ctrls["D3_15"]

            # Double-matched (distance + threat bin) controls for D1 & D3
            for sk in ("D1", "D3"):
                sm = defs[sk]
                cm_dth, mok_dth, th_rate = _greedy_match_control(sm, d0, i, rng, threat_bin=tb)
                keep_mat[i, INTV_INDEX[f"Kp_C_{sk}_dth"]] = cm_dth
                if mok_dth:
                    dth_exact_rates[sk].append(th_rate)
                if int(sm.sum()) > 0:
                    threat_counts_s[sk] += np.bincount(tb[sm], minlength=3)
                if matched_ok[sk][-1]:
                    threat_counts_c[sk] += np.bincount(tb[ctrls[sk]], minlength=3)

            # Co-moving fractions for D1 and D3
            for sk in ("D1", "D3"):
                sm = defs[sk]
                if int(sm.sum()) > 0:
                    comoving_frac[sk].append(float(defs["comoving"][sm].mean()))
                else:
                    comoving_frac[sk].append(float("nan"))

            # QC equal-size (S vs T) and disjoint equal-size (S\T vs T\S)
            tm = defs["T"]
            kt = int(tm.sum())
            for sk, qk, k_s_name, k_t_name in (
                ("D1", "D1_vs_T", "Kp_D1_eq_T", "Kp_T_eq_D1"),
                ("D3", "D3_vs_T", "Kp_D3_eq_T", "Kp_T_eq_D3"),
            ):
                sm = defs[sk]
                ks = int(sm.sum())
                if ks > 0 and kt > 0:
                    k_eq = min(ks, kt)
                    keep_mat[i, INTV_INDEX[k_s_name]] = _truncate_by_d0(sm, d0, k_eq)
                    keep_mat[i, INTV_INDEX[k_t_name]] = _truncate_by_d0(tm, d0, k_eq)
                    qc_eq_ok[qk].append(True)
                else:
                    qc_eq_ok[qk].append(False)

            for sk, qk, k_s_name, k_t_name in (
                ("D1", "D1_noT", "Kp_D1_noT_eq", "Kp_T_noD1_eq"),
                ("D3", "D3_noT", "Kp_D3_noT_eq", "Kp_T_noD3_eq"),
            ):
                sm_only = defs[sk] & (~tm)
                tm_only = tm & (~defs[sk])
                kso, kto = int(sm_only.sum()), int(tm_only.sum())
                if kso > 0 and kto > 0:
                    k_eq = min(kso, kto)
                    keep_mat[i, INTV_INDEX[k_s_name]] = _truncate_by_d0(sm_only, d0, k_eq)
                    keep_mat[i, INTV_INDEX[k_t_name]] = _truncate_by_d0(tm_only, d0, k_eq)
                    qc_eq_ok[qk].append(True)
                else:
                    qc_eq_ok[qk].append(False)

        scene_keep_tensors.append({"keep_mat": keep_mat, "set_mat": set_mat})

    hard_arr = turning_hard_mask(np.stack(past_t_l, axis=0), np.stack(fut_t_l, axis=0))
    elig_arr = np.asarray(elig_l, dtype=bool)
    curv_arr = np.asarray(curv_l, dtype=np.float64)
    hy_elig = elig_arr & hard_arr
    hn_elig = elig_arr & (~hard_arr)

    # MC6, MC8, MC9 summary for fold
    mc6_cov: dict[str, Any] = {}
    mc8_qual: dict[str, Any] = {}
    mc9_unm: dict[str, Any] = {}
    for sk in (*MAIN_DEFS, "D3_15"):
        sz = np.asarray(set_sizes[sk], dtype=np.int64)
        unm = np.asarray(unmatchable[sk], dtype=bool)
        cov_hy = float((sz[hy_elig] > 0).mean() * 100.0) if np.any(hy_elig) else 0.0
        cov_all = float((sz[elig_arr] > 0).mean() * 100.0) if np.any(elig_arr) else 0.0
        mc6_cov[sk] = {
            "hard_yes_cov_pct": cov_hy,
            "hard_yes_low_cov_lt30": cov_hy < 30.0,
            "all_elig_cov_pct": cov_all,
            "hard_yes_nonempty_windows": int((sz[hy_elig] > 0).sum()),
            "hard_yes_elig_windows": int(hy_elig.sum()),
        }
        unm_hy = float(unm[hy_elig & (sz > 0)].mean() * 100.0) if np.any(hy_elig & (sz > 0)) else 0.0
        unm_all = float(unm[elig_arr & (sz > 0)].mean() * 100.0) if np.any(elig_arr & (sz > 0)) else 0.0
        mc9_unm[sk] = {
            "hard_yes_unmatchable_pct": unm_hy,
            "hard_yes_match_insufficient_gt20": unm_hy > 20.0,
            "all_elig_unmatchable_pct": unm_all,
        }
        if mc8_d0_s[sk]:
            sa = np.concatenate(mc8_d0_s[sk])
            ca = np.concatenate(mc8_d0_c[sk])
            med_s, med_c = float(np.median(sa)), float(np.median(ca))
            rel = abs(med_c - med_s) / max(med_s, 1e-8) * 100.0
            ks = ks_2samp(sa, ca)
            mc8_qual[sk] = {
                "d0_S_median_m": med_s,
                "d0_C_median_m": med_c,
                "median_rel_diff_pct": float(rel),
                "ks_stat": float(ks),
                "pass_le10_lt01": (rel <= 10.0) and (ks < 0.1),
            }
        else:
            mc8_qual[sk] = {"d0_S_median_m": None, "d0_C_median_m": None, "median_rel_diff_pct": None, "ks_stat": None, "pass_le10_lt01": False}

    # Overlap (Jaccard) across MAIN_DEFS + curvature-stratified D1/D1_ctrv vs D3
    jacc_all = {a: {} for a in MAIN_DEFS}
    jacc_hy = {a: {} for a in MAIN_DEFS}
    curv_med = float(np.median(curv_arr[hy_elig])) if np.any(hy_elig) else 0.0
    jacc_curv = {"median_curv_hard_yes": curv_med, "low_curv": {}, "high_curv": {}}

    inter_all = np.zeros((5, 5), dtype=np.int64)
    union_all = np.zeros((5, 5), dtype=np.int64)
    inter_hy = np.zeros((5, 5), dtype=np.int64)
    union_hy = np.zeros((5, 5), dtype=np.int64)
    inter_lc = np.zeros((2,), dtype=np.int64)  # D1 vs D3, D1_ctrv vs D3
    union_lc = np.zeros((2,), dtype=np.int64)
    inter_hc = np.zeros((2,), dtype=np.int64)
    union_hc = np.zeros((2,), dtype=np.int64)

    for c_idx, (s_idx, i, defs) in enumerate(per_target_defs):
        if not defs["eligible"]:
            continue
        masks5 = [defs[k] for k in MAIN_DEFS]
        is_hy = bool(hard_arr[c_idx])
        is_hc = is_hy and (curv_arr[c_idx] > curv_med)
        for a_i in range(5):
            for b_i in range(5):
                it = int((masks5[a_i] & masks5[b_i]).sum())
                un = int((masks5[a_i] | masks5[b_i]).sum())
                inter_all[a_i, b_i] += it
                union_all[a_i, b_i] += un
                if is_hy:
                    inter_hy[a_i, b_i] += it
                    union_hy[a_i, b_i] += un
        if is_hy:
            for idx_pair, sk in enumerate(("D1", "D1_ctrv")):
                it = int((defs[sk] & defs["D3"]).sum())
                un = int((defs[sk] | defs["D3"]).sum())
                if is_hc:
                    inter_hc[idx_pair] += it
                    union_hc[idx_pair] += un
                else:
                    inter_lc[idx_pair] += it
                    union_lc[idx_pair] += un

    for a_i, ka in enumerate(MAIN_DEFS):
        for b_i, kb in enumerate(MAIN_DEFS):
            jacc_all[ka][kb] = float(inter_all[a_i, b_i] / union_all[a_i, b_i]) if union_all[a_i, b_i] > 0 else None
            jacc_hy[ka][kb] = float(inter_hy[a_i, b_i] / union_hy[a_i, b_i]) if union_hy[a_i, b_i] > 0 else None

    for idx_pair, sk in enumerate(("D1", "D1_ctrv")):
        jacc_curv["low_curv"][f"{sk}_vs_D3"] = float(inter_lc[idx_pair] / union_lc[idx_pair]) if union_lc[idx_pair] > 0 else None
        jacc_curv["high_curv"][f"{sk}_vs_D3"] = float(inter_hc[idx_pair] / union_hc[idx_pair]) if union_hc[idx_pair] > 0 else None

    threat_dist = {}
    for sk in ("D1", "D3"):
        cs = threat_counts_s[sk]
        cc = threat_counts_c[sk]
        threat_dist[sk] = {
            "S_HML_pct": (cs / max(int(cs.sum()), 1) * 100.0).tolist(),
            "C_HML_pct": (cc / max(int(cc.sum()), 1) * 100.0).tolist(),
            "dth_exact_bin_match_pct": float(np.mean(dth_exact_rates[sk]) * 100.0) if dth_exact_rates[sk] else None,
        }

    return {
        "fold": fold,
        "scene_keep": scene_keep_tensors,
        "meta": {
            "wkeys": np.array(wkeys),
            "tracks": np.array(tracks),
            "recordings": np.array(recs),
            "n_other": np.array(n_other_l, dtype=np.int64),
            "eligible": elig_arr,
            "hard": hard_arr,
            "hard_yes_elig": hy_elig,
            "hard_no_elig": hn_elig,
            "curv": curv_arr,
            "set_sizes": {k: np.asarray(v, dtype=np.int64) for k, v in set_sizes.items()},
            "matched_ok": {k: np.asarray(v, dtype=bool) for k, v in matched_ok.items()},
            "comoving_frac": {k: np.asarray(v, dtype=np.float64) for k, v in comoving_frac.items()},
            "qc_eq_ok": {k: np.asarray(v, dtype=bool) for k, v in qc_eq_ok.items()},
        },
        "mc": {
            "total_windows": int(len(wkeys)),
            "eligible_windows": int(elig_arr.sum()),
            "hard_yes_eligible": int(hy_elig.sum()),
            "stationary_excluded_windows": int((~elig_arr & (np.asarray(n_other_l) > 0)).sum()),
            "mc6_coverage": mc6_cov,
            "mc8_match_quality": mc8_qual,
            "mc9_unmatchable": mc9_unm,
            "threat_dist_S_vs_C": threat_dist,
        },
        "overlap": {
            "jaccard_all_eligible": jacc_all,
            "jaccard_hard_yes": jacc_hy,
            "jaccard_by_curvature_hard_yes": jacc_curv,
        },
    }

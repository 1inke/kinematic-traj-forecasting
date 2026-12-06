"""Shared data reconstruction, feature extraction, CPA threat, and bootstrap utilities for EXP-SELF-AUDIT-2."""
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

import torch  # noqa: E402,F401  (import before numpy to avoid Windows MKL/OpenMP DLL init error)
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
P42_ROOT = ROOT / "EXP_ENC_REF_TOPP_20261203"
P43_ROOT = ROOT / "EXP_ANC_SUP_20261205"
P44_OUT = ROOT / "EXP_SELF_AUDIT_20261206" / "outputs"
OUT_ROOT = ROOT / "EXP_SELF_AUDIT2_20261206" / "outputs"
DATA_ROOT = Path("datasets/eth_ucy/labels")

if str(P42_ROOT / "source") not in sys.path:
    sys.path.insert(0, str(P42_ROOT / "source"))

from eth_ucy_untruncated import UntruncatedETHUCYDataset  # noqa: E402
from metrics_v21 import turning_hard_mask  # noqa: E402

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
P42_ARMS = ("full_tsa_L1", "M0_tsa_L1_p09", "M1_free_ste", "R_mirror_prior")
A4_P42_ARMS = ("full_tsa_L1", "M1_free_ste", "R_mirror_prior")
P43_A0_ARM = "M1_v22s_fixanc_M16"

DT = 0.4
OBS_LEN = 8
PRED_LEN = 12
BOOT_DRAWS = 2000
BOOT_SEED = 20261206
PRED_STEPS = np.arange(1, PRED_LEN + 1, dtype=np.float64) * DT  # [12]: 0.4 .. 4.8 s


class FilteredSceneDataset:
    def __init__(self, scenes: list[dict]) -> None:
        self.scenes = scenes
        self.scene_sizes = [sc["n_agents"] for sc in self.scenes]
        self.total_targets = int(sum(sc["n_targets"] for sc in self.scenes))

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, idx: int) -> dict:
        return self.scenes[idx]


def disable_win_throttling() -> None:
    """Disable Windows 11 EcoQoS background throttling using 64-bit HANDLE ctypes signatures."""
    if sys.platform != "win32":
        return
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass.restype = ctypes.c_int
    k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k32.SetProcessInformation.restype = ctypes.c_int
    hp = k32.GetCurrentProcess()
    r1 = k32.SetPriorityClass(hp, 0x00008000)  # ABOVE_NORMAL_PRIORITY_CLASS

    class _PPT(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_uint32), ("ControlMask", ctypes.c_uint32), ("StateMask", ctypes.c_uint32)]

    ppt = _PPT(1, 1, 0)
    r2 = k32.SetProcessInformation(hp, 4, ctypes.byref(ppt), ctypes.sizeof(ppt))
    print(f"WIN_QOS SetPriorityClass={r1} SetProcessInformation={r2}", flush=True)


def compute_local_frames_np(past: np.ndarray, eps_v: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of EncoderRefTopP/V22Spec compute_local_frames."""
    p_ref = past[:, -1, :].astype(np.float64)
    v_ref = (past[:, -1, :] - past[:, -2, :]).astype(np.float64)
    disp_fb = (past[:, -1, :] - past[:, 0, :]).astype(np.float64)
    nv = np.linalg.norm(v_ref, axis=-1)
    nd = np.linalg.norm(disp_fb, axis=-1)
    use_v = nv >= eps_v
    use_d = (~use_v) & (nd >= eps_v)

    heading = np.zeros_like(p_ref)
    heading[:, 0] = 1.0
    if np.any(use_d):
        heading[use_d] = disp_fb[use_d] / np.maximum(nd[use_d, None], 1e-6)
    if np.any(use_v):
        heading[use_v] = v_ref[use_v] / np.maximum(nv[use_v, None], 1e-6)

    cos_h = heading[:, 0]
    sin_h = heading[:, 1]
    r_mat = np.stack(
        (np.stack((cos_h, -sin_h), axis=-1), np.stack((sin_h, cos_h), axis=-1)),
        axis=-2,
    )
    return p_ref, r_mat


def ks_2samp(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(a)
    b = np.sort(b)
    all_v = np.concatenate((a, b))
    cdf_a = np.searchsorted(a, all_v, side="right") / max(len(a), 1)
    cdf_b = np.searchsorted(b, all_v, side="right") / max(len(b), 1)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def moving_heading_hist12(past: np.ndarray) -> tuple[np.ndarray, int, int]:
    """12-sector [-pi, pi] histogram over moving agents (same criterion as local frame heading)."""
    v_last = (past[:, -1, :] - past[:, -2, :]).astype(np.float64)
    disp_fb = (past[:, -1, :] - past[:, 0, :]).astype(np.float64)
    nv = np.linalg.norm(v_last, axis=-1)
    nd = np.linalg.norm(disp_fb, axis=-1)
    moving = (nv >= 0.05) | (nd >= 0.05)
    if not np.any(moving):
        return np.zeros((12,), dtype=np.float64), 0, int(len(past))
    vec = np.where((nv >= 0.05)[:, None], v_last, disp_fb)[moving]
    ang = np.arctan2(vec[:, 1], vec[:, 0])
    hist, _ = np.histogram(ang, bins=12, range=(-math.pi, math.pi))
    return hist.astype(np.float64), int(moving.sum()), int(len(past))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p_sum = float(p.sum())
    q_sum = float(q.sum())
    if p_sum <= 0.0 or q_sum <= 0.0:
        return float("nan")
    pn = p.astype(np.float64) / p_sum
    qn = q.astype(np.float64) / q_sum
    m = 0.5 * (pn + qn)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return 0.5 * _kl(pn, m) + 0.5 * _kl(qn, m)


def compute_velocities(past: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (v_last, v_rob3) in m/s for past [M, 8, 2]."""
    p64 = past.astype(np.float64)
    v_last = (p64[:, -1, :] - p64[:, -2, :]) / DT
    # Mean of last 3 step displacements divided by DT equals (p[-1] - p[-4]) / (3 * DT)
    v_rob3 = np.diff(p64[:, -4:, :], axis=1).mean(axis=1) / DT
    return v_last, v_rob3


def compute_cpa_for_target(
    p_i: np.ndarray,
    v_i: np.ndarray,
    p_nb: np.ndarray,
    v_nb: np.ndarray,
    fut_nb: np.ndarray | None = None,
    fut_nb_valid: np.ndarray | None = None,
) -> dict[str, float]:
    """Constant-velocity 1..12 step CPA against all neighbors plus optional donor true-future check."""
    if len(p_nb) == 0:
        out = {
            "tau": float("inf"),
            "t_cpa": float("nan"),
            "d0_min": float("inf"),
            "d0_jstar": float("inf"),
        }
        if fut_nb is not None:
            out["tau_gtfut_hybrid"] = float("inf")
            out["tau_gtfut_valid_only"] = float("inf")
        return out

    p_i_f = np.asarray(p_i, dtype=np.float64)
    v_i_f = np.asarray(v_i, dtype=np.float64)
    p_nb_f = np.asarray(p_nb, dtype=np.float64)
    v_nb_f = np.asarray(v_nb, dtype=np.float64)

    d0_all = np.linalg.norm(p_nb_f - p_i_f[None, :], axis=-1)
    d0_min = float(d0_all.min())

    # Broadcast [12, 2] for target and [M, 12, 2] for neighbors
    i_proj = p_i_f[None, :] + PRED_STEPS[:, None] * v_i_f[None, :]  # [12, 2]
    nb_proj = p_nb_f[:, None, :] + PRED_STEPS[None, :, None] * v_nb_f[:, None, :]  # [M, 12, 2]
    dists = np.linalg.norm(nb_proj - i_proj[None, :, :], axis=-1)  # [M, 12]

    flat_idx = int(np.argmin(dists))
    j_star, k_star = divmod(flat_idx, PRED_LEN)
    tau = float(dists[j_star, k_star])
    t_cpa = float(PRED_STEPS[k_star])
    d0_jstar = float(d0_all[j_star])

    out = {
        "tau": tau,
        "t_cpa": t_cpa,
        "d0_min": d0_min,
        "d0_jstar": d0_jstar,
    }
    if fut_nb is not None and fut_nb_valid is not None:
        valid = np.asarray(fut_nb_valid, dtype=bool)
        if np.any(valid):
            fut64 = np.asarray(fut_nb, dtype=np.float64)
            nb_hyb = np.where(valid[:, None, None], fut64, nb_proj)
            dists_hyb = np.linalg.norm(nb_hyb - i_proj[None, :, :], axis=-1)
            out["tau_gtfut_hybrid"] = float(dists_hyb.min())
            out["tau_gtfut_valid_only"] = float(dists_hyb[valid].min())
        else:
            out["tau_gtfut_hybrid"] = tau
            out["tau_gtfut_valid_only"] = float("inf")
    return out


def verify_mc_a1_3() -> dict[str, Any]:
    """MC-A1-3: verify CPA calculation against analytic formulas on head-on and oblique cases (< 1e-6)."""
    # Case 1: head-on pedestrians passing at t = 2.0 s (k=5) with lateral offset 0.5 m
    res1 = compute_cpa_for_target(
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([[4.0, 0.5]]),
        np.array([[-1.0, 0.0]]),
    )
    err1_d = abs(res1["tau"] - 0.5)
    err1_t = abs(res1["t_cpa"] - 2.0)

    # Case 2: oblique pair compared against exact closed-form discrete quadratic distances
    p_rel = np.array([3.0, -1.0], dtype=np.float64)
    v_rel = np.array([-0.7, 0.6], dtype=np.float64) - np.array([0.5, 0.2], dtype=np.float64)
    analytic_dists = np.sqrt(
        (p_rel[0] + PRED_STEPS * v_rel[0]) ** 2 + (p_rel[1] + PRED_STEPS * v_rel[1]) ** 2
    )
    k_exp = int(np.argmin(analytic_dists))
    d_exp = float(analytic_dists[k_exp])
    t_exp = float(PRED_STEPS[k_exp])
    res2 = compute_cpa_for_target(
        np.array([0.0, 0.0]),
        np.array([0.5, 0.2]),
        np.array([[3.0, -1.0]]),
        np.array([[-0.7, 0.6]]),
    )
    err2_d = abs(res2["tau"] - d_exp)
    err2_t = abs(res2["t_cpa"] - t_exp)
    max_err = max(err1_d, err1_t, err2_d, err2_t)
    passed = max_err < 1e-6
    assert passed, f"MC-A1-3 failed: max_err={max_err}"
    return {
        "pass": passed,
        "headon": {"tau": res1["tau"], "expected_tau": 0.5, "t_cpa": res1["t_cpa"], "expected_t_cpa": 2.0, "max_abs_err": max(err1_d, err1_t)},
        "oblique": {"tau": res2["tau"], "expected_tau": d_exp, "t_cpa": res2["t_cpa"], "expected_t_cpa": t_exp, "max_abs_err": max(err2_d, err2_t)},
        "max_abs_err": max_err,
    }


def canonical_split_meta(scenes: list[dict]) -> dict[str, Any]:
    """Identical canonical ordering and metadata to run_self_audit._canonical_split_meta."""
    wkeys: list[str] = []
    tracks: list[str] = []
    recs: list[str] = []
    ped_ids: list[int] = []
    t0s: list[int] = []
    n_others: list[int] = []
    has_enc: list[bool] = []
    target_refs: list[tuple[int, int]] = []

    for s_idx, sc in enumerate(scenes):
        fut = sc["future"]
        tmask = sc["target_mask"]
        pids = sc["ped_ids"]
        n_sc = int(sc["n_agents"])
        rec = str(sc["recording"])
        t0 = int(sc["frame_t0"])

        fut_d = None
        if n_sc > 1 and tmask.any():
            fut_f64 = fut.astype(np.float64)
            fut_d = np.linalg.norm(fut_f64[:, None] - fut_f64[None, :], axis=-1).min(axis=-1)

        for i in np.where(tmask)[0].tolist():
            ped_i = int(pids[i])
            wkeys.append(f"{rec}|{t0}|{ped_i}")
            tracks.append(f"{rec}|{ped_i}")
            recs.append(rec)
            ped_ids.append(ped_i)
            t0s.append(t0)
            n_others.append(n_sc - 1)
            target_refs.append((s_idx, i))
            if n_sc <= 1 or fut_d is None:
                has_enc.append(False)
            else:
                others = (np.arange(n_sc) != i) & tmask
                has_enc.append(bool(np.any(others & (fut_d[i] <= 1.0))))

    assert len(set(wkeys)) == len(wkeys), "Duplicate window_key in split!"
    return {
        "wkeys": np.array(wkeys),
        "wkey_to_canon": {k: idx for idx, k in enumerate(wkeys)},
        "tracks": np.array(tracks),
        "recordings": np.array(recs),
        "ped_ids": np.array(ped_ids, dtype=np.int64),
        "t0": np.array(t0s, dtype=np.int64),
        "n_other": np.array(n_others, dtype=np.int64),
        "has_encounter": np.array(has_enc, dtype=bool),
        "target_refs": target_refs,
    }


def _turning_angle_abs_sum(disp: np.ndarray) -> float:
    """Cumulative absolute signed heading change |sum_{t} dtheta_t| over observed steps."""
    # disp: [7, 2]
    total = 0.0
    norms = np.linalg.norm(disp, axis=-1)
    for t in range(1, len(disp)):
        if norms[t - 1] < 1e-4 or norms[t] < 1e-4:
            continue
        cross = float(disp[t - 1, 0] * disp[t, 1] - disp[t - 1, 1] * disp[t, 0])
        dot = float(disp[t - 1, 0] * disp[t, 0] + disp[t - 1, 1] * disp[t, 1])
        total += math.atan2(cross, dot)
    return abs(total)


def compute_obs_features_and_masks(scenes: list[dict], canon: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute all 9 subgroup masks (exact diagnose_encounter_subgroups match) + 10 A3 features + orig CPA."""
    n_tot = len(canon["wkeys"])
    past_all = np.zeros((n_tot, OBS_LEN, 2), dtype=np.float32)
    fut_all = np.zeros((n_tot, PRED_LEN, 2), dtype=np.float32)

    enc_all = np.zeros((n_tot,), dtype=bool)
    enc_near = np.zeros((n_tot,), dtype=bool)
    enc_app = np.zeros((n_tot,), dtype=bool)
    n_other_check = np.zeros((n_tot,), dtype=np.int64)

    v_mean = np.zeros((n_tot,), dtype=np.float64)
    v_last_mag = np.zeros((n_tot,), dtype=np.float64)
    curv = np.zeros((n_tot,), dtype=np.float64)
    acc = np.zeros((n_tot,), dtype=np.float64)
    d_nn = np.full((n_tot,), np.inf, dtype=np.float64)
    tau_orig = np.full((n_tot,), np.inf, dtype=np.float64)
    t_cpa_orig = np.full((n_tot,), np.nan, dtype=np.float64)
    tau_orig_rob3 = np.full((n_tot,), np.inf, dtype=np.float64)
    t_cpa_orig_rob3 = np.full((n_tot,), np.nan, dtype=np.float64)
    n_2m = np.zeros((n_tot,), dtype=np.int64)
    rv_k3 = np.zeros((n_tot,), dtype=np.float64)

    # Precompute velocities per scene once
    scene_vels = [compute_velocities(sc["past"]) for sc in scenes]

    c_idx = 0
    for s_idx, sc in enumerate(scenes):
        past = sc["past"]
        fut = sc["future"]
        tmask = sc["target_mask"]
        n_sc = int(sc["n_agents"])
        v_l_sc, v_r3_sc = scene_vels[s_idx]
        p_t0 = past[:, -1, :].astype(np.float64)

        fut_d = curr_d = None
        if n_sc > 1 and tmask.any():
            f64 = fut.astype(np.float64)
            fut_d = np.linalg.norm(f64[:, None] - f64[None, :], axis=-1).min(axis=-1)
            curr_d = np.linalg.norm(p_t0[:, None] - p_t0[None, :], axis=-1)

        for i in np.where(tmask)[0].tolist():
            past_all[c_idx] = past[i]
            fut_all[c_idx] = fut[i]
            n_other_check[c_idx] = n_sc - 1

            pi64 = past[i].astype(np.float64)
            disp = np.diff(pi64, axis=0)  # [7, 2]
            step_spds = np.linalg.norm(disp, axis=-1) / DT
            v_mean[c_idx] = float(step_spds.mean())
            v_last_mag[c_idx] = float(step_spds[-1])
            curv[c_idx] = _turning_angle_abs_sum(disp)
            first4 = float(step_spds[:4].mean())
            last3 = float(step_spds[4:].mean())
            acc[c_idx] = float(math.log((last3 + 0.05) / (first4 + 0.05)))

            if n_sc > 1:
                others_all = np.arange(n_sc) != i
                d_to_nb = curr_d[i, others_all] if curr_d is not None else np.linalg.norm(p_t0[others_all] - p_t0[i][None, :], axis=-1)
                d_nn[c_idx] = float(d_to_nb.min())
                n_2m[c_idx] = int(np.sum(d_to_nb <= 2.0))

                k_near = min(3, len(d_to_nb))
                nn_idx = np.argpartition(d_to_nb, k_near - 1)[:k_near]
                rv = np.linalg.norm(v_l_sc[others_all][nn_idx] - v_l_sc[i][None, :], axis=-1)
                rv_k3[c_idx] = float(rv.mean())

                cpa_l = compute_cpa_for_target(p_t0[i], v_l_sc[i], p_t0[others_all], v_l_sc[others_all])
                cpa_r = compute_cpa_for_target(p_t0[i], v_r3_sc[i], p_t0[others_all], v_r3_sc[others_all])
                tau_orig[c_idx] = cpa_l["tau"]
                t_cpa_orig[c_idx] = cpa_l["t_cpa"]
                tau_orig_rob3[c_idx] = cpa_r["tau"]
                t_cpa_orig_rob3[c_idx] = cpa_r["t_cpa"]

                if fut_d is not None and curr_d is not None:
                    others_tm = others_all & tmask
                    hit_fut = others_tm & (fut_d[i] <= 1.0)
                    e_all = bool(np.any(hit_fut))
                    e_app = bool(np.any(hit_fut & (curr_d[i] > 1.5)))
                    enc_all[c_idx] = e_all
                    enc_app[c_idx] = e_app
                    enc_near[c_idx] = e_all and (not e_app)
            c_idx += 1

    assert c_idx == n_tot
    no = canon["n_other"]
    ns = no > 0
    hard = turning_hard_mask(past_all, fut_all)

    return {
        "n_other_check": n_other_check,
        "ns": ns,
        "enc_all": enc_all,
        "enc_yes": ns & enc_all,
        "enc_no": ns & (~enc_all),
        "enc_near_only": ns & enc_near,
        "enc_approach_gt15": ns & enc_app,
        "enc_approach_and_hard": ns & enc_app & hard,
        "hard_yes": ns & hard,
        "hard_no": ns & (~hard),
        "slow_le05": ns & (v_mean <= 0.5),
        "fast_gt13": ns & (v_mean > 1.3),
        "v_mean": v_mean,
        "v_last": v_last_mag,
        "curv": curv,
        "acc": acc,
        "n_other": no.astype(np.float64),
        "d_nn": d_nn,
        "tau_orig": tau_orig,
        "t_cpa_orig": t_cpa_orig,
        "tau_orig_rob3": tau_orig_rob3,
        "t_cpa_orig_rob3": t_cpa_orig_rob3,
        "n_2m": n_2m.astype(np.float64),
        "rv_k3": rv_k3,
    }


def reconstruct_i2_with_futures(
    target_scenes: list[dict],
    donor_scenes: list[dict],
    canon_meta: dict[str, Any],
    *,
    mode: str,
    seed: int = 2026,
    min_dt: int = 20,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any], np.ndarray]:
    """RNG-identical reconstruction of I2a/I2b giving swap CPA threats (v_last, v_rob3, gtfut) and moving heading hist."""
    rng = np.random.default_rng(seed)

    tgt_frames = [compute_local_frames_np(sc["past"]) for sc in target_scenes]
    dn_frames = [compute_local_frames_np(sc["past"]) for sc in donor_scenes]
    tgt_vels = [compute_velocities(sc["past"]) for sc in target_scenes]

    by_n: dict[int, list[int]] = {}
    for d_idx, sc in enumerate(donor_scenes):
        if sc["n_agents"] > 1:
            by_n.setdefault(int(sc["n_agents"]), []).append(d_idx)

    n_targets = len(canon_meta["wkeys"])
    conflicts = np.zeros((n_targets,), dtype=bool)
    tau_swap = np.full((n_targets,), np.inf, dtype=np.float64)
    t_cpa_swap = np.full((n_targets,), np.nan, dtype=np.float64)
    d0_min_swap = np.full((n_targets,), np.inf, dtype=np.float64)
    d0_jstar_swap = np.full((n_targets,), np.inf, dtype=np.float64)
    tau_swap_rob3 = np.full((n_targets,), np.inf, dtype=np.float64)
    tau_swap_gtfut_hyb = np.full((n_targets,), np.inf, dtype=np.float64)
    tau_swap_gtfut_val = np.full((n_targets,), np.inf, dtype=np.float64)
    has_any_valid_fut = np.zeros((n_targets,), dtype=bool)
    valid_fut_frac = np.zeros((n_targets,), dtype=np.float64)

    h_swap = np.zeros((12,), dtype=np.float64)
    h_swap_mov = 0
    h_swap_tot = 0

    exact_cnt = tol_cnt = diff_rec_cnt = non_solo_cnt = 0
    mc5_max_diff = 0.0
    orig_nn: list[float] = []
    swap_nn: list[float] = []
    orig_all: list[np.ndarray] = []
    swap_all: list[np.ndarray] = []

    for c_idx, (s_idx, i) in enumerate(canon_meta["target_refs"]):
        sc = target_scenes[s_idx]
        n_sc = int(sc["n_agents"])
        rec = str(sc["recording"])
        t0 = int(sc["frame_t0"])
        tpid = int(sc["ped_ids"][i])
        past_i = sc["past"][i].copy()
        if n_sc <= 1:
            continue

        non_solo_cnt += 1
        tol = max(1, int(math.floor(0.10 * (n_sc - 1))))

        def _ok(d_idx: int) -> bool:
            dsc = donor_scenes[d_idx]
            if dsc["recording"] != rec:
                return True
            if mode == "I2b":
                return False
            return abs(int(dsc["frame_t0"]) - t0) >= min_dt and (tpid not in dsc["ped_ids"])

        ep_all = by_n.get(n_sc, [])
        ep_diff = [d for d in ep_all if donor_scenes[d]["recording"] != rec]
        if mode == "I2b":
            ep = ep_diff
        else:
            ep = ep_diff if ep_diff else [d for d in ep_all if _ok(d)]

        if ep:
            exact_cnt += 1
            tol_cnt += 1
            donor_idx = ep[int(rng.integers(len(ep)))]
        else:
            best_df = None
            near_cands: list[int] = []
            for n_d, d_idxs in by_n.items():
                df = abs(n_d - n_sc)
                cs = [d for d in d_idxs if _ok(d)]
                if not cs:
                    continue
                if best_df is None or df < best_df:
                    best_df = df
                    near_cands = cs
                elif df == best_df:
                    near_cands.extend(cs)
            assert near_cands, f"No valid donor for target {rec}|{t0}|{tpid} mode={mode}"
            if best_df is not None and best_df <= tol:
                tol_cnt += 1
            donor_idx = near_cands[int(rng.integers(len(near_cands)))]

        dsc = donor_scenes[donor_idx]
        if dsc["recording"] != rec:
            diff_rec_cnt += 1

        r_idx = int(rng.integers(dsc["n_agents"]))
        p_r, R_r = dn_frames[donor_idx][0][r_idx], dn_frames[donor_idx][1][r_idx]
        p_i, R_i = tgt_frames[s_idx][0][i], tgt_frames[s_idx][1][i]

        d_past = dsc["past"]
        nb_mask = np.arange(dsc["n_agents"]) != r_idx
        d_nb_past = d_past[nb_mask].astype(np.float64)
        rel_r = np.einsum("ji,mtj->mti", R_r, d_nb_past - p_r[None, None, :])
        nb_world = (np.einsum("ij,mtj->mti", R_i, rel_r) + p_i[None, None, :]).astype(np.float32)

        # Rigid transform donor true future for §8 robustness check
        d_nb_fut = dsc["future"][nb_mask].astype(np.float64)
        d_nb_fut_val = dsc["target_mask"][nb_mask].astype(bool)
        rel_f = np.einsum("ji,mtj->mti", R_r, d_nb_fut - p_r[None, None, :])
        nb_fut_world = np.einsum("ij,mtj->mti", R_i, rel_f) + p_i[None, None, :]

        mc5_max_diff = max(mc5_max_diff, float(np.max(np.abs(past_i - sc["past"][i]))))
        d_orig = np.linalg.norm(
            np.delete(sc["past"][:, -1], i, axis=0).astype(np.float64) - sc["past"][i, -1].astype(np.float64)[None, :],
            axis=-1,
        )
        d_swap = np.linalg.norm(nb_world[:, -1].astype(np.float64) - past_i[-1].astype(np.float64)[None, :], axis=-1)
        orig_nn.append(float(d_orig.min()))
        swap_nn.append(float(d_swap.min()))
        orig_all.append(d_orig)
        swap_all.append(d_swap)
        if float(d_swap.min()) < 0.3:
            conflicts[c_idx] = True

        # Heading histogram (moving swapped neighbors)
        hh, hm, ht = moving_heading_hist12(nb_world)
        h_swap += hh
        h_swap_mov += hm
        h_swap_tot += ht

        # Swap CPA threat (v_last, v_rob3, and donor future check)
        v_nb_l, v_nb_r3 = compute_velocities(nb_world)
        v_i_l = tgt_vels[s_idx][0][i]
        v_i_r3 = tgt_vels[s_idx][1][i]
        p_nb64 = nb_world[:, -1].astype(np.float64)
        p_i64 = past_i[-1].astype(np.float64)

        cpa_l = compute_cpa_for_target(p_i64, v_i_l, p_nb64, v_nb_l, fut_nb=nb_fut_world, fut_nb_valid=d_nb_fut_val)
        cpa_r = compute_cpa_for_target(p_i64, v_i_r3, p_nb64, v_nb_r3)
        tau_swap[c_idx] = cpa_l["tau"]
        t_cpa_swap[c_idx] = cpa_l["t_cpa"]
        d0_min_swap[c_idx] = cpa_l["d0_min"]
        d0_jstar_swap[c_idx] = cpa_l["d0_jstar"]
        tau_swap_rob3[c_idx] = cpa_r["tau"]
        tau_swap_gtfut_hyb[c_idx] = cpa_l["tau_gtfut_hybrid"]
        tau_swap_gtfut_val[c_idx] = cpa_l["tau_gtfut_valid_only"]
        has_any_valid_fut[c_idx] = bool(np.any(d_nb_fut_val))
        valid_fut_frac[c_idx] = float(d_nb_fut_val.mean())

    orig_nn_arr = np.asarray(orig_nn, dtype=np.float64)
    swap_nn_arr = np.asarray(swap_nn, dtype=np.float64)
    med_o = float(np.median(orig_nn_arr))
    med_s = float(np.median(swap_nn_arr))
    med_rel_diff = abs(med_s - med_o) / max(med_o, 1e-8)
    ks_stat = ks_2samp(np.concatenate(orig_all), np.concatenate(swap_all))
    mc_stats = {
        "mode": mode,
        "non_solo_targets": int(non_solo_cnt),
        "mc5_max_abs_diff": float(mc5_max_diff),
        "mc6_exact_pct": float(exact_cnt / max(non_solo_cnt, 1) * 100.0),
        "mc6_within_tol_pct": float(tol_cnt / max(non_solo_cnt, 1) * 100.0),
        "mc7_orig_nn_median_m": med_o,
        "mc7_swap_nn_median_m": med_s,
        "mc7_nn_median_rel_diff_pct": float(med_rel_diff * 100.0),
        "mc7_ks_stat": float(ks_stat),
        "mc8_diff_recording_pct": float(diff_rec_cnt / max(non_solo_cnt, 1) * 100.0),
        "conflict_lt_03m_pct": float(conflicts.sum() / max(non_solo_cnt, 1) * 100.0),
        "conflict_lt_03m_count": int(conflicts.sum()),
        "moving_nb_pct": float(h_swap_mov / max(h_swap_tot, 1) * 100.0),
    }
    feat_dict = {
        "tau": tau_swap,
        "t_cpa": t_cpa_swap,
        "d0_min": d0_min_swap,
        "d0_jstar": d0_jstar_swap,
        "tau_rob3": tau_swap_rob3,
        "tau_gtfut_hyb": tau_swap_gtfut_hyb,
        "tau_gtfut_val": tau_swap_gtfut_val,
        "has_valid_fut": has_any_valid_fut,
        "valid_fut_frac": valid_fut_frac,
    }
    return feat_dict, conflicts, mc_stats, h_swap


def build_i3_dataset_and_mc(
    target_scenes: list[dict],
    canon_meta: dict[str, Any],
    *,
    i2a_heading_hist: np.ndarray | None = None,
    seed: int = 2027,
    min_dt: int = 25,
) -> tuple[FilteredSceneDataset, dict[str, np.ndarray], dict[str, Any]]:
    """Construct A4 same-place different-time (I3) scenes in world coordinates + MC-I3-1..8 + I3 CPA."""
    rng = np.random.default_rng(seed)

    by_rec: dict[str, list[dict[str, Any]]] = {}
    for d_idx, sc in enumerate(target_scenes):
        by_rec.setdefault(str(sc["recording"]), []).append(
            {
                "idx": d_idx,
                "t0": int(sc["frame_t0"]),
                "n_agents": int(sc["n_agents"]),
                "pids": set(sc["ped_ids"].tolist()),
                "pos_last": sc["past"][:, -1].astype(np.float64),
            }
        )

    tgt_vels = [compute_velocities(sc["past"]) for sc in target_scenes]
    scene_nb_vels = [compute_velocities(sc["past"]) for sc in target_scenes]

    n_targets = len(canon_meta["wkeys"])
    exact_match = np.zeros((n_targets,), dtype=bool)
    within_tol = np.zeros((n_targets,), dtype=bool)
    conflicts = np.zeros((n_targets,), dtype=bool)
    d_nn_i3 = np.full((n_targets,), np.inf, dtype=np.float64)
    d_nn_orig_arr = np.full((n_targets,), np.inf, dtype=np.float64)
    tau_i3 = np.full((n_targets,), np.inf, dtype=np.float64)
    t_cpa_i3 = np.full((n_targets,), np.nan, dtype=np.float64)
    d0_jstar_i3 = np.full((n_targets,), np.inf, dtype=np.float64)
    tau_i3_rob3 = np.full((n_targets,), np.inf, dtype=np.float64)

    i3_scenes: list[dict] = []
    non_solo_cnt = exact_cnt = tol_cnt = pid_overlap_cnt = dt_fail_cnt = 0
    mc_i3_1_max_diff = 0.0
    orig_nn: list[float] = []
    swap_nn: list[float] = []
    orig_all: list[np.ndarray] = []
    swap_all: list[np.ndarray] = []
    h_orig = np.zeros((12,), dtype=np.float64)
    h_i3 = np.zeros((12,), dtype=np.float64)
    h_orig_mov = h_orig_tot = h_i3_mov = h_i3_tot = 0

    for c_idx, (s_idx, i) in enumerate(canon_meta["target_refs"]):
        sc = target_scenes[s_idx]
        n_sc = int(sc["n_agents"])
        rec = str(sc["recording"])
        t0 = int(sc["frame_t0"])
        tpid = int(sc["ped_ids"][i])
        past_i = sc["past"][i].copy()

        if n_sc <= 1:
            i3_scenes.append(
                {
                    "past": past_i[None, :, :],
                    "future": sc["future"][i : i + 1].copy(),
                    "avail_mask": np.ones((1, OBS_LEN), dtype=bool),
                    "target_mask": np.array([True], dtype=bool),
                    "ped_ids": np.array([tpid], dtype=np.int64),
                    "frame_t0": t0,
                    "recording": rec,
                    "n_agents": 1,
                    "n_targets": 1,
                }
            )
            continue

        non_solo_cnt += 1
        n_i = n_sc - 1
        tol = max(1, int(math.floor(0.10 * n_i)))
        orig_pids = set(sc["ped_ids"].tolist())
        pool = [c for c in by_rec[rec] if abs(c["t0"] - t0) >= min_dt and c["pids"].isdisjoint(orig_pids)]
        assert pool, f"No valid I3 donor in {rec} t0={t0}"

        ex_cands = [c for c in pool if c["n_agents"] == n_i]
        if ex_cands:
            cands = ex_cands
            exact_cnt += 1
            tol_cnt += 1
            exact_match[c_idx] = True
            within_tol[c_idx] = True
        else:
            tol_cands = [c for c in pool if abs(c["n_agents"] - n_i) <= tol]
            if tol_cands:
                cands = tol_cands
                tol_cnt += 1
                within_tol[c_idx] = True
            else:
                min_df = min(abs(c["n_agents"] - n_i) for c in pool)
                cands = [c for c in pool if abs(c["n_agents"] - n_i) == min_df]

        p_all = sc["past"][:, -1].astype(np.float64)
        pi64 = p_all[i]
        d_orig = np.linalg.norm(np.delete(p_all, i, axis=0) - pi64[None, :], axis=-1)
        dnn_o = float(d_orig.min())
        d_nn_orig_arr[c_idx] = dnn_o

        diffs = [abs(float(np.linalg.norm(c["pos_last"] - pi64[None, :], axis=-1).min()) - dnn_o) for c in cands]
        md = min(diffs)
        best = [cands[k] for k, dv in enumerate(diffs) if abs(dv - md) <= 1e-9]
        chosen = best[int(rng.integers(len(best)))]
        dsc = target_scenes[chosen["idx"]]

        if not set(dsc["ped_ids"].tolist()).isdisjoint(orig_pids):
            pid_overlap_cnt += 1
        if abs(int(dsc["frame_t0"]) - t0) < min_dt:
            dt_fail_cnt += 1

        # World coordinates preserved without rotation or translation
        nb_world = dsc["past"].copy()
        new_past = np.concatenate((past_i[None, :, :], nb_world), axis=0)
        mc_i3_1_max_diff = max(mc_i3_1_max_diff, float(np.max(np.abs(new_past[0] - sc["past"][i]))))

        d_swap = np.linalg.norm(nb_world[:, -1].astype(np.float64) - pi64[None, :], axis=-1)
        dnn_s = float(d_swap.min())
        d_nn_i3[c_idx] = dnn_s
        orig_nn.append(dnn_o)
        swap_nn.append(dnn_s)
        orig_all.append(d_orig)
        swap_all.append(d_swap)
        if dnn_s < 0.3:
            conflicts[c_idx] = True

        # Heading histograms (moving neighbors, world coords)
        ho, hom, hot = moving_heading_hist12(np.delete(sc["past"], i, axis=0))
        hi, him, hit = moving_heading_hist12(nb_world)
        h_orig += ho
        h_orig_mov += hom
        h_orig_tot += hot
        h_i3 += hi
        h_i3_mov += him
        h_i3_tot += hit

        # I3 CPA threat
        v_nb_l, v_nb_r3 = scene_nb_vels[chosen["idx"]]
        v_i_l = tgt_vels[s_idx][0][i]
        v_i_r3 = tgt_vels[s_idx][1][i]
        cpa_l = compute_cpa_for_target(pi64, v_i_l, nb_world[:, -1].astype(np.float64), v_nb_l)
        cpa_r = compute_cpa_for_target(pi64, v_i_r3, nb_world[:, -1].astype(np.float64), v_nb_r3)
        tau_i3[c_idx] = cpa_l["tau"]
        t_cpa_i3[c_idx] = cpa_l["t_cpa"]
        d0_jstar_i3[c_idx] = cpa_l["d0_jstar"]
        tau_i3_rob3[c_idx] = cpa_r["tau"]

        n_new = new_past.shape[0]
        new_fut = np.zeros((n_new, PRED_LEN, 2), dtype=np.float32)
        new_fut[0] = sc["future"][i]
        new_tmask = np.zeros((n_new,), dtype=bool)
        new_tmask[0] = True
        new_pids = np.zeros((n_new,), dtype=np.int64)
        new_pids[0] = tpid
        new_pids[1:] = dsc["ped_ids"].astype(np.int64)

        i3_scenes.append(
            {
                "past": new_past,
                "future": new_fut,
                "avail_mask": np.ones((n_new, OBS_LEN), dtype=bool),
                "target_mask": new_tmask,
                "ped_ids": new_pids,
                "frame_t0": t0,
                "recording": rec,
                "n_agents": int(n_new),
                "n_targets": 1,
            }
        )

    med_o = float(np.median(orig_nn))
    med_s = float(np.median(swap_nn))
    med_rel = abs(med_s - med_o) / max(med_o, 1e-8) * 100.0
    ks_val = ks_2samp(np.concatenate(orig_all), np.concatenate(swap_all))
    js_i3 = js_divergence(h_i3, h_orig)
    js_i2a = js_divergence(i2a_heading_hist, h_orig) if i2a_heading_hist is not None else float("nan")
    exact_pct = float(exact_cnt / max(non_solo_cnt, 1) * 100.0)
    tol_pct = float(tol_cnt / max(non_solo_cnt, 1) * 100.0)
    conf_pct = float(conflicts.sum() / max(non_solo_cnt, 1) * 100.0)

    mc = {
        "non_solo_targets": int(non_solo_cnt),
        "mc_i3_1_max_abs_diff": float(mc_i3_1_max_diff),
        "mc_i3_1_pass": mc_i3_1_max_diff == 0.0,
        "mc_i3_2_exact_pct": exact_pct,
        "mc_i3_2_within_tol_pct": tol_pct,
        "mc_i3_2_pass_90": exact_pct >= 90.0,
        "mc_i3_2_reliable_ge80": exact_pct >= 80.0,
        "mc_i3_2_flag": "OK" if exact_pct >= 90.0 else ("LOW_90_80" if exact_pct >= 80.0 else "I3 不可靠"),
        "mc_i3_3_orig_nn_median_m": med_o,
        "mc_i3_3_i3_nn_median_m": med_s,
        "mc_i3_3_nn_median_rel_diff_pct": float(med_rel),
        "mc_i3_3_pass_le20": med_rel <= 20.0,
        "mc_i3_4_ks_stat": float(ks_val),
        "mc_i3_4_pass_lt01": ks_val < 0.1,
        "mc_i3_5_pid_overlap_count": int(pid_overlap_cnt),
        "mc_i3_5_pass": pid_overlap_cnt == 0,
        "mc_i3_6_dt_fail_count": int(dt_fail_cnt),
        "mc_i3_6_pass": dt_fail_cnt == 0,
        "mc_i3_7_js_i3": float(js_i3),
        "mc_i3_7_js_i2a": float(js_i2a),
        "mc_i3_7_pass": bool(js_i3 < js_i2a) if i2a_heading_hist is not None else True,
        "mc_i3_7_orig_moving_nb_pct": float(h_orig_mov / max(h_orig_tot, 1) * 100.0),
        "mc_i3_7_i3_moving_nb_pct": float(h_i3_mov / max(h_i3_tot, 1) * 100.0),
        "mc_i3_8_conflict_lt03m_count": int(conflicts.sum()),
        "mc_i3_8_conflict_lt03m_pct": conf_pct,
        "mc_i3_8_needs_sensitivity_gt5": conf_pct > 5.0,
        "note_matching": "Matched donor['n_agents'] == n_i (original n_sc - 1) so I3 scene has exact n_other = n_i and total n_agents = n_i + 1.",
    }
    feat = {
        "exact_match": exact_match,
        "within_tol": within_tol,
        "conflict": conflicts,
        "d_nn_i3": d_nn_i3,
        "d_nn_orig": d_nn_orig_arr,
        "tau_i3": tau_i3,
        "t_cpa_i3": t_cpa_i3,
        "d0_jstar_i3": d0_jstar_i3,
        "tau_i3_rob3": tau_i3_rob3,
    }
    return FilteredSceneDataset(i3_scenes), feat, mc


def threat_bin_masks(tau: np.ndarray, base_mask: np.ndarray) -> dict[str, np.ndarray]:
    """H: tau <= 1.0, M: 1.0 < tau <= 2.5, L: tau > 2.5 (finite or inf)."""
    return {
        "H": base_mask & (tau <= 1.0),
        "M": base_mask & (tau > 1.0) & (tau <= 2.5),
        "L": base_mask & (tau > 2.5),
    }


def _cluster_boot_counts(tracks: np.ndarray, n_boot: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    units, inv = np.unique(tracks, return_inverse=True)
    rng = np.random.default_rng(seed)
    sel = rng.integers(len(units), size=(n_boot, len(units)), dtype=np.int32)
    counts = np.zeros((n_boot, len(units)), dtype=np.int32)
    np.add.at(counts, (np.arange(n_boot)[:, None], sel), 1)
    return units, inv, counts


def _top10_shares(tracks: np.ndarray, diff_vec: np.ndarray) -> tuple[float, float]:
    units, inv = np.unique(tracks, return_inverse=True)
    win_c = np.bincount(inv, minlength=len(units)).astype(np.float64)
    abs_d_c = np.bincount(inv, weights=np.abs(diff_vec), minlength=len(units)).astype(np.float64)
    top_win = float(np.sort(win_c)[::-1][:10].sum() / max(float(win_c.sum()), 1.0) * 100.0)
    tot_abs = float(abs_d_c.sum())
    top_abs = float(np.sort(abs_d_c)[::-1][:10].sum() / tot_abs * 100.0) if tot_abs > 1e-12 else 0.0
    return top_win, top_abs


def boot_pair_delta(
    tracks: np.ndarray,
    v0_mean: np.ndarray,
    vx_mean: np.ndarray,
    v0_seeds: list[np.ndarray],
    vx_seeds: list[np.ndarray],
    mask: np.ndarray,
    *,
    is_pp: bool = False,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Compute Delta = intv - base (m or pp) + relative SV (%) with track-clustered bootstrap 95% CI."""
    w_cnt = int(mask.sum())
    if w_cnt == 0:
        return {"windows": 0, "tracks": 0, "underpowered": True}

    tr = tracks[mask]
    v0 = v0_mean[mask].astype(np.float64)
    vx = vx_mean[mask].astype(np.float64)
    n_tracks = int(len(np.unique(tr)))
    top10_w, top10_d = _top10_shares(tr, vx - v0)

    _, inv, counts = _cluster_boot_counts(tr, n_boot=BOOT_DRAWS, seed=boot_seed)
    n_u = counts.shape[1]
    c0 = np.bincount(inv, weights=v0, minlength=n_u)
    cx = np.bincount(inv, weights=vx, minlength=n_u)
    cn = np.bincount(inv, minlength=n_u).astype(np.float64)
    tot_n = np.maximum(counts @ cn, 1.0)
    m0_b = (counts @ c0) / tot_n
    mx_b = (counts @ cx) / tot_n

    if is_pp:
        delta_b = (mx_b - m0_b) * 100.0
        sv_b = delta_b
    else:
        delta_b = mx_b - m0_b
        sv_b = delta_b / np.maximum(m0_b, 1e-12) * 100.0

    lo_d, hi_d = np.quantile(delta_b, [0.025, 0.975])
    lo_s, hi_s = np.quantile(sv_b, [0.025, 0.975])

    seed_deltas = []
    seed_svs = []
    for s0, sx in zip(v0_seeds, vx_seeds):
        a0 = float(s0[mask].astype(np.float64).mean())
        ax = float(sx[mask].astype(np.float64).mean())
        if is_pp:
            d = (ax - a0) * 100.0
            seed_deltas.append(d)
            seed_svs.append(d)
        else:
            d = ax - a0
            seed_deltas.append(d)
            seed_svs.append(d / max(a0, 1e-12) * 100.0)

    base_m = float(v0.mean())
    intv_m = float(vx.mean())
    delta_point = (intv_m - base_m) * 100.0 if is_pp else (intv_m - base_m)
    sv_point = float(np.mean(seed_svs))

    pos_cnt = sum(1 for d in seed_deltas if d > 0.0)
    neg_cnt = sum(1 for d in seed_deltas if d < 0.0)
    return {
        "windows": w_cnt,
        "tracks": n_tracks,
        "underpowered": n_tracks < 20,
        "top10_win_share_pct": top10_w,
        "top10_abs_delta_share_pct": top10_d,
        "base_mean": base_m,
        "intv_mean": intv_m,
        "delta": float(delta_point),
        "ci95_delta": [float(lo_d), float(hi_d)],
        "sv_pct": sv_point,
        "sv_pooled_pct": float(delta_point) if is_pp else float((intv_m - base_m) / max(base_m, 1e-12) * 100.0),
        "ci95_sv_pct": [float(lo_s), float(hi_s)],
        "by_seed_delta": [float(x) for x in seed_deltas],
        "seed_pos_cnt": int(pos_cnt),
        "seed_neg_cnt": int(neg_cnt),
        "seed_consistent_cnt": int(max(pos_cnt, neg_cnt)),
    }


def boot_macro_delta(
    fold_entries: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray]],
    *,
    is_pp: bool = False,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Equal-weight macro average across fold_entries: (fold, tracks, v0_mean, vx_mean, v0_seeds, vx_seeds, mask)."""
    valid_entries = [e for e in fold_entries if int(e[6].sum()) > 0]
    k = len(valid_entries)
    if k == 0:
        return {"folds_used": [], "windows": 0, "tracks": 0}

    m0_boots = []
    mx_boots = []
    d_boots = []
    per_seed_d = [[] for _ in range(len(valid_entries[0][4]))]
    per_seed_m0 = [[] for _ in range(len(valid_entries[0][4]))]
    per_seed_mx = [[] for _ in range(len(valid_entries[0][4]))]
    tot_w = 0
    tot_tr = 0
    for idx, (fold, tracks, v0_m, vx_m, v0_s, vx_s, mask) in enumerate(valid_entries):
        tot_w += int(mask.sum())
        tr = tracks[mask]
        tot_tr += int(len(np.unique(tr)))
        v0 = v0_m[mask].astype(np.float64)
        vx = vx_m[mask].astype(np.float64)
        _, inv, counts = _cluster_boot_counts(tr, n_boot=BOOT_DRAWS, seed=boot_seed + idx * 17)
        n_u = counts.shape[1]
        c0 = np.bincount(inv, weights=v0, minlength=n_u)
        cx = np.bincount(inv, weights=vx, minlength=n_u)
        cn = np.bincount(inv, minlength=n_u).astype(np.float64)
        tot_n = np.maximum(counts @ cn, 1.0)
        mb0 = (counts @ c0) / tot_n
        mbx = (counts @ cx) / tot_n
        m0_boots.append(mb0)
        mx_boots.append(mbx)
        d_boots.append((mbx - mb0) * 100.0 if is_pp else (mbx - mb0))
        for si, (s0, sx) in enumerate(zip(v0_s, vx_s)):
            a0 = float(s0[mask].astype(np.float64).mean())
            ax = float(sx[mask].astype(np.float64).mean())
            per_seed_m0[si].append(a0)
            per_seed_mx[si].append(ax)
            per_seed_d[si].append((ax - a0) * 100.0 if is_pp else (ax - a0))

    m0_mac_b = np.mean(np.stack(m0_boots, axis=0), axis=0)
    mx_mac_b = np.mean(np.stack(mx_boots, axis=0), axis=0)
    d_mac_b = np.mean(np.stack(d_boots, axis=0), axis=0)
    sv_mac_b = d_mac_b if is_pp else (d_mac_b / np.maximum(m0_mac_b, 1e-12) * 100.0)

    seed_d = [float(np.mean(xs)) for xs in per_seed_d]
    seed_m0 = [float(np.mean(xs)) for xs in per_seed_m0]
    seed_mx = [float(np.mean(xs)) for xs in per_seed_mx]
    seed_sv = seed_d if is_pp else [(mx - m0) / max(m0, 1e-12) * 100.0 for m0, mx in zip(seed_m0, seed_mx)]
    base_pt = float(np.mean(seed_m0))
    intv_pt = float(np.mean(seed_mx))
    delta_pt = float(np.mean(seed_d))
    lo_d, hi_d = np.quantile(d_mac_b, [0.025, 0.975])
    lo_s, hi_s = np.quantile(sv_mac_b, [0.025, 0.975])
    return {
        "folds_used": [e[0] for e in valid_entries],
        "windows": int(tot_w),
        "tracks": int(tot_tr),
        "base_mean": base_pt,
        "intv_mean": intv_pt,
        "delta": delta_pt,
        "ci95_delta": [float(lo_d), float(hi_d)],
        "sv_pct": float(np.mean(seed_sv)),
        "ci95_sv_pct": [float(lo_s), float(hi_s)],
        "by_seed_delta": seed_d,
    }


def boot_rf(
    tracks: np.ndarray,
    v0_mean: np.ndarray,
    v1_mean: np.ndarray,
    v3_mean: np.ndarray,
    mask: np.ndarray,
    *,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Compute retained fraction RF = (I1 - I3) / (I1 - I0) with track-clustered 95% CI."""
    w_cnt = int(mask.sum())
    if w_cnt == 0:
        return {"windows": 0, "tracks": 0, "underpowered": True}

    tr = tracks[mask]
    v0 = v0_mean[mask].astype(np.float64)
    v1 = v1_mean[mask].astype(np.float64)
    v3 = v3_mean[mask].astype(np.float64)
    n_tracks = int(len(np.unique(tr)))

    m0 = float(v0.mean())
    m1 = float(v1.mean())
    m3 = float(v3.mean())
    denom = m1 - m0
    num = m1 - m3
    rf_pt = float(num / denom) if abs(denom) > 1e-12 else float("nan")

    _, inv, counts = _cluster_boot_counts(tr, n_boot=BOOT_DRAWS, seed=boot_seed)
    n_u = counts.shape[1]
    c0 = np.bincount(inv, weights=v0, minlength=n_u)
    c1 = np.bincount(inv, weights=v1, minlength=n_u)
    c3 = np.bincount(inv, weights=v3, minlength=n_u)
    cn = np.bincount(inv, minlength=n_u).astype(np.float64)
    tot_n = np.maximum(counts @ cn, 1.0)
    mb0 = (counts @ c0) / tot_n
    mb1 = (counts @ c1) / tot_n
    mb3 = (counts @ c3) / tot_n

    denom_b = mb1 - mb0
    num_b = mb1 - mb3
    lo_den, hi_den = np.quantile(denom_b, [0.025, 0.975])
    unstable = denom_b <= 1e-6
    unstable_pct = float(unstable.mean() * 100.0)
    safe_denom = np.where(np.abs(denom_b) > 1e-9, denom_b, np.nan)
    rf_b = num_b / safe_denom
    valid_rf = rf_b[np.isfinite(rf_b)]
    if len(valid_rf) > 0:
        lo_rf, hi_rf = np.quantile(valid_rf, [0.025, 0.975])
    else:
        lo_rf, hi_rf = float("nan"), float("nan")

    return {
        "windows": w_cnt,
        "tracks": n_tracks,
        "underpowered": n_tracks < 20,
        "I0_m": m0,
        "I1_m": m1,
        "I3_m": m3,
        "num_i1_minus_i3_m": float(num),
        "denom_i1_minus_i0_m": float(denom),
        "denom_ci95_m": [float(lo_den), float(hi_den)],
        "rf": rf_pt,
        "ci95_rf": [float(lo_rf), float(hi_rf)],
        "unstable_draws_pct": unstable_pct,
    }


def boot_macro_rf(
    fold_entries: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Equal-weight macro RF across (fold, tracks, v0_mean, v1_mean, v3_mean, mask)."""
    valid = [e for e in fold_entries if int(e[5].sum()) > 0]
    if not valid:
        return {"folds_used": [], "windows": 0, "tracks": 0}
    mb0_l, mb1_l, mb3_l = [], [], []
    pt0_l, pt1_l, pt3_l = [], [], []
    tot_w = tot_tr = 0
    for idx, (_, tracks, v0_m, v1_m, v3_m, mask) in enumerate(valid):
        tot_w += int(mask.sum())
        tr = tracks[mask]
        tot_tr += int(len(np.unique(tr)))
        v0 = v0_m[mask].astype(np.float64)
        v1 = v1_m[mask].astype(np.float64)
        v3 = v3_m[mask].astype(np.float64)
        pt0_l.append(float(v0.mean()))
        pt1_l.append(float(v1.mean()))
        pt3_l.append(float(v3.mean()))
        _, inv, counts = _cluster_boot_counts(tr, n_boot=BOOT_DRAWS, seed=boot_seed + idx * 17)
        n_u = counts.shape[1]
        c0 = np.bincount(inv, weights=v0, minlength=n_u)
        c1 = np.bincount(inv, weights=v1, minlength=n_u)
        c3 = np.bincount(inv, weights=v3, minlength=n_u)
        cn = np.bincount(inv, minlength=n_u).astype(np.float64)
        tot_n = np.maximum(counts @ cn, 1.0)
        mb0_l.append((counts @ c0) / tot_n)
        mb1_l.append((counts @ c1) / tot_n)
        mb3_l.append((counts @ c3) / tot_n)

    m0 = float(np.mean(pt0_l))
    m1 = float(np.mean(pt1_l))
    m3 = float(np.mean(pt3_l))
    denom = m1 - m0
    num = m1 - m3
    rf_pt = float(num / denom) if abs(denom) > 1e-12 else float("nan")

    mb0 = np.mean(np.stack(mb0_l, axis=0), axis=0)
    mb1 = np.mean(np.stack(mb1_l, axis=0), axis=0)
    mb3 = np.mean(np.stack(mb3_l, axis=0), axis=0)
    denom_b = mb1 - mb0
    num_b = mb1 - mb3
    lo_den, hi_den = np.quantile(denom_b, [0.025, 0.975])
    unstable_pct = float((denom_b <= 1e-6).mean() * 100.0)
    rf_b = num_b / np.where(np.abs(denom_b) > 1e-9, denom_b, np.nan)
    v_rf = rf_b[np.isfinite(rf_b)]
    lo_rf, hi_rf = np.quantile(v_rf, [0.025, 0.975]) if len(v_rf) > 0 else (float("nan"), float("nan"))
    return {
        "folds_used": [e[0] for e in valid],
        "windows": int(tot_w),
        "tracks": int(tot_tr),
        "I0_m": m0,
        "I1_m": m1,
        "I3_m": m3,
        "num_i1_minus_i3_m": float(num),
        "denom_i1_minus_i0_m": float(denom),
        "denom_ci95_m": [float(lo_den), float(hi_den)],
        "rf": rf_pt,
        "ci95_rf": [float(lo_rf), float(hi_rf)],
        "unstable_draws_pct": unstable_pct,
    }


def load_arm_fold_cache(suite: str, fold: str, arm: str, *, include_i3: bool = False) -> dict[str, Any]:
    """Load 3 seeds from per_run_cache (and optional i3_cache) into unified arrays + 3-seed means."""
    prefix = f"p42_{fold}_{arm}" if suite == "p42" else f"p43_S_U_{arm}"
    i3_dir = OUT_ROOT / "i3_cache"
    p44_dir = P44_OUT / "per_run_cache"

    intvs = ("I0", "I1", "I2a", "I2b") + (("I3",) if include_i3 else ())
    metrics = ("minFDE", "minADE", "J_cov")
    seeds_data: dict[str, list[np.ndarray]] = {f"{iv}_{m}": [] for iv in intvs for m in metrics}

    for s in (42, 43, 44):
        with np.load(p44_dir / f"{prefix}_s{s}.npz") as z:
            for iv in ("I0", "I1", "I2a", "I2b"):
                for m in metrics:
                    seeds_data[f"{iv}_{m}"].append(z[f"{iv}_{m}"].astype(np.float64))
        if include_i3:
            with np.load(i3_dir / f"{prefix}_s{s}.npz") as z3:
                for m in metrics:
                    seeds_data[f"I3_{m}"].append(z3[f"I3_{m}"].astype(np.float64))

    means = {k: np.mean(np.stack(v, axis=0), axis=0) for k, v in seeds_data.items()}
    return {"seeds": seeds_data, "mean": means}


def verdict_a1(stat_l_i2: dict[str, Any], stat_h_i2: dict[str, Any], stat_l_i1: dict[str, Any]) -> str:
    """Pre-registered §2.2 verdict for A1."""
    if stat_l_i2.get("windows", 0) == 0 or stat_h_i2.get("windows", 0) == 0 or stat_l_i1.get("windows", 0) == 0:
        return "INSUFFICIENT_DATA"
    dl = stat_l_i2["delta"]
    dh = stat_h_i2["delta"]
    dl_lo = stat_l_i2["ci95_delta"][0]
    dl_i1 = stat_l_i1["delta"]
    if (dl >= 0.02) and (dl_lo > 0.0) and (dl >= 0.5 * dh) and (dl > dl_i1):
        return "SUPPORT_A_DISTRACTED"
    if (dl < 0.25 * dh) or (dl_lo <= 0.0):
        return "SUPPORT_B_FAKE_THREAT"
    return "MIXED"


def verdict_a3(macro_gain_pct: float, ci_hi_pct: float) -> str:
    """Pre-registered §4.5 verdict (negative gain = error reduction)."""
    if macro_gain_pct <= -1.0 and ci_hi_pct < 0.0:
        return "WORTH_LEARNING_GATE"
    if -1.0 < macro_gain_pct <= -0.5:
        return "MARGINAL"
    return "NOT_WORTH"


def verdict_a4(rf_stat: dict[str, Any], mc_i3_7_pass: bool = True) -> str:
    """Pre-registered §5.2 verdict."""
    if not mc_i3_7_pass:
        return "INVALID_MC_I3_7"
    if rf_stat.get("windows", 0) == 0 or not math.isfinite(rf_stat.get("rf", float("nan"))):
        return "INSUFFICIENT_DATA"
    rf = rf_stat["rf"]
    lo, hi = rf_stat["ci95_rf"]
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "MIXED_UNSTABLE_CI"
    if rf >= 0.6 and lo > 0.3:
        return "PATH_BORROWING_II"
    if rf <= 0.3 and hi < 0.6:
        return "REALTIME_INTERACTION_I"
    return "MIXED"

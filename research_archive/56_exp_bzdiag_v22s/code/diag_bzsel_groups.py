"""EXP-BZ-DIAG (Phase 56, zero-training) -- group-level diagnosis of Phase 55 (EXP-BZ-SEL) METRICS.npz.

CPU only; no model, no GPU. Reads the 375 Phase 55 runs (RESULT.json + METRICS.npz), rebuilds every
test window's clean past/future from the raw labels (same loader as training), and answers:

  Part B  speed group x arm (static / slow / moving), per fold and per univ recording
  Part C  CV-reliability class (does last-step constant velocity beat standing still?) x group x arm
  Part D  gate quality: does the learned gate track CV reliability? (AUC vs simple past-only features)
  Part E  where the prior-free Bezier deficit (component A) sits: horizon (early/mid/late), hard/fast/crowded
  Part F  routing proxy for a speed-deadband prior: low speed -> prior-free arm, moving -> prior arm

Usage
  python diag_bzsel_groups.py --runs <phase55 runs dir> --data <raw label dir | eth_ucy_raw_labels.zip> \
      --out <out dir> [--code48 <48_demo_fair_v22s/code>] [--summary <BZSEL_SUMMARY.json>]

Every threshold is a named constant below; the design doc maps each one to its criterion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np

# ----------------------------------------------------------------------------- constants
FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
SEEDS = (42, 43, 44, 45, 46)
ARMS = ("A0", "A0_N2", "A0_last", "A0_phi6_N2", "C1_inc", "C1_init2", "C3phi", "C3phi_N2", "C3phi6",
        "C3phi6_N2", "C3phi6_N2p", "C3phi6_N3", "C3phi_inc", "C3phi6_inc_N2", "C3phi6_inc_N2p")
GATE_ARMS = ("C3phi", "C3phi_inc", "C3phi_N2", "C3phi6_N2", "C3phi6_N3", "C3phi6_inc_N2", "A0_phi6_N2")
METRIC_KEYS = ("minFDE", "minADE", "early_ADE", "mid_ADE", "late_ADE", "J_cov", "endpoint_spread_m", "jerk_p95")
MASK_KEYS = ("hard", "fast", "crowded")

DT = 0.4                 # s per frame (eth_ucy_untruncated.DT)
PRED_LEN = 12
V_STATIC = 0.10          # m/s  == bzn_train_utils.V_STATIC
V_MOVING = 0.50          # m/s  == bzn_train_utils.V_MOVING
KX_EPS = 0.02            # m/frame == bezier_decoder_v4.KX_EPS (rel_second_diff guard)
CV_TIE = 0.05            # m; CV "helps" if e_zero - e_cv > CV_TIE, "hurts" if < -CV_TIE, else neutral
BANK_ZERO, BANK_LAST = 0, 1   # bezier_decoder_v2.VEL_NAMES = (zero, last, mean2, mean4, ls8)

BOOT_B = 2000            # track-cluster bootstrap draws
BOOT_SEED = 20261211
Z_EST = 2.0              # |seed-level Welch z| for "established"
MIN_WIN = 100            # a cell is reported as "insufficient" below these sizes
MIN_TRK = 10
MIN_CLASS_AUC = 30       # each class needs >= 30 windows for an AUC

LOC_RATIO = 2.0          # L1: low-speed relative penalty >= 2x moving penalty
HELP_PCT = 1.0           # "prior helps": gain >= +1.0 % (and established)
ROUTE_MARGIN_PCT = 0.5   # routing proxy must beat both components on macro4 by >= 0.5 %
ROUTE_FOLD_TOL_PCT = 2.0 # ... and be no worse than the better component by > 2 % in any fold
AUC_USEFUL = 0.65        # a past-only feature "can select" when AUC >= 0.65
AUC_WEAK = 0.60          # the gate "does not track" when its AUC < 0.60
O8_MIN_CELLS = 2         # O8 needs >= 2 primary (fold, group) cells with simple >= AUC_USEFUL and gate < AUC_WEAK
FLIP_MIN_CELLS = 3       # P3 needs >= 3 evaluable (fold, group) cells, both classes "ok" (MIN_WIN, MIN_TRK)
FLIP_FRAC = 0.75         # ... and the helps(+)/hurts(-) sign flip in >= 75 % of them
PEN_EPS_M = 1e-4         # m; below this total noise penalty the low-speed share is not computed
E_CONC_RATIO = 1.5       # Part E: a subset "concentrates" component A when deficit share / window share >= 1.5
SENS_DROP_TOP = 3        # sensitivity: drop the 3 tracks with most windows in a decision cell
ROBUST_KEEP = 0.5        # ... the gain must keep its sign and >= 50 % of its size
DECISION_CELLS = (       # (fold, group, contrast) used by L1 / P2 / DR3, plus BIWI / zara cross-checks
    ("univ", "low", "B1_noise_bz"), ("univ", "moving", "B1_noise_bz"),
    ("univ", "low", "B4_prior_bz"), ("univ", "moving", "B4_prior_bz"),
    ("hotel", "low", "B4_prior_bz"), ("hotel", "moving", "B4_prior_bz"),
    ("zara02", "low", "B4_prior_bz"), ("zara02", "moving", "B4_prior_bz"),
)
PRIMARY_FOLDS = ("hotel", "univ", "zara01", "zara02")   # eth: too few tracks per group (design doc §6)
UCY = ("univ", "zara01", "zara02")

GROUPS = {"static": (0,), "slow": (1,), "moving": (2,), "low": (0, 1), "all": (0, 1, 2)}
CONTRASTS = (  # name, arm_a, arm_b ; gain > 0 means arm_a is better
    ("B1_noise_bz", "C3phi_N2", "C3phi"),
    ("B2_noise_art", "A0_N2", "A0"),
    ("B3_compA", "C1_inc", "A0"),
    ("B4_prior_bz", "C3phi_inc", "C1_inc"),      # both cp_param="inc", no noise: differ only by the phi5 gate prior
    ("B5_prior_art", "A0_last", "A0"),
    ("B6a_final_vs_art", "C3phi6_inc_N2", "A0_N2"),
    ("B6b_n3_vs_art", "C3phi6_N3", "A0_N2"),
    ("B7_inc", "C3phi_inc", "C3phi"),
    ("B8_prior_art_noise", "A0_phi6_N2", "A0_N2"),
    ("B9_bzprior_vs_art", "C3phi_inc", "A0"),
)
C_CONTRASTS = ("B1_noise_bz", "B4_prior_bz", "B5_prior_art", "B8_prior_art_noise")
E_CONTRASTS = ("B3_compA", "B9_bzprior_vs_art")
ROUTE_LOW = "C1_inc"
ROUTE_HIGH = ("C3phi_inc", "C3phi_N2", "C3phi6_N3", "C3phi6_inc_N2")
ROUTE_ART = ("A0_N2", "A0_phi6_N2")    # ART analogue: low -> A0_N2, moving -> A0_phi6_N2


# ----------------------------------------------------------------------------- loading
def load_fold(runs: Path, fold: str) -> dict:
    """Per-window, per-seed metrics for every arm of one fold. MC-1 / MC-2 asserted here."""
    out = {"E": {}, "G": {}, "res_minfde": {}}
    ref = None
    for arm in ARMS:
        per_m = {k: [] for k in METRIC_KEYS}
        gws = []
        for seed in SEEDS:
            d = runs / f"{fold}_{arm}_s{seed}"
            res = json.loads((d / "RESULT.json").read_bytes())
            if res.get("status") != "PASS":
                raise RuntimeError(f"{d.name}: status {res.get('status')}")
            with np.load(d / "METRICS.npz", allow_pickle=False) as z:
                wk = z["window_keys"]
                if ref is None:
                    ref = {"window_keys": wk, "tracks": z["tracks"], "recordings": z["recordings"],
                           "speed_group": z["speed_group"].astype(np.int8),
                           **{m: z[m].astype(bool) for m in MASK_KEYS}}
                elif not np.array_equal(wk, ref["window_keys"]):          # MC-1
                    raise AssertionError(f"MC-1 window_keys differ: {d.name}")
                for k in METRIC_KEYS:
                    per_m[k].append(z[k].astype(np.float64))
                if "gate_w" in z.files:
                    gws.append(z["gate_w"].astype(np.float64))
            diff = abs(float(per_m["minFDE"][-1].mean()) - float(res["test_summary"]["minFDE"]))
            out["res_minfde"][(arm, seed)] = diff                          # MC-2
        out["E"][arm] = {k: np.stack(v) for k, v in per_m.items()}        # [S, M]
        if len(gws) == len(SEEDS):
            out["G"][arm] = np.stack(gws)                                  # [S, M, 5]
    out.update(ref)
    return out


def reconstruct_windows(data_root: Path, fold: str, code48: Path) -> dict:
    """window_key -> (past[8,2], future[12,2]) for every evaluated target, via the training loader."""
    if str(code48) not in sys.path:
        sys.path.insert(0, str(code48))
    from eth_ucy_untruncated import UntruncatedETHUCYDataset  # noqa: E402
    ds = UntruncatedETHUCYDataset(data_root, fold=fold, split="test")
    table = {}
    for sc in ds.scenes:
        for i in np.where(sc["target_mask"])[0]:
            table[f"{sc['recording']}|{sc['frame_t0']}|{int(sc['ped_ids'][i])}"] = (sc["past"][i], sc["future"][i])
    return table


def window_features(table: dict, keys: np.ndarray) -> dict:
    missing = [k for k in keys[:50] if k not in table]
    if missing or len(table) < len(keys):
        raise AssertionError(f"MC-4a: {len(keys)} npz windows, {len(table)} rebuilt; e.g. missing {missing[:3]}")
    P = np.stack([table[k][0] for k in keys]).astype(np.float64)   # [M, 8, 2]
    Y = np.stack([table[k][1] for k in keys]).astype(np.float64)   # [M, 12, 2]
    v = P[:, -1] - P[:, -2]
    speed = np.linalg.norm(v, axis=1) / DT
    grp = np.where(speed < V_STATIC, 0, np.where(speed < V_MOVING, 1, 2)).astype(np.int8)
    e_cv = np.linalg.norm(P[:, -1] + PRED_LEN * v - Y[:, -1], axis=1)
    e_0 = np.linalg.norm(P[:, -1] - Y[:, -1], axis=1)
    dlt = e_0 - e_cv
    cvc = np.where(dlt > CV_TIE, 1, np.where(dlt < -CV_TIE, -1, 0)).astype(np.int8)
    d1 = np.diff(P, axis=1); d2 = np.diff(d1, axis=1)
    a2 = np.linalg.norm(d2, axis=2).mean(1) / (np.linalg.norm(d1, axis=2).mean(1) + KX_EPS)
    return {"speed": speed, "group_re": grp, "e_cv": e_cv, "e_0": e_0, "cv_class": cvc, "a2": a2}


# ----------------------------------------------------------------------------- statistics
def cell_info(tracks: np.ndarray, mask: np.ndarray) -> dict:
    t, c = np.unique(tracks[mask], return_counts=True)
    c = np.sort(c)[::-1]
    n = int(mask.sum())
    return {"n_win": n, "n_trk": int(len(t)), "top10_pct": float(c[:10].sum() / max(n, 1) * 100),
            "ok": bool(n >= MIN_WIN and len(t) >= MIN_TRK)}


_BOOT_CACHE: dict[int, np.ndarray] = {}


def _boot_counts(n_units: int) -> np.ndarray:
    """[BOOT_B, n_units] resampling counts of track units; same seed for every cell (cached by size)."""
    if n_units not in _BOOT_CACHE:
        rng = np.random.default_rng(BOOT_SEED)
        draws = rng.integers(n_units, size=(BOOT_B, n_units))
        _BOOT_CACHE[n_units] = np.stack([np.bincount(r, minlength=n_units) for r in draws]).astype(np.float64)
    return _BOOT_CACHE[n_units]


def gain_stats(Ea: np.ndarray, Eb: np.ndarray, tracks: np.ndarray, mask: np.ndarray) -> dict:
    """Ea, Eb: [S, M] per-seed errors. gain > 0: arm a better. Track-cluster CI + seed-level Welch z."""
    if mask.sum() == 0:
        return {"gain": float("nan"), "ci": [float("nan")] * 2, "z": float("nan"), "verdict": "empty"}
    ea, eb = Ea.mean(0)[mask], Eb.mean(0)[mask]
    g = (eb.mean() - ea.mean()) / eb.mean() * 100
    _, inv = np.unique(tracks[mask], return_inverse=True)
    sa, sb = np.bincount(inv, ea), np.bincount(inv, eb)
    W = _boot_counts(len(sa))
    SA, SB = W @ sa, W @ sb
    G = (SB - SA) / SB * 100
    lo, hi = np.percentile(G, [2.5, 97.5])
    ma, mb = Ea[:, mask].mean(1), Eb[:, mask].mean(1)
    se = np.sqrt(ma.var(ddof=1) / len(ma) + mb.var(ddof=1) / len(mb))
    z = (mb.mean() - ma.mean()) / se if se > 0 else float("inf") * np.sign(mb.mean() - ma.mean())
    ci_pos, ci_neg = lo > 0, hi < 0
    if ci_pos and z >= Z_EST:
        v = "est+"
    elif ci_neg and z <= -Z_EST:
        v = "est-"
    elif (ci_pos or z >= Z_EST) and g > 0:
        v = "trend+"
    elif (ci_neg or z <= -Z_EST) and g < 0:
        v = "trend-"
    else:
        v = "none"
    return {"gain": float(g), "ci": [float(lo), float(hi)], "z": float(z), "verdict": v,
            "mean_a": float(ea.mean()), "mean_b": float(eb.mean())}


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """P(score_pos > score_neg) with ties = 0.5 (Mann-Whitney), y in {0,1}."""
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos < MIN_CLASS_AUC or neg < MIN_CLASS_AUC:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    r = np.empty(len(s)); r[order] = ranks
    return float((r[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def con_arms(name: str) -> tuple[str, str]:
    for n, a, b in CONTRASTS:
        if n == name:
            return a, b
    raise KeyError(name)


# ----------------------------------------------------------------------------- parts
def masks_for(fd: dict, fold: str) -> dict:
    sg = fd["speed_group"]
    out = {}
    recs = ["all"] + (sorted(set(fd["recordings"].tolist())) if fold == "univ" else [])
    for rec in recs:
        rm = np.ones(len(sg), bool) if rec == "all" else (fd["recordings"] == rec)
        for gname, gids in GROUPS.items():
            out[(rec, gname)] = rm & np.isin(sg, gids)
    return out


def part_b(fd: dict, fold: str) -> list[dict]:
    rows = []
    for (rec, g), m in masks_for(fd, fold).items():
        info = cell_info(fd["tracks"], m)
        row = {"fold": fold, "recording": rec, "group": g, **info}
        for arm in ARMS:
            row[f"mean_{arm}"] = float(fd["E"][arm]["minFDE"].mean(0)[m].mean()) if m.any() else float("nan")
        for name, a, b in CONTRASTS:
            st = gain_stats(fd["E"][a]["minFDE"], fd["E"][b]["minFDE"], fd["tracks"], m)
            row.update({f"{name}_gain": st["gain"], f"{name}_lo": st["ci"][0], f"{name}_hi": st["ci"][1],
                        f"{name}_z": st["z"], f"{name}_v": st["verdict"]})
        rows.append(row)
    return rows


def part_c(fd: dict, fold: str, feat: dict) -> list[dict]:
    rows = []
    sg, cvc = fd["speed_group"], feat["cv_class"]
    for gname in ("static", "slow", "moving", "low", "all"):
        gm = np.isin(sg, GROUPS[gname])
        for cname, cid in (("helps", 1), ("neutral", 0), ("hurts", -1)):
            m = gm & (cvc == cid)
            info = cell_info(fd["tracks"], m)
            row = {"fold": fold, "group": gname, "cv_class": cname, **info,
                   "share_in_group": float(m.sum() / max(gm.sum(), 1))}
            for name in C_CONTRASTS:
                a, b = con_arms(name)
                st = gain_stats(fd["E"][a]["minFDE"], fd["E"][b]["minFDE"], fd["tracks"], m)
                row.update({f"{name}_gain": st["gain"], f"{name}_lo": st["ci"][0], f"{name}_hi": st["ci"][1],
                            f"{name}_z": st["z"], f"{name}_v": st["verdict"]})
            rows.append(row)
    return rows


def part_d(fd: dict, fold: str, feat: dict) -> list[dict]:
    rows = []
    sg, cvc = fd["speed_group"], feat["cv_class"]
    for gname in ("static", "slow", "moving", "low", "all"):
        m = np.isin(sg, GROUPS[gname]) & (cvc != 0)
        y = (cvc[m] == 1).astype(np.int64)
        row = {"fold": fold, "group": gname, "n_helps": int(y.sum()), "n_hurts": int((1 - y).sum()),
               "auc_speed": auc(feat["speed"][m], y), "auc_neg_a2": auc(-feat["a2"][m], y)}
        for arm in GATE_ARMS:
            if arm not in fd["G"]:
                continue
            w = fd["G"][arm].mean(0)                                   # [M, 5], seed-mean
            row[f"auc_{arm}_1mw0"] = auc(1.0 - w[m, BANK_ZERO], y)
            row[f"auc_{arm}_wlast"] = auc(w[m, BANK_LAST], y)
            row[f"w0_helps_{arm}"] = float(w[m, BANK_ZERO][y == 1].mean()) if y.sum() else float("nan")
            row[f"w0_hurts_{arm}"] = float(w[m, BANK_ZERO][y == 0].mean()) if (1 - y).sum() else float("nan")
        rows.append(row)
    return rows


def part_e(fd: dict, fold: str) -> list[dict]:
    rows = []
    sg = fd["speed_group"]
    subsets = {f"group={g}": np.isin(sg, GROUPS[g]) for g in ("static", "slow", "moving", "all")}
    for mk in MASK_KEYS:
        subsets[f"{mk}=1"] = fd[mk]
        subsets[f"{mk}=0"] = ~fd[mk]
    for sname, m in subsets.items():
        info = cell_info(fd["tracks"], m)
        row = {"fold": fold, "subset": sname, **info, "share_of_fold": float(m.mean())}
        for name in E_CONTRASTS:
            a, b = con_arms(name)
            for metric in ("minFDE", "early_ADE", "mid_ADE", "late_ADE"):
                st = gain_stats(fd["E"][a][metric], fd["E"][b][metric], fd["tracks"], m)
                row[f"{name}_{metric}_gain"] = st["gain"]
                row[f"{name}_{metric}_v"] = st["verdict"]
            ea, eb = fd["E"][a]["minFDE"].mean(0), fd["E"][b]["minFDE"].mean(0)
            tot = (ea - eb).sum()
            row[f"{name}_deficit_share"] = float((ea - eb)[m].sum() / tot) if tot != 0 else float("nan")
        for arm in ("A0", "A0_N2", "C1_inc", "C3phi_inc", "C3phi6_inc_N2"):
            row[f"spread_{arm}"] = float(fd["E"][arm]["endpoint_spread_m"].mean(0)[m].mean()) if m.any() else float("nan")
            row[f"jcov_{arm}"] = float(fd["E"][arm]["J_cov"].mean(0)[m].mean()) if m.any() else float("nan")
        rows.append(row)
    return rows


def route_errors(fd: dict, low: str, high: str) -> np.ndarray:
    """[S, M]: seed i of low for static+slow, seed i of high for moving (seeds paired by index)."""
    lowm = np.isin(fd["speed_group"], GROUPS["low"])
    return np.where(lowm[None], fd["E"][low]["minFDE"], fd["E"][high]["minFDE"])


def part_f(F: dict) -> dict:
    pairs = [(ROUTE_LOW, h) for h in ROUTE_HIGH] + [ROUTE_ART]
    out = {}
    for low, high in pairs:
        name = f"R[{low}|{high}]"
        per = {}
        for fold, fd in F.items():
            R = route_errors(fd, low, high)
            allm = np.ones(R.shape[1], bool)
            comp = {}
            for ref in (low, high, "A0_N2"):
                comp[ref] = gain_stats(R, fd["E"][ref]["minFDE"], fd["tracks"], allm)
            per[fold] = {"route": float(R.mean()), "low": float(fd["E"][low]["minFDE"].mean()),
                         "high": float(fd["E"][high]["minFDE"].mean()),
                         "A0_N2": float(fd["E"]["A0_N2"]["minFDE"].mean()), "vs": comp}
        m5 = {k: float(np.mean([per[f][k] for f in FOLDS])) for k in ("route", "low", "high", "A0_N2")}
        m4 = {k: float(np.mean([per[f][k] for f in FOLDS if f != "eth"])) for k in ("route", "low", "high", "A0_N2")}
        best_comp_m4 = min(m4["low"], m4["high"])
        gain_m4 = (best_comp_m4 - m4["route"]) / best_comp_m4 * 100
        worst_fold = min(((min(per[f]["low"], per[f]["high"]) - per[f]["route"]) / min(per[f]["low"], per[f]["high"]) * 100)
                         for f in FOLDS if f != "eth")
        out[name] = {"per_fold": per, "macro5": m5, "macro4": m4, "gain_m4_vs_best_component": float(gain_m4),
                     "worst_fold_gain_vs_better_component": float(worst_fold),
                     "route_ok": bool(gain_m4 >= ROUTE_MARGIN_PCT and worst_fold >= -ROUTE_FOLD_TOL_PCT)}
    return out


def part_s(F: dict) -> dict:
    """Sensitivity of the decision cells: drop the 3 tracks with most windows in the cell; univ per recording.
    robust = same sign after dropping AND |gain_drop| >= ROBUST_KEEP x |gain_full| AND (univ) both recordings same sign."""
    out = {}
    for fold, g, name in DECISION_CELLS:
        fd = F[fold]
        a, b = con_arms(name)
        m = np.isin(fd["speed_group"], GROUPS[g])
        full = gain_stats(fd["E"][a]["minFDE"], fd["E"][b]["minFDE"], fd["tracks"], m)
        t, c = np.unique(fd["tracks"][m], return_counts=True)
        top = t[np.argsort(-c)[:SENS_DROP_TOP]]
        m2 = m & ~np.isin(fd["tracks"], top)
        drop = gain_stats(fd["E"][a]["minFDE"], fd["E"][b]["minFDE"], fd["tracks"], m2)
        rec_g = {}
        if fold == "univ":
            for rec in sorted(set(fd["recordings"].tolist())):
                mr = m & (fd["recordings"] == rec)
                rec_g[rec] = gain_stats(fd["E"][a]["minFDE"], fd["E"][b]["minFDE"], fd["tracks"], mr)["gain"]
        same = np.sign(drop["gain"]) == np.sign(full["gain"]) and abs(drop["gain"]) >= ROBUST_KEEP * abs(full["gain"])
        if rec_g:
            same = same and len({np.sign(v) for v in rec_g.values()}) == 1
        out[f"{fold}/{g}/{name}"] = {"gain_full": full["gain"], "verdict_full": full["verdict"],
                                     "gain_drop_top3": drop["gain"], "dropped": top.tolist(),
                                     "gain_by_recording": rec_g, "robust": bool(same)}
    return out


# ----------------------------------------------------------------------------- decision flags
def decisions(B: list[dict], C: list[dict], D: list[dict], E: list[dict], Fr: dict, S: dict) -> dict:
    def b(fold, rec, g):
        return next(r for r in B if r["fold"] == fold and r["recording"] == rec and r["group"] == g)

    flags = {"S_sensitivity": S}
    loc = {}
    for f in UCY:
        lo, mv = b(f, "all", "low"), b(f, "all", "moving")
        pen_lo, pen_mv = -lo["B1_noise_bz_gain"], -mv["B1_noise_bz_gain"]
        al = b(f, "all", "all")
        tot = al["mean_C3phi_N2"] - al["mean_C3phi"]
        share = (lo["n_win"] * (lo["mean_C3phi_N2"] - lo["mean_C3phi"])) / (al["n_win"] * tot) if tot > PEN_EPS_M else float("nan")
        loc[f] = {"pen_low_pct": pen_lo, "pen_moving_pct": pen_mv, "low_share_of_penalty": float(share),
                  "low_window_share": lo["n_win"] / b(f, "all", "all")["n_win"],
                  "L1": bool(lo["ok"] and lo["B1_noise_bz_v"] == "est-" and pen_lo >= LOC_RATIO * max(pen_mv, 0.1)
                             and (f != "univ" or S["univ/low/B1_noise_bz"]["robust"]))}
    flags["L1_noise_penalty_low_speed"] = loc
    us, um = b("univ", "all", "low"), b("univ", "all", "moving")
    flags["P2_prior_helps_univ_low"] = bool(us["B4_prior_bz_gain"] >= HELP_PCT and us["B4_prior_bz_v"] == "est+"
                                            and S["univ/low/B4_prior_bz"]["robust"])
    flags["DR3_prior_helps_univ_moving"] = bool(um["B4_prior_bz_gain"] >= HELP_PCT and um["B4_prior_bz_v"] == "est+"
                                                and S["univ/moving/B4_prior_bz"]["robust"])
    flags["univ_low_B4"] = {k: us[k] for k in ("B4_prior_bz_gain", "B4_prior_bz_lo", "B4_prior_bz_hi", "B4_prior_bz_z", "B4_prior_bz_v")}
    flags["univ_moving_B4"] = {k: um[k] for k in ("B4_prior_bz_gain", "B4_prior_bz_lo", "B4_prior_bz_hi", "B4_prior_bz_z", "B4_prior_bz_v")}

    cells = {}
    for f in PRIMARY_FOLDS:
        for g in ("static", "slow", "moving"):
            h = next(r for r in C if r["fold"] == f and r["group"] == g and r["cv_class"] == "helps")
            u = next(r for r in C if r["fold"] == f and r["group"] == g and r["cv_class"] == "hurts")
            if h["ok"] and u["ok"]:
                cells[f"{f}/{g}"] = {"helps_gain": h["B4_prior_bz_gain"], "hurts_gain": u["B4_prior_bz_gain"],
                                     "flip": bool(h["B4_prior_bz_gain"] > 0 and u["B4_prior_bz_gain"] < 0)}
    n_flip = sum(v["flip"] for v in cells.values())
    flags["P3_cells"] = cells
    flags["P3_flip"] = bool(len(cells) >= FLIP_MIN_CELLS and n_flip >= FLIP_FRAC * len(cells))

    sel = {}
    for f in PRIMARY_FOLDS:
        for g in ("slow", "moving", "low"):
            r = next(x for x in D if x["fold"] == f and x["group"] == g)
            # a hand-made selector may use either direction of a feature -> max(AUC, 1 - AUC);
            # the gate's direction is fixed by construction (1 - w_zero should rise when CV helps) -> raw AUC
            vals = [max(x, 1.0 - x) for x in (r["auc_speed"], r["auc_neg_a2"]) if not np.isnan(x)]
            simple = max(vals) if vals else float("nan")
            gate = r.get("auc_C3phi_N2_1mw0", float("nan"))
            sel[f"{f}/{g}"] = {"auc_simple_best": float(simple), "auc_gate_C3phi_N2": float(gate),
                               "simple_can_select": bool(simple >= AUC_USEFUL) if not np.isnan(simple) else None,
                               "gate_weak": bool(gate < AUC_WEAK) if not np.isnan(gate) else None}
    flags["D_selectability"] = sel
    flags["F_route_ok"] = {k: v["route_ok"] for k, v in Fr.items()}

    # pre-registered mapping (design doc §5)
    any_route = any(v for k, v in flags["F_route_ok"].items() if k.startswith(f"R[{ROUTE_LOW}|"))
    n_sel = sum(1 for v in sel.values() if v["simple_can_select"] and v["gate_weak"])
    flags["D_cells_simple_selects_gate_weak"] = n_sel
    o8_support = flags["P3_flip"] and n_sel >= O8_MIN_CELLS
    if any_route and not flags["P2_prior_helps_univ_low"] and flags["DR3_prior_helps_univ_moving"]:
        rec = "O2_deadband_main"
    elif o8_support:
        rec = "O8_supervised_gate_main"
    elif not flags["DR3_prior_helps_univ_moving"]:
        rec = "O3_no_prior_noise_main"
    else:
        rec = "O7_conditioning_or_keep"
    flags["recommendation_rule_output"] = rec

    # Part E (component A = C1_inc vs A0) locus on univ: descriptive flags, design doc §5 Q5
    def e(sub):
        return next(r for r in E if r["fold"] == "univ" and r["subset"] == sub)
    ea = e("group=all")
    g_early, g_late = ea["B3_compA_early_ADE_gain"], ea["B3_compA_late_ADE_gain"]
    conc = {}
    for mk in MASK_KEYS:
        r = e(f"{mk}=1")
        conc[mk] = float(r["B3_compA_deficit_share"] / r["share_of_fold"]) if r["share_of_fold"] > 0 else float("nan")
    flags["E_univ_compA"] = {
        "minFDE_gain": ea["B3_compA_minFDE_gain"], "early_ADE_gain": g_early, "mid_ADE_gain": ea["B3_compA_mid_ADE_gain"],
        "late_ADE_gain": g_late,
        "onset_type": bool(g_early < 0 and g_late < 0 and abs(g_early) >= abs(g_late)),
        "concentration_ratio": conc,
        "concentrated_in": [k for k, v in conc.items() if v >= E_CONC_RATIO],
        "spread_ratio_C1inc_over_A0": float(ea["spread_C1_inc"] / ea["spread_A0"]) if ea["spread_A0"] > 0 else float("nan"),
    }
    return flags


# ----------------------------------------------------------------------------- reproduction checks
def mc_checks(F: dict, feats: dict, summary: dict | None) -> dict:
    mc = {"MC1_window_keys_equal": True}
    mc["MC2_max_abs_diff_npz_vs_result"] = float(max(max(fd["res_minfde"].values()) for fd in F.values()))
    mc["MC2_pass"] = mc["MC2_max_abs_diff_npz_vs_result"] <= 1e-6
    agree = {f: float((feats[f]["group_re"] == F[f]["speed_group"]).mean()) for f in F}
    mc["MC3_group_agreement"] = agree
    mc["MC3_pass"] = all(v >= 0.999 for v in agree.values())
    if summary is not None:
        ht = {row["group"]: row for row in summary["hotel_group_table"]}
        fdh = F["hotel"]
        md = 0.0
        for gid, row in ht.items():
            m = fdh["speed_group"] == int(gid)
            for arm in ARMS:
                if arm in row:
                    md = max(md, abs(float(fdh["E"][arm]["minFDE"].mean(0)[m].mean()) - float(row[arm])))
        mc["MC4_hotel_table_maxabs"] = md
        ur = summary["sensitivities"]["univ_per_recording"]
        fdu = F["univ"]
        md2 = 0.0
        for rec, row in ur.items():
            m = fdu["recordings"] == rec
            for arm, val in row["arm_minFDE"].items():
                md2 = max(md2, abs(float(fdu["E"][arm]["minFDE"].mean(0)[m].mean()) - float(val)))
        mc["MC5_univ_rec_maxabs"] = md2
        mc["MC4_MC5_pass"] = md <= 1e-6 and md2 <= 1e-6
    return mc


# ----------------------------------------------------------------------------- main
def _csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join("" if r.get(k) is None else (f"{r[k]:.6g}" if isinstance(r.get(k), float) else str(r.get(k)))
                              for k in keys) + "\n")


def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def run(runs: Path, data_root: Path, out: Path, code48: Path, summary_path: Path | None, reconstruct_fn=None) -> dict:
    reconstruct_fn = reconstruct_fn or (lambda f: reconstruct_windows(data_root, f, code48))
    out.mkdir(parents=True, exist_ok=True)
    F, feats = {}, {}
    for fold in FOLDS:
        F[fold] = load_fold(runs, fold)
        feats[fold] = window_features(reconstruct_fn(fold), F[fold]["window_keys"])
        print(f"[load] {fold}: {len(F[fold]['window_keys'])} windows", flush=True)
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path and summary_path.is_file() else None
    mc = mc_checks(F, feats, summary)
    print("[MC]", json.dumps(_py(mc)), flush=True)

    B, C, D, E = [], [], [], []
    for fold in FOLDS:
        B += part_b(F[fold], fold)
        C += part_c(F[fold], fold, feats[fold])
        D += part_d(F[fold], fold, feats[fold])
        E += part_e(F[fold], fold)
        print(f"[parts] {fold} done", flush=True)
    Fr = part_f(F)
    S = part_s(F)
    flags = decisions(B, C, D, E, Fr, S)

    _csv(B, out / "T_B_speed_groups.csv")
    _csv(C, out / "T_C_cv_class.csv")
    _csv(D, out / "T_D_gate_auc.csv")
    _csv(E, out / "T_E_compA_locus.csv")
    res = {"study": "EXP-BZ-DIAG-V22S", "constants": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, tuple))},
           "mc": mc, "routing": Fr, "flags": flags}
    (out / "DIAG_SUMMARY.json").write_text(json.dumps(_py(res), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[flags]", json.dumps(_py({k: v for k, v in flags.items() if k not in ("D_selectability",)}), ensure_ascii=False))
    print(f"DIAG_WRITTEN={out}")
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--data", required=True, help="raw label dir (fold sub-dirs) or eth_ucy_raw_labels.zip")
    p.add_argument("--out", required=True)
    p.add_argument("--code48", default=str(Path(__file__).resolve().parents[2] / "48_demo_fair_v22s" / "code"))
    p.add_argument("--summary", default=None)
    a = p.parse_args()
    data = Path(a.data)
    if data.suffix == ".zip":
        with tempfile.TemporaryDirectory(prefix="bzdiag_data_") as tmp:
            with zipfile.ZipFile(data) as zf:
                zf.extractall(tmp)
            run(Path(a.runs), Path(tmp), Path(a.out), Path(a.code48), Path(a.summary) if a.summary else None)
    else:
        run(Path(a.runs), data, Path(a.out), Path(a.code48), Path(a.summary) if a.summary else None)


if __name__ == "__main__":
    main()

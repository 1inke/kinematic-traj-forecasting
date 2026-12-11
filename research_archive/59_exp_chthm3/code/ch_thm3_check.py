"""EXP-CH-THM3 (zero training): does the reduced-rank argument of Continuous Horizon Forecasting (Theorem 3,
arXiv 2611.13228) hold for the anchored Bernstein subspace on ETH/UCY, in the linear setting?

Linear multi-step forecaster (MS):  y_H = x_L B + e,  B fitted by OLS on the fold's training windows
Bernstein forecaster (CH):          the same OLS fit restricted to col(Phi)  ==  y_MS @ P   (Lemma 9)

    x_L [L=15]  : 7 past positions relative to the last observed point, local frame, plus a constant 1
    y_H [H=24]  : 12 future positions, local frame, flattened time-major (t, axis)
    Phi [24, K] : kron(Bernstein basis with P0 dropped, I_2)   (K = 2n; n = 5 -> K = 10, the decoder's head)
    P           : Phi (Phi^T Phi)^-1 Phi^T

Theorem 3 terms at a test history x (B_hat, Sigma_hat from training, q = x (X^T X)^-1 x^T):
    var_MS = q tr(Sigma)          var_CH = q tr(P Sigma)          var_removed = q tr((I-P) Sigma)
    bias2_plugin = || x B_hat (I-P) ||^2         E[bias2_plugin] = || x B* (I-P) ||^2 + var_removed
    bias2 = bias2_plugin - var_removed  (unbiased)     Delta_theory = bias2 - var_removed   (< 0: CH better)

Stage A  theory terms on every fold (full training data)
Stage B  data-size sweep: trajectory-cluster bootstrap subsamples of the training set, R replicates per fraction;
         empirical estimation variance across replicates and test MSE against the ground truth
Stage C  controls: Bernstein n = 3, 4, 6; random 10-dim subspaces; PCA-10 of training futures

NumPy only.   python ch_thm3_check.py --data <Social-STGCNN datasets dir> --out ch_thm3_out
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- constants (all used below)
OBS, PRED = 8, 12
DT = 0.4                                   # s per frame
EPS_HEAD = 0.05                            # m/frame, encoder v2.2 local-frame threshold
V_STATIC, V_MOVING = 0.10, 0.50            # m/s, speed groups (bzn_train_utils)
N_MAIN = 5                                 # Bezier order of the decoder (P0 anchored -> 5 free control points)
N_CONTROLS = (3, 4, 6)                     # degree sensitivity
K_MAIN = 2 * N_MAIN
N_RAND = 20                                # random 10-dim subspaces (negative control)
MIRROR = True                              # training augmentation flips the lateral axis (augment_scene_se2)
FRACTIONS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)   # share of training trajectories in Stage B
R_SWEEP = 20                               # bootstrap replicates per fraction
N_BOOT = 2000                              # trajectory-cluster bootstrap for test-set CIs
SEED = 20261212
FOLDS = {"eth": "eth", "hotel": "hotel", "univ": "univ", "zara01": "zara1", "zara02": "zara2"}
MAIN4 = ("hotel", "univ", "zara01", "zara02")
EXPECTED_WINDOWS = {  # train / test windows of the public split (Phase 58 design doc §1.3)
    "eth": (30307, 364), "hotel": (29676, 1197), "univ": (9874, 24334),
    "zara01": (28577, 2356), "zara02": (26076, 5910)}


# ----------------------------------------------------------------------------- data
def load_windows(root: str, scene: str, split: str):
    """Social-STGCNN text files: frame, ped, x, y. Returns W [M,20,2] (m) and track ids 'file|ped'."""
    W, tid, rec = [], [], []
    files = sorted(glob.glob(f"{root}/{scene}/{split}/*.txt"))
    if not files:
        raise FileNotFoundError(f"{root}/{scene}/{split}/*.txt")
    for f in files:
        a = np.loadtxt(f)
        a[:, 0] = np.round(a[:, 0] / 10).astype(int)
        stem = Path(f).stem
        for pid in np.unique(a[:, 1]):
            r = a[a[:, 1] == pid]
            r = r[np.argsort(r[:, 0])]
            fr = r[:, 0]
            for s in range(len(r) - (OBS + PRED - 1)):
                if fr[s + OBS + PRED - 1] - fr[s] == OBS + PRED - 1:
                    W.append(r[s:s + OBS + PRED, 2:4])
                    tid.append(f"{stem}|{int(pid)}")
                    rec.append(stem)
    return np.asarray(W, np.float64), np.asarray(tid), np.asarray(rec)


def to_local(W: np.ndarray):
    """Encoder v2.2 frame rule: last step, else p_T - p_1 (>= 0.05 m/frame), else world x."""
    p7, p6, p0 = W[:, OBS - 1], W[:, OBS - 2], W[:, 0]
    h, alt = p7 - p6, p7 - p0
    hd = np.where((np.linalg.norm(h, axis=1) >= EPS_HEAD)[:, None], h,
                  np.where((np.linalg.norm(alt, axis=1) >= EPS_HEAD)[:, None], alt,
                           np.tile([1.0, 0.0], (len(W), 1))))
    hd = hd / np.linalg.norm(hd, axis=1, keepdims=True)
    R = np.stack([hd, np.stack([-hd[:, 1], hd[:, 0]], 1)], 1)          # rows: heading, left normal
    L = np.einsum("nij,ntj->nti", R, W - p7[:, None])                   # [M,20,2]
    speed = np.linalg.norm(p7 - p6, axis=1) / DT                        # m/s
    return L, speed


def design(Lw: np.ndarray):
    X = np.concatenate([Lw[:, :OBS - 1].reshape(len(Lw), -1), np.ones((len(Lw), 1))], 1)   # [M,15]
    Y = Lw[:, OBS:].reshape(len(Lw), -1)                                                    # [M,24] (t, axis)
    return X, Y


def mirror(X: np.ndarray, Y: np.ndarray):
    Xm, Ym = X.copy(), Y.copy()
    Xm[:, 1:-1:2] *= -1.0              # lateral coordinates of the history (constant column untouched)
    Ym[:, 1::2] *= -1.0
    return np.concatenate([X, Xm]), np.concatenate([Y, Ym])


# ----------------------------------------------------------------------------- subspaces
def bernstein_B(n: int, T: int = PRED) -> np.ndarray:
    t = np.arange(1, T + 1) / T
    i = np.arange(n + 1)
    comb = np.array([math.comb(n, k) for k in i], np.float64)
    return (comb[None] * (1 - t[:, None]) ** (n - i[None]) * t[:, None] ** i[None])[:, 1:]   # [T, n]


def projector(Phi: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(Phi)
    return Q @ Q.T


def subspaces(Ytr: np.ndarray, rng: np.random.Generator) -> dict:
    P = {"FULL": np.eye(2 * PRED)}
    for n in (N_MAIN,) + N_CONTROLS:
        P[f"BZ{n}"] = projector(np.kron(bernstein_B(n), np.eye(2)))
    ev, U = np.linalg.eigh(Ytr.T @ Ytr / len(Ytr))                     # uncentred second moment (subspace)
    P["PCA10"] = projector(U[:, np.argsort(ev)[::-1][:K_MAIN]])
    P["RAND10"] = [projector(rng.standard_normal((2 * PRED, K_MAIN))) for _ in range(N_RAND)]
    return P


# ----------------------------------------------------------------------------- estimation
def ols(X: np.ndarray, Y: np.ndarray):
    G = X.T @ X
    B = np.linalg.solve(G, X.T @ Y)
    E = Y - X @ B
    S = E.T @ E / (len(X) - X.shape[1])
    return B, S, np.linalg.inv(G)


def theory_terms(Xte, B, S, Ginv, P) -> dict:
    q = np.einsum("ij,jk,ik->i", Xte, Ginv, Xte)
    I = np.eye(P.shape[0])
    yhat = Xte @ B
    bias2_plug = ((yhat @ (I - P)) ** 2).sum(1)
    var_rem = q * np.trace((I - P) @ S)
    return {"q": q, "var_MS": q * np.trace(S), "var_CH": q * np.trace(P @ S), "var_removed": var_rem,
            "bias2_plugin": bias2_plug, "bias2": bias2_plug - var_rem, "delta": bias2_plug - 2.0 * var_rem}


def ade_fde(Y: np.ndarray, Yhat: np.ndarray):
    d = np.linalg.norm((Y - Yhat).reshape(len(Y), PRED, 2), axis=2)
    return d.mean(1), d[:, -1]


# ----------------------------------------------------------------------------- statistics
def cluster_boot(values: np.ndarray, tid: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT):
    """Mean over windows with a trajectory-cluster bootstrap 95% CI. values: [M] or [M, c] (ratio of sums not used)."""
    u, inv = np.unique(tid, return_inverse=True)
    sums = np.zeros((len(u),) + values.shape[1:])
    np.add.at(sums, inv, values)
    cnt = np.bincount(inv, minlength=len(u)).astype(np.float64)
    idx = rng.integers(0, len(u), size=(n_boot, len(u)))
    bs = sums[idx].sum(1) / cnt[idx].sum(1).reshape((n_boot,) + (1,) * (values.ndim - 1))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return float(values.mean()) if values.ndim == 1 else values.mean(0), lo, hi


def dependence(tid: np.ndarray) -> dict:
    _, c = np.unique(tid, return_counts=True)
    return {"windows": int(len(tid)), "tracks": int(len(c)), "top10_share": float(np.sort(c)[::-1][:10].sum() / len(tid))}


def speed_group(speed: np.ndarray) -> np.ndarray:
    return np.where(speed < V_STATIC, "static", np.where(speed < V_MOVING, "slow", "moving"))


# ----------------------------------------------------------------------------- stages
def stage_A(fold, Xtr, Ytr, Xte, Yte, tid_te, grp, rec_te, P, rng) -> dict:
    B, S, Ginv = ols(Xtr, Ytr)
    out = {"trace_Sigma": float(np.trace(S)), "n_train_fit": int(len(Xtr))}
    # Key diagnostic: share of the residual covariance (and of the future second moment) in the discarded directions.
    # Theorem 3's variance saving is q * tr((I-P) Sigma), i.e. this share times the MS variance.
    I24 = np.eye(2 * PRED)
    M_te = Yte.T @ Yte / len(Yte)
    out["share_removed"] = {}
    for name, Pk in P.items():
        Ps = Pk if isinstance(Pk, list) else [Pk]
        out["share_removed"][name] = {
            "Sigma": float(np.mean([np.trace((I24 - Pj) @ S) / np.trace(S) for Pj in Ps])),
            "future_second_moment_test": float(np.mean([np.trace((I24 - Pj) @ M_te) / np.trace(M_te) for Pj in Ps]))}
    # MC2: Lemma 9 (direct reduced-rank least squares == MS @ P)
    Phi = np.kron(bernstein_B(N_MAIN), np.eye(2))
    C = np.linalg.solve(Xtr.T @ Xtr, Xtr.T @ Ytr @ Phi) @ np.linalg.inv(Phi.T @ Phi)
    out["MC2_lemma9_maxdiff"] = float(np.abs(Xte @ C @ Phi.T - Xte @ B @ P["BZ5"]).max())
    # MC3: projector sanity
    out["MC3"] = {k: {"idem": float(np.abs(v @ v - v).max()), "sym": float(np.abs(v - v.T).max()),
                      "rank": int(round(np.trace(v)))} for k, v in P.items() if k != "RAND10"}
    # MC4: Bernstein fit of the ground-truth futures (cm)
    a4, f4 = ade_fde(Yte, Yte @ P["BZ5"])
    out["MC4_gt_fit_cm"] = {"ADE": float(100 * a4.mean()), "FDE": float(100 * f4.mean())}
    res = {}
    for name, Pk in P.items():
        Ps = Pk if isinstance(Pk, list) else [Pk]
        agg = {}
        for j, Pj in enumerate(Ps):
            th = theory_terms(Xte, B, S, Ginv, Pj)
            yhat = Xte @ B @ Pj
            mse = ((Yte - yhat) ** 2).sum(1)
            ade, fde = ade_fde(Yte, yhat)
            vals = {**{k: th[k] for k in ("var_MS", "var_CH", "var_removed", "bias2", "delta")},
                    "test_mse": mse, "ADE": ade, "FDE": fde}
            for k, v in vals.items():
                agg.setdefault(k, []).append(v)
        means = {k: np.mean(v, 0) for k, v in agg.items()}           # per-window, averaged over random draws
        r = {}
        for k, v in means.items():
            m, lo, hi = cluster_boot(v, tid_te, rng)
            r[k] = {"mean": m, "lo": float(lo), "hi": float(hi)}
        r["by_group"] = {g: {k: float(means[k][grp == g].mean()) for k in ("bias2", "var_removed", "delta", "test_mse")}
                         | {"windows": int((grp == g).sum())} for g in ("static", "slow", "moving") if (grp == g).any()}
        if fold == "univ":
            r["by_recording"] = {s: {k: float(means[k][rec_te == s].mean()) for k in ("bias2", "var_removed", "delta", "test_mse")}
                                 for s in np.unique(rec_te)}
        res[name] = r
    # paired empirical difference CH - MS on the test set (per window), with CI
    base = ((Yte - Xte @ B) ** 2).sum(1)
    for name in ("BZ5", "PCA10", "BZ4", "BZ6"):
        d = ((Yte - Xte @ B @ P[name]) ** 2).sum(1) - base
        m, lo, hi = cluster_boot(d, tid_te, rng)
        res[name]["test_mse_minus_MS"] = {"mean": float(m), "lo": float(lo), "hi": float(hi),
                                          "gain_pct": float(-100 * m / base.mean())}
    out["arms"] = res
    return out


def stage_B(Xtr, Ytr, tid_tr, Xte, Yte, P, rng) -> list:
    """Bootstrap-subsampled training sets: empirical estimation variance and test MSE, MS vs BZ5."""
    u, inv = np.unique(tid_tr, return_inverse=True)
    rows_by_track = [np.flatnonzero(inv == k) for k in range(len(u))]
    PB = P["BZ5"]
    _, _, _ = ols(Xtr, Ytr)
    out = []
    for f in FRACTIONS:
        n_tr = max(3, int(round(f * len(u))))
        preds_ms, preds_ch, mse_ms, mse_ch, nwin = [], [], [], [], []
        for _ in range(R_SWEEP):
            pick = rng.integers(0, len(u), n_tr)
            rows = np.concatenate([rows_by_track[k] for k in pick])
            Xs, Ys = (mirror(Xtr[rows], Ytr[rows]) if MIRROR else (Xtr[rows], Ytr[rows]))
            if len(Xs) <= Xs.shape[1] + 5:
                continue
            B = np.linalg.lstsq(Xs, Ys, rcond=None)[0]
            ym = Xte @ B
            yc = ym @ PB
            preds_ms.append(ym); preds_ch.append(yc); nwin.append(len(rows))
            mse_ms.append(((Yte - ym) ** 2).sum(1).mean()); mse_ch.append(((Yte - yc) ** 2).sum(1).mean())
        pm, pc = np.stack(preds_ms), np.stack(preds_ch)
        v_ms = pm.var(0, ddof=1).sum(1).mean()                 # estimation variance, summed over 24 coords
        v_ch = pc.var(0, ddof=1).sum(1).mean()
        b_ms = ((pm.mean(0) - Yte) ** 2).sum(1).mean()          # squared error of the mean fit (bias + noise)
        b_ch = ((pc.mean(0) - Yte) ** 2).sum(1).mean()
        d = np.asarray(mse_ch) - np.asarray(mse_ms)
        out.append({"fraction": f, "train_tracks": n_tr, "train_windows_mean": float(np.mean(nwin)), "R": len(pm),
                    "est_var_MS": float(v_ms), "est_var_CH": float(v_ch), "meanfit_err_MS": float(b_ms),
                    "meanfit_err_CH": float(b_ch), "test_mse_MS": float(np.mean(mse_ms)), "test_mse_CH": float(np.mean(mse_ch)),
                    "delta_mean": float(d.mean()), "delta_sd": float(d.std(ddof=1)), "delta_pos_reps": int((d > 0).sum()),
                    "gain_pct": float(-100 * d.mean() / np.mean(mse_ms))})
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Social-STGCNN datasets/ directory (eth, hotel, univ, zara1, zara2)")
    ap.add_argument("--out", default="ch_thm3_out")
    ap.add_argument("--folds", nargs="*", default=list(FOLDS))
    ap.add_argument("--skip_sweep", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    summary = {"study": "EXP-CH-THM3", "constants": {k: v for k, v in globals().items() if k.isupper() and k != "FOLDS"},
               "folds": {}}
    for fold in a.folds:
        sc = FOLDS[fold]
        Wtr, tid_tr, _ = load_windows(a.data, sc, "train")
        Wte, tid_te, rec_te = load_windows(a.data, sc, "test")
        Ltr, _ = to_local(Wtr); Lte, sp_te = to_local(Wte)
        Xtr, Ytr = design(Ltr); Xte, Yte = design(Lte)
        Xfit, Yfit = mirror(Xtr, Ytr) if MIRROR else (Xtr, Ytr)
        P = subspaces(Yfit, rng)
        fr = {"MC1_windows": {"train": int(len(Wtr)), "test": int(len(Wte)), "expected": EXPECTED_WINDOWS[fold],
                              "match": [int(len(Wtr)), int(len(Wte))] == list(EXPECTED_WINDOWS[fold])},
              "dependence_test": dependence(tid_te), "dependence_train": dependence(tid_tr)}
        fr["A"] = stage_A(fold, Xfit, Yfit, Xte, Yte, tid_te, speed_group(sp_te), rec_te, P, rng)
        if not a.skip_sweep:
            fr["B"] = stage_B(Xtr, Ytr, tid_tr, Xte, Yte, P, rng)
        summary["folds"][fold] = fr
        A = fr["A"]["arms"]
        print(f"[{fold}] share of Sigma removed: " + ", ".join(
            f"{k} {v['Sigma'] * 100:.3f}%" for k, v in fr["A"]["share_removed"].items() if k != "FULL"))
        print(f"[{fold}] windows {fr['MC1_windows']} | BZ5 bias2 {A['BZ5']['bias2']['mean']:.5f} "
              f"var_removed {A['BZ5']['var_removed']['mean']:.6f} delta {A['BZ5']['delta']['mean']:.5f} | "
              f"test gain BZ5 {A['BZ5']['test_mse_minus_MS']['gain_pct']:+.3f}% PCA10 {A['PCA10']['test_mse_minus_MS']['gain_pct']:+.3f}%")
    (out / "CH_THM3_SUMMARY.json").write_text(json.dumps(jsonable(summary), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

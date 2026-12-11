"""Zero-training check of the two ways to tie longitudinal / lateral offsets to walking speed (Phase 58 discussion).

Template proxy: K fixed modes are fitted on one fold's TRAINING windows in each coordinate system, then evaluated
best-of-K on the fold's TEST windows. No network is involved, so this asks only one thing: does the coordinate
system let one shared set of modes serve people walking at different speeds?

Variants (all trajectories in the local frame: origin = last observed position, x = last observed heading)
  T0    fixed templates, no prior                         Y = c_k
  T0cv  constant-velocity prior + fixed residual          Y = t*v + c_k
  TA    option A, speed-scaled Cartesian, no prior        Y_axis = s_axis(v) * c_k,axis
  TAcv  option A, cv prior + speed-scaled residual        Y_axis = t*v_axis + s_axis(v) * c_k,axis
  TB    option B, polar increments of the velocity curve: increment i of mode k =
        ((T/n)|v| + ds_ki) * (cos th_ki, sin th_ki),  P_i = cumsum, Y = B P
        (ds = 0, th = 0 is exactly constant velocity, so TB is compared with the cv variants)
Every template lies in the 5th-order Bezier subspace with P0 = 0, as in the decoder.
Speed law s_axis(v) = (clip(v, 0.10, 2.00) / v_ref) ** beta_axis, fitted on training windows (whiten_fit.fit_speed_law).
Fitting: Lloyd iterations on the squared trajectory error, k-means++ init, 3 restarts; the restart with the lowest
TRAINING objective is evaluated (test windows are never used for fitting or selection).
TB's centroid step (mean ds, circular mean th of the members) is an approximation, so TB is a lower bound on
what polar templates can do.

    python zt_long_lat_modes.py --data <Social-STGCNN datasets/ or EXP-BZ-WHT local_data/ directory> --out zt_out [--K 20]
Needs whiten_fit.py next to it. NumPy and pandas only.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import whiten_fit as WF  # noqa: E402

FOLDS = {"eth": "eth", "hotel": "hotel", "univ": "univ", "zara01": "zara1", "zara02": "zara2"}
TEST_STEMS = {
    "eth": ("biwi_eth",),
    "hotel": ("biwi_hotel",),
    "univ": ("students001", "students003"),
    "zara01": ("crowds_zara01",),
    "zara02": ("crowds_zara02",),
}
MAIN = ("hotel", "univ", "zara01", "zara02")
T, N = WF.T_PRED, WF.N_ORDER
TT = np.arange(1, T + 1, dtype=np.float64)
B = WF.bernstein_B()
PROJ = B @ np.linalg.pinv(B)                       # projection onto the Bezier subspace (P0 = 0)
LMAT = np.tril(np.ones((N, N)))
LINV = np.linalg.inv(LMAT)
V_STATIC, V_MOVING = 0.10, 0.50                    # m/s, bzn_train_utils speed groups
GROUPS = ("static", "slow", "moving")


def windows(root: str, scene: str, split: str, fold: str | None = None) -> np.ndarray:
    W = []
    stgcnn_files = sorted(glob.glob(f"{root}/{scene}/{split}/*.txt"))
    if stgcnn_files:
        for f in stgcnn_files:
            a = np.loadtxt(f)
            a[:, 0] = np.round(a[:, 0] / 10).astype(int)
            for pid in np.unique(a[:, 1]):
                r = a[a[:, 1] == pid]
                r = r[np.argsort(r[:, 0])]
                fr = r[:, 0]
                for s in range(len(r) - 19):
                    if fr[s + 19] - fr[s] == 19:
                        W.append(r[s:s + 20, 2:4])
        return np.asarray(W)

    # Fallback: EXP-BZ-WHT raw 17-column label format ({root}/{fold}/*_train.txt and {test_stem}.txt)
    if fold is None:
        raise FileNotFoundError(f"No files found under {root}/{scene}/{split}/*.txt")
    fold_dir = Path(root) / fold
    all_txt = sorted(fold_dir.glob("*.txt"))
    test_prefixes = TEST_STEMS[fold]
    if split == "test":
        files = [p for p in all_txt if p.stem in test_prefixes]
    elif split == "train":
        files = [p for p in all_txt if p.stem.endswith("_train")]
    else:
        raise ValueError(f"Unsupported split {split!r}")
    if not files:
        raise FileNotFoundError(f"No files found for {fold}/{split} under {fold_dir}")
    for f in files:
        tbl = np.genfromtxt(f, dtype=str)
        if tbl.ndim == 1:
            tbl = tbl[None, :]
        fr_all = np.round(tbl[:, 0].astype(np.float64)).astype(int)
        pid_all = np.round(tbl[:, 1].astype(np.float64)).astype(int)
        xy_all = tbl[:, [13, 15]].astype(np.float64)
        for pid in np.unique(pid_all):
            m = pid_all == pid
            order = np.argsort(fr_all[m])
            fr = fr_all[m][order]
            xy = xy_all[m][order]
            for s in range(len(fr) - 19):
                if fr[s + 19] - fr[s] == 19:
                    W.append(xy[s:s + 20])
    return np.asarray(W)


def to_local(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encoder v2.2 frame rule: last step, else p_T - p_1 (0.05 m/frame threshold), else world x."""
    p7, p6, p0 = W[:, 7], W[:, 6], W[:, 0]
    h, alt = p7 - p6, p7 - p0
    hd = np.where((np.linalg.norm(h, axis=1) >= 0.05)[:, None], h,
                  np.where((np.linalg.norm(alt, axis=1) >= 0.05)[:, None], alt, np.tile([1.0, 0.0], (len(W), 1))))
    hd = hd / np.linalg.norm(hd, axis=1, keepdims=True)
    R = np.stack([hd, np.stack([-hd[:, 1], hd[:, 0]], 1)], 1)
    Y = np.einsum("nij,ntj->nti", R, W[:, 8:] - p7[:, None])
    v = np.einsum("nij,nj->ni", R, p7 - p6)
    return Y, v


def bez(Y: np.ndarray) -> np.ndarray:
    return np.einsum("ts,nsd->ntd", PROJ, Y)


def axis_scale(v: np.ndarray, law: dict | None) -> np.ndarray:
    """[M, 2] per-axis scale (longitudinal, lateral)."""
    if law is None:
        return np.ones((len(v), 2))
    x = np.clip(np.linalg.norm(v, axis=1) / WF.DT, WF.V_LO, WF.V_HI) / law["v_ref"]
    return np.stack([x ** law["beta_long"], x ** law["beta_lat"]], 1)


def kpp(X: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    C = [X[rng.integers(len(X))]]
    d2 = ((X - C[0]) ** 2).sum(1)
    for _ in range(1, K):
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
    return np.asarray(C)


# ---------------------------------------------------------------- scaled Cartesian templates (T0, T0cv, TA, TAcv)
def _err_scaled(X: np.ndarray, S: np.ndarray, C: np.ndarray) -> np.ndarray:
    """[M,K] squared trajectory error of X ~ S * C_k, expanded into matrix products (no [M,K,T,2] tensor)."""
    err = np.zeros((len(X), len(C)))
    for ax in (0, 1):
        Xa, Ca, sa = X[:, :, ax], C[:, :, ax], S[:, ax:ax + 1]
        err += (Xa ** 2).sum(1, keepdims=True) - 2.0 * sa * (Xa @ Ca.T) + sa ** 2 * (Ca ** 2).sum(1)[None]
    return err


def fit_scaled(X: np.ndarray, S: np.ndarray, K: int, seed: int, iters: int = 60):
    """X [M,T,2] targets (residual after the prior), S [M,2] per-axis scales. Model X ~ S * c_k."""
    rng = np.random.default_rng(seed)
    C = kpp((X / S[:, None, :]).reshape(len(X), -1), K, rng).reshape(K, T, 2)
    for _ in range(iters):
        a = _err_scaled(X, S, C).argmin(1)
        H = np.eye(K)[a]                                         # [M,K] one-hot
        for ax in (0, 1):
            num = H.T @ (S[:, ax:ax + 1] * X[:, :, ax])          # [K,T]
            den = H.T @ (S[:, ax] ** 2)                          # [K]
            ok = den > 0
            C[ok, :, ax] = num[ok] / den[ok, None]
    return C, float(_err_scaled(X, S, C).min(1).mean())


def pred_scaled(C: np.ndarray, S: np.ndarray, prior: np.ndarray) -> np.ndarray:
    return prior[:, None] + S[:, None, None, :] * C[None]


# ---------------------------------------------------------------- polar increments (TB)
def polar_params(Y: np.ndarray, v: np.ndarray) -> np.ndarray:
    """[M, N, 2] (ds, th) of the increments of the Bezier fit of Y; base magnitude (T/N)|v|."""
    d = np.einsum("ij,mjd->mid", LINV, np.einsum("ct,mtd->mcd", np.linalg.pinv(B), Y))
    base = (T / N) * np.linalg.norm(v, axis=1)
    return np.stack([np.linalg.norm(d, axis=-1) - base[:, None], np.arctan2(d[..., 1], d[..., 0])], -1)


def _polar_parts(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Y_mk = base_m * U_k + V_k with U_k = B L e_k, V_k = B L (ds_k * e_k), e = (cos th, sin th).
    A negative magnitude base + ds is the same increment as a positive one at th + pi, so no clipping is needed."""
    e = np.stack([np.cos(theta[..., 1]), np.sin(theta[..., 1])], -1)              # [K,N,2]
    U = np.einsum("ts,ksd->ktd", B, np.einsum("ij,kjd->kid", LMAT, e))
    V = np.einsum("ts,ksd->ktd", B, np.einsum("ij,kjd->kid", LMAT, theta[..., :1] * e))
    return U, V


def polar_recon(theta: np.ndarray, v: np.ndarray) -> np.ndarray:
    """theta [K,N,2], v [M,2] -> trajectories [M,K,T,2]."""
    base = (T / N) * np.linalg.norm(v, axis=1)
    U, V = _polar_parts(theta)
    return base[:, None, None, None] * U[None] + V[None]


def _err_polar(Y: np.ndarray, base: np.ndarray, theta: np.ndarray) -> np.ndarray:
    U, V = _polar_parts(theta)
    Xf, Uf, Vf = Y.reshape(len(Y), -1), U.reshape(len(U), -1), V.reshape(len(V), -1)
    b = base[:, None]
    return ((Xf ** 2).sum(1, keepdims=True) + b ** 2 * (Uf ** 2).sum(1)[None] + (Vf ** 2).sum(1)[None]
            - 2.0 * b * (Xf @ Uf.T) - 2.0 * (Xf @ Vf.T) + 2.0 * b * (Uf * Vf).sum(1)[None])


def fit_polar(Y: np.ndarray, v: np.ndarray, K: int, seed: int, iters: int = 40):
    rng = np.random.default_rng(seed)
    G = polar_params(Y, v)
    base = (T / N) * np.linalg.norm(v, axis=1)
    feat = np.concatenate([G[..., 0], np.cos(G[..., 1]), np.sin(G[..., 1])], 1)
    feat = feat / feat.std(0).clip(1e-6)
    a = ((feat[:, None] - kpp(feat, K, rng)[None]) ** 2).sum(-1).argmin(1)
    best = (np.inf, None)
    for _ in range(iters):
        th = np.zeros((K, N, 2))
        for k in range(K):
            m = a == k
            if not m.any():
                m = rng.random(len(G)) < 1.0 / K
            th[k, :, 1] = np.arctan2(np.sin(G[m, :, 1]).mean(0), np.cos(G[m, :, 1]).mean(0))
            # given the angles, ds enters linearly: exact least squares on the members' trajectory error
            e = np.stack([np.cos(th[k, :, 1]), np.sin(th[k, :, 1])], -1)                 # [N,2]
            BLm = B @ LMAT                                                              # [T,N]
            U = BLm @ e                                                                 # [T,2]
            M = np.concatenate([BLm * e[None, :, 0], BLm * e[None, :, 1]], 0)           # [2T,N]
            r = (Y[m] - base[m, None, None] * U[None]).mean(0)                          # [T,2]
            th[k, :, 0] = np.linalg.lstsq(M, np.concatenate([r[:, 0], r[:, 1]]), rcond=None)[0]
        err = _err_polar(Y, base, th)
        obj = float(err.min(1).mean())
        if obj < best[0]:
            best = (obj, th.copy())
        a = err.argmin(1)
    return best[1], best[0]


# ---------------------------------------------------------------- evaluation
def evaluate(pred: np.ndarray, Y: np.ndarray, v: np.ndarray) -> dict:
    e = pred - Y[:, None]
    n = np.linalg.norm(e, axis=-1)
    ade, fde = n.mean(-1), n[:, :, -1]
    kf = fde.argmin(1)
    r = np.arange(len(Y))
    sp = np.linalg.norm(v, axis=1) / WF.DT
    g = np.where(sp < V_STATIC, 0, np.where(sp < V_MOVING, 1, 2))
    out = {"minADE": float(ade.min(1).mean()), "minFDE": float(fde.min(1).mean()),
           "fde_abs_long": float(np.abs(e[r, kf, -1, 0]).mean()), "fde_abs_lat": float(np.abs(e[r, kf, -1, 1]).mean())}
    for i, name in enumerate(GROUPS):
        m = g == i
        out[f"minFDE_{name}"] = float(fde.min(1)[m].mean()) if m.any() else float("nan")
        out[f"n_{name}"] = int(m.sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="zt_out")
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--restarts", type=int, default=3)
    a = ap.parse_args()
    import pandas as pd
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, laws = [], {}
    for fold, scene in FOLDS.items():
        Ytr, vtr = to_local(windows(a.data, scene, "train", fold=fold))
        Yte, vte = to_local(windows(a.data, scene, "test", fold=fold))
        Ytr, Yte_b = bez(Ytr), Yte                      # templates fitted on Bezier-projected targets; tested on raw GT
        dtr = WF.target_increments(Ytr, vtr, "none")
        dcv = WF.target_increments(Ytr, vtr, "cv")
        sp_tr = np.linalg.norm(vtr, axis=1) / WF.DT
        d_m, s_m = WF._mirror(dtr, sp_tr)
        dcv_m, _ = WF._mirror(dcv, sp_tr)
        law_none = WF.fit_speed_law(d_m, s_m, pooled=False)
        law_cv = WF.fit_speed_law(dcv_m, s_m, pooled=False)
        laws[fold] = {"none": {k: law_none[k] for k in ("beta_long", "beta_lat", "v_ref")},
                      "cv": {k: law_cv[k] for k in ("beta_long", "beta_lat", "v_ref")}}
        prior_tr, prior_te = TT[None, :, None] * vtr[:, None], TT[None, :, None] * vte[:, None]
        zeros_tr, zeros_te = np.zeros_like(Ytr), np.zeros_like(Yte)
        specs = {"T0": (None, zeros_tr, zeros_te), "T0cv": (None, prior_tr, prior_te),
                 "TA": (law_none, zeros_tr, zeros_te), "TAcv": (law_cv, prior_tr, prior_te)}
        for name, (law, ptr, pte) in specs.items():
            Str, Ste = axis_scale(vtr, law), axis_scale(vte, law)
            fits = [fit_scaled(Ytr - ptr, Str, a.K, seed) for seed in range(a.restarts)]
            C, obj = min(fits, key=lambda f: f[1])
            C = bez(C)
            r = {"fold": fold, "variant": name, "train_obj": obj, **evaluate(pred_scaled(C, Ste, pte), Yte_b, vte)}
            rows.append(r)
            print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items() if not k.startswith("n_")})
        fits = [fit_polar(Ytr, vtr, a.K, seed) for seed in range(a.restarts)]
        th, obj = min(fits, key=lambda f: f[1])
        r = {"fold": fold, "variant": "TB", "train_obj": obj, **evaluate(polar_recon(th, vte), Yte_b, vte)}
        rows.append(r)
        print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items() if not k.startswith("n_")})
    df = pd.DataFrame(rows)
    df.to_csv(out / "zt_long_lat_modes_by_fold.csv", index=False)
    macro = df[df.fold.isin(MAIN)].groupby("variant")[["minADE", "minFDE", "minFDE_static", "minFDE_slow",
                                                       "minFDE_moving", "fde_abs_long", "fde_abs_lat"]].mean()
    macro.to_csv(out / "zt_long_lat_modes_macro4.csv")
    (out / "zt_speed_laws.json").write_text(json.dumps(laws, indent=2) + "\n", encoding="utf-8")
    print("\nmacro4 (hotel, univ, zara01, zara02):\n", macro.round(4).to_string())


if __name__ == "__main__":
    main()

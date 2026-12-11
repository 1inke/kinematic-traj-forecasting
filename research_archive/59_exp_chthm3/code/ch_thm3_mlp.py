"""EXP-CH-THM3 Stage C (nonlinear): does a learned multi-step head put estimation noise into the directions that the
anchored Bernstein subspace discards?  Same data, frames and features as ch_thm3_check.py.

Arms (same MLP trunk 15 -> w -> w, GELU; squared loss summed over the 24 outputs; mirror augmentation):
    MS      head Linear(w, 24)                       w = 64
    MS_w58  head Linear(w, 24), trunk width 58        total parameters within 1.2% of CH (capacity control)
    CH      head Linear(w, 10) then fixed Phi^T       (Bernstein n = 5, P0 = 0: the decoder's head), w = 64

Per fold x data fraction x seed: each seed draws its own trajectory-bootstrap training sample and initialisation, so the
spread across seeds is the total estimation variance of the training procedure.

Reported on the test windows (sum over 24 coordinates, mean over windows):
    test_mse                 E||y - yhat||^2, mean over seeds (and the paired CH - MS difference per seed)
    est_var                  across-seed variance of yhat
    est_var_share_removed    tr((I-P) Cov_seed(yhat)) / tr(Cov_seed(yhat))   <- key quantity (0 for CH by construction)
    mean_pred_share_removed  ||ybar (I-P)||^2 / ||ybar||^2 of the seed-mean prediction (out-of-subspace signal)

    python ch_thm3_mlp.py --data <Social-STGCNN datasets dir> --out ch_thm3_out [--folds univ zara01] [--seeds 5]
Needs ch_thm3_check.py in the same folder; NumPy + PyTorch (CPU is enough).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch_thm3_check as C  # noqa: E402

FRACTIONS_C = (0.03, 0.3, 1.0)
EPOCHS = 30
BATCH = 256
LR = 1.0e-3
WIDTH, WIDTH_MATCHED = 64, 58
SEED0 = 7000


class Net(nn.Module):
    def __init__(self, w: int, out: int, Phi: np.ndarray | None):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(15, w), nn.GELU(), nn.Linear(w, w), nn.GELU())
        self.head = nn.Linear(w, out)
        self.register_buffer("PhiT", None if Phi is None else torch.tensor(Phi.T, dtype=torch.float32))

    def forward(self, x):
        z = self.head(self.trunk(x))
        return z if self.PhiT is None else z @ self.PhiT


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def train_one(arm: str, Xtr, Ytr, Xte, seed: int, Phi):
    torch.manual_seed(seed)
    w = WIDTH_MATCHED if arm == "MS_w58" else WIDTH
    net = Net(w, 10 if arm == "CH" else 24, Phi if arm == "CH" else None)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    X, Y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ytr, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), BATCH):
            b = perm[i:i + BATCH]
            loss = ((net(X[b]) - Y[b]) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return net(torch.tensor(Xte, dtype=torch.float32)).numpy().astype(np.float64), n_params(net)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="ch_thm3_out")
    ap.add_argument("--folds", nargs="*", default=list(C.FOLDS))
    ap.add_argument("--fractions", nargs="*", type=float, default=list(FRACTIONS_C))
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    Phi = np.kron(C.bernstein_B(C.N_MAIN), np.eye(2))
    P = C.projector(Phi)
    I24 = np.eye(2 * C.PRED)
    res = {"study": "EXP-CH-THM3-C", "constants": {"FRACTIONS_C": a.fractions, "EPOCHS": EPOCHS, "BATCH": BATCH, "LR": LR,
                                                   "WIDTH": WIDTH, "WIDTH_MATCHED": WIDTH_MATCHED, "SEED0": SEED0,
                                                   "seeds": a.seeds, "MIRROR": C.MIRROR}, "folds": {}}
    for fold in a.folds:
        sc = C.FOLDS[fold]
        Wtr, tid_tr, _ = C.load_windows(a.data, sc, "train")
        Wte, tid_te, _ = C.load_windows(a.data, sc, "test")
        Xtr, Ytr = C.design(C.to_local(Wtr)[0]); Xte, Yte = C.design(C.to_local(Wte)[0])
        mu, sd = Xtr[:, :-1].mean(0), Xtr[:, :-1].std(0) + 1e-6          # standardise history (constant kept)
        std = lambda X: np.concatenate([(X[:, :-1] - mu) / sd, X[:, -1:]], 1)  # noqa: E731
        u, inv = np.unique(tid_tr, return_inverse=True)
        rows_by_track = [np.flatnonzero(inv == k) for k in range(len(u))]
        fr_out = {}
        for f in a.fractions:
            rng = np.random.default_rng(C.SEED + int(1000 * f))
            preds = {arm: [] for arm in ("MS", "MS_w58", "CH")}
            npar, t0 = {}, time.time()
            for s in range(a.seeds):
                pick = rng.integers(0, len(u), max(3, int(round(f * len(u)))))
                rows = np.concatenate([rows_by_track[k] for k in pick])
                Xs, Ys = C.mirror(Xtr[rows], Ytr[rows]) if C.MIRROR else (Xtr[rows], Ytr[rows])
                for arm in preds:
                    yhat, npar[arm] = train_one(arm, std(Xs), Ys, std(Xte), SEED0 + s, Phi)
                    preds[arm].append(yhat)
            r = {"train_tracks": int(round(f * len(u))), "params": npar, "seconds": round(time.time() - t0, 1)}
            mse_seed = {}
            for arm, L in preds.items():
                Pr = np.stack(L)                                            # [S, M, 24]
                ybar = Pr.mean(0)
                Cs = np.einsum("smi,smj->mij", Pr - ybar, Pr - ybar) / max(1, len(Pr) - 1)   # [M,24,24]
                tr_all = np.trace(Cs, axis1=1, axis2=2)
                tr_rem = np.einsum("ij,mji->m", I24 - P, Cs)
                mse_seed[arm] = ((Yte[None] - Pr) ** 2).sum(2).mean(1)      # [S]
                ade = np.linalg.norm((Yte[None] - Pr).reshape(len(Pr), len(Yte), C.PRED, 2), axis=3).mean((1, 2))
                r[arm] = {"test_mse": float(mse_seed[arm].mean()), "test_mse_seeds": mse_seed[arm].tolist(),
                          "ADE_seeds": ade.tolist(), "est_var": float(tr_all.mean()),
                          "est_var_share_removed": float(tr_rem.sum() / max(tr_all.sum(), 1e-300)),
                          "meanfit_err": float(((ybar - Yte) ** 2).sum(1).mean()),
                          "mean_pred_share_removed": float(((ybar @ (I24 - P)) ** 2).sum() / (ybar ** 2).sum())}
            for ref in ("MS", "MS_w58"):
                d = mse_seed["CH"] - mse_seed[ref]
                r[f"CH_minus_{ref}"] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else None,
                                        "neg_seeds": int((d < 0).sum()), "gain_pct": float(-100 * d.mean() / mse_seed[ref].mean())}
            fr_out[str(f)] = r
            print(f"[{fold} f={f}] " + " | ".join(
                f"{arm}: mse {r[arm]['test_mse']:.4f} var {r[arm]['est_var']:.2e} share_rm {100 * r[arm]['est_var_share_removed']:.2f}%"
                for arm in preds) + f" | CH vs MS {r['CH_minus_MS']['gain_pct']:+.3f}% ({r['CH_minus_MS']['neg_seeds']}/{a.seeds}),"
                f" vs MS_w58 {r['CH_minus_MS_w58']['gain_pct']:+.3f}% | params {npar} | {r['seconds']} s")
        res["folds"][fold] = {"dependence_test": C.dependence(tid_te), "fractions": fr_out}
    (out / "CH_THM3_C_SUMMARY.json").write_text(json.dumps(C.jsonable(res), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

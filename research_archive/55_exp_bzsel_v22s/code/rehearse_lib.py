"""Prior-level gate rehearsal helpers (public ETH/UCY, sstgcnn split). No network training."""
import glob
import os

import numpy as np
import pandas as pd
import torch

ROOT = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache/sstgcnn/datasets")
SCENES = ["eth", "hotel", "univ", "zara1", "zara2"]


def load_windows(scene, split):
    W, SC = [], []
    for fp in sorted(glob.glob(os.path.join(ROOT, scene, split, "*.txt"))):
        a = np.loadtxt(fp)
        frames = np.unique(a[:, 0]); fl = frames.tolist(); fd = {f: a[a[:, 0] == f] for f in frames}
        bn = os.path.basename(fp)
        for i in range(len(frames) - 19):
            seq = np.concatenate([fd[f] for f in frames[i:i + 20]])
            for pid in np.unique(seq[:, 1]):
                s = seq[seq[:, 1] == pid]
                if len(s) != 20 or fl.index(s[0, 0]) != i:
                    continue
                W.append(s[:, 2:4]); SC.append(f"{bn}:{i}")
    return np.array(W), np.array(SC)


def vbank(W):
    obs = W[:, :8]; d = np.diff(obs, axis=1); t = np.arange(8) - 7.0
    A = np.stack([np.ones(8), t], 1)
    ls = np.linalg.lstsq(A, obs.transpose(1, 0, 2).reshape(8, -1), rcond=None)[0][1].reshape(-1, 2)
    return np.stack([np.zeros_like(d[:, -1]), d[:, -1], d[:, -2:].mean(1), d[:, -4:].mean(1), ls], 1)


def a2_rel(W):
    """== bezier_decoder_v4.rel_second_diff: mean|d2p| / (mean|dp| + 0.02) over the 8 observed frames."""
    d = np.diff(W[:, :8], axis=1); a = np.diff(d, axis=1)
    return np.linalg.norm(a, axis=2).mean(1) / (np.linalg.norm(d, axis=2).mean(1) + 0.02)


def phi(W, kind):
    vb = vbank(W)
    sp = np.linalg.norm(vb[:, 1:], axis=-1); jit = np.linalg.norm(vb[:, 1] - vb[:, 4], axis=-1, keepdims=True)
    f = [np.ones((len(W), 1)), np.log(np.concatenate([sp, jit], 1) + 0.02)]
    if kind == "phi6":
        f.append(np.log(a2_rel(W) + 0.05)[:, None])
    return np.concatenate(f, 1).astype(np.float32), vb


def fit_gate(P, vb, end, iters=600):
    torch.manual_seed(0)
    P = torch.tensor(P); V = torch.tensor(vb, dtype=torch.float32); Y = torch.tensor(end, dtype=torch.float32)
    A = torch.zeros(P.shape[1], 5, requires_grad=True)
    with torch.no_grad():
        A[0, 1] = 2.0
    opt = torch.optim.Adam([A], lr=0.05)
    for _ in range(iters):
        w = torch.softmax(P @ A, -1)
        loss = (12 * (w[..., None] * V).sum(1) - Y).norm(dim=-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return A.detach()


def noisy_scenes(W, sc, sigma, p=0.5, seed=0):
    rng = np.random.default_rng(seed); W = W.copy(); us = np.unique(sc)
    sel = set(us[rng.random(len(us)) < p]); m = np.array([s in sel for s in sc])
    W[m, :8] += rng.normal(0, sigma, size=(m.sum(), 8, 2))
    return W


def run(configs):
    TE = {s: load_windows(s, "test") for s in SCENES}
    TR = {s: load_windows(s, "train") for s in SCENES}
    rows = []
    for s in SCENES:
        Wtr, sctr = TR[s]; Wte, _ = TE[s]; ete = Wte[:, -1] - Wte[:, 7]
        vte = vbank(Wte); mv = np.linalg.norm(vte[:, 1], axis=1) / 0.4 >= 0.5
        sl = (np.linalg.norm(vte[:, 1], axis=1) / 0.4 < 0.5)
        r = {"scene": s, "last": np.linalg.norm(ete - 12 * vte[:, 1], axis=1).mean()}
        for kind, sig in configs:
            Wa = noisy_scenes(Wtr, sctr, sig) if sig > 0 else Wtr
            P, vb = phi(Wa, kind); A = fit_gate(P, vb, Wa[:, -1] - Wa[:, 7])
            Pte, _ = phi(Wte, kind); w = torch.softmax(torch.tensor(Pte) @ A, -1).numpy()
            tag = f"{kind}_{int(round(sig * 100))}cm"
            r[tag] = np.linalg.norm(ete - 12 * (w[..., None] * vte).sum(1), axis=1).mean()
            r[tag + "|wl_mv"] = w[mv, 1].mean(); r[tag + "|wl_slow"] = w[sl, 1].mean()
        rows.append(r)
    return pd.DataFrame(rows).set_index("scene")

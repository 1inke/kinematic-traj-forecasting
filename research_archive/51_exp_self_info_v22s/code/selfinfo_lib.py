"""EXP-SELF-INFO library.

T1 (intervention): train the Phase 48 R_ART configuration with the observed history truncated to the last k frames
    (k in {2, 4, 8}); SELF = second stage admits nobody (Phase 49 E1_SELF encoder), BASE = normal A0 encoder.
T2 (diagnostic): track-grouped cross-fitted probes that compare how much information about the future
    (endpoint / mid-point deviation from constant velocity, speed change) is present in raw history features
    (last 2 / 4 / 8 frames) and in the trained encoder output E.

All thresholds below were fixed on 2026-12-08 BEFORE the public-data rehearsal and before any formal run.
Run with PYTHONPATH=<repo>/research_archive/48_demo_fair_v22s/code:<repo>/research_archive/49_exp_where_v22s/code:<this dir>.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

# ---------------------------------------------------------------------------------------------------------------
# Fixed parameters (pre-registered)
# ---------------------------------------------------------------------------------------------------------------
FULL_OBS = 8
PRED = 12
SEEDS = (42, 43, 44)
FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
PRIMARY_FOLDS = ("hotel", "univ", "zara01", "zara02")  # eth: 44 test tracks / 364 windows -> sensitivity only
T1_STAGE_A = ("T1_SELF_K2", "T1_SELF_K8")
T1_STAGE_B = ("T1_SELF_K4", "T1_BASE_K2", "T1_BASE_K8")
T1_ALL = T1_STAGE_A + T1_STAGE_B

# T1 decision rule (minFDE, gain of K8 over K2, macro over the 4 primary folds)
T1_INFORMATIVE_GAIN_PCT = 3.0   # >= 3% and CI lower bound > 0
T1_NULL_ABS_PCT = 1.0           # |gain| < 1% ...
T1_NULL_CI_PCT = 2.0            # ... and the whole 95% CI inside (-2%, +2%)
T1_MIN_FOLDS_SAME_SIGN = 3      # of the 4 primary folds
T1_MIN_SEED_PAIRS = 7           # of 9 seed pairs (macro)

# T2 decision rule (MLP probe, target "end", relative MSE reduction)
T2_INFORMATIVE_REL_PCT = 5.0    # >= 5% with CI lower bound > 0 ...
T2_NULL_REL_PCT = 1.0           # < 1% (CI upper < 2%) ...
T2_NULL_CI_PCT = 2.0
T2_MIN_FOLDS = 3                # ... in >= 3 of the 4 primary folds
T2_MIN_SEEDS = 2                # E-based contrasts: >= 2 of 3 model seeds individually pass

# Manipulation checks
MC_PIPE_TOL_PCT = 2.0           # MC-T1b: K8 arms vs Phase 49 E1_SELF / Phase 48 R_ART, 3-seed mean minFDE
MC_FRAME_TOL = 1.0e-5           # MC-T2a: numpy canonical frame vs model frame (windows with |v_last| >= EPS_V)
MC_PROBE_LEAK_PCT = 2.0         # MC-T2b: probe(E_SELF_K2) may beat probe(R2) by at most 2% (it only saw 2 frames)

BOOT_B = 2000
BOOT_SEED = 20261208
SPLIT_SEED = 20261208
N_OUTER = 5
MLP_SEEDS = (0, 1, 2)
EPS_V = 0.05                    # m / step, same as EncoderV22SpecConfig.eps_v
TARGETS = ("end", "mid", "spd")
PRIMARY_TARGET = "end"


# ---------------------------------------------------------------------------------------------------------------
# T1: history-truncated model
# ---------------------------------------------------------------------------------------------------------------
def parse_t1_arm(arm: str) -> tuple[str, int]:
    parts = arm.split("_")
    if len(parts) != 3 or parts[0] != "T1" or parts[1] not in ("SELF", "BASE") or not parts[2].startswith("K"):
        raise ValueError(f"bad T1 arm {arm!r}; expected T1_SELF_K<k> or T1_BASE_K<k>")
    k = int(parts[2][1:])
    if not 2 <= k <= FULL_OBS:
        raise ValueError(f"k must be in [2, {FULL_OBS}], got {k}")
    return parts[1], k


def _left_pad_time(x: Tensor, s: int, fill) -> Tensor:
    if s <= 0:
        return x
    shape = list(x.shape)
    shape[-1] = s
    pad = torch.full(shape, fill, dtype=x.dtype, device=x.device)
    return torch.cat((pad, x), dim=-1)


class HistTruncModel(nn.Module):
    """Feeds only the last k observed frames to the wrapped model.

    The dataset, the target windows and every evaluation metric stay on the full 8-frame windows (metrics_v21 uses
    the last 3 past frames and the mean observed speed, so the past passed to it must not change between arms).
    Per-frame selection statistics returned in aux are left-padded to 8 frames and the caller's avail_mask is set to
    False on the dropped frames IN PLACE, so the caller's mean_k_star / zero_nb_rate count only the k frames the model
    actually saw. The loss (decoder_v2b_loss) only reads Y_local, logits, p_ref and R, which are unaffected.
    """

    def __init__(self, inner: nn.Module, k: int, full_len: int = FULL_OBS) -> None:
        super().__init__()
        self.inner = inner
        self.k = int(k)
        self.full_len = int(full_len)

    @property
    def encoder(self) -> nn.Module:
        return self.inner.encoder

    @property
    def decoder(self) -> nn.Module:
        return self.inner.decoder

    def set_batch_future(self, future: Tensor, target_mask: Tensor) -> None:
        self.inner.set_batch_future(future, target_mask)

    def truncate(self, P: Tensor, avail_mask: Tensor) -> tuple[Tensor, Tensor]:
        s = P.shape[2] - self.k
        return P[:, :, s:].contiguous(), avail_mask[:, :, s:].contiguous()

    def forward(self, P: Tensor, avail_mask: Tensor, agent_mask: Tensor, p_cur=None, target_mask=None, *,
                state_ablation=None, **_unused):
        t = P.shape[2]
        if t != self.full_len:
            raise ValueError(f"HistTruncModel expects {self.full_len} observed frames, got {t}")
        s = t - self.k
        if s == 0:
            Yw, lg, aux = self.inner(P, avail_mask, agent_mask, p_cur=p_cur, target_mask=target_mask,
                                     state_ablation=state_ablation)
            aux["hist_k"] = self.k
            return Yw, lg, aux
        P_k, av_k = self.truncate(P, avail_mask)
        Yw, lg, aux = self.inner(P_k, av_k, agent_mask, p_cur=p_cur, target_mask=target_mask,
                                 state_ablation=state_ablation)
        for key, fill in (("m_nb", False), ("pool_avail", False), ("pi_self", 0.0), ("jaccard_diff", 0.0)):
            aux[key] = _left_pad_time(aux[key], s, fill)
        with torch.no_grad():
            avail_mask[:, :, :s] = False
        aux["hist_k"] = self.k
        return Yw, lg, aux


def build_t1_model(arm: str, device: str, seed: int):
    """Same construction order and RNG use as where_lib.build_e1_model, so T1_*_K8 == E1_SELF / E1_BASE at init."""
    from arms_demo_fair import ARM_SPECS_DEMO_FAIR
    from art_decoder import ARTNonARDecoder
    from encoder_v22s import EncoderV22Spec
    import where_lib as W

    kind, k = parse_t1_arm(arm)
    torch.manual_seed(seed)
    spec = ARM_SPECS_DEMO_FAIR["R_ART"]
    cfg = copy.deepcopy(spec["enc_cfg"])
    cfg.obs_len = k
    enc_cls = W.make_self_only_encoder(EncoderV22Spec) if kind == "SELF" else EncoderV22Spec
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=PRED, dropout=cfg.dropout)
    inner = W.OracleModel(enc_cls(cfg), dec, "zero")
    return HistTruncModel(inner, k).to(device), spec


@torch.no_grad()
def dump_embeddings(model: HistTruncModel, ds, device: str, batch_size: int = 32, n_check_batches: int = 3) -> tuple[dict, dict]:
    """Per target window: encoder output E (= decoder input in mode 'zero'), model frame, full 8-frame past, future.

    Also runs MC-T1a: perturbing frames older than the k kept frames must leave E bit-identical (k < 8);
    perturbing the second-to-last frame must change E (positive control).
    """
    from torch.utils.data import DataLoader
    from eth_ucy_untruncated import SceneBatchSampler, collate_scenes

    model.eval()
    enc = model.encoder
    p_cur = enc.cfg.p_target
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)
    cols: dict[str, list] = {k: [] for k in ("E", "R", "p_ref", "past", "future", "n_adm", "keys", "tracks", "recs")}
    old_max, recent_min_batch, n_checked = 0.0, float("inf"), 0
    for bi, batch in enumerate(loader):
        past = batch["past"].to(device)
        avail = batch["avail_mask"].to(device)
        agent = batch["agent_mask"].to(device)
        tmask = batch["target_mask"]
        P_k, av_k = model.truncate(past, avail)
        E, (p_ref, R), aux = enc(P_k, av_k, agent, p_cur=p_cur)
        if bi < n_check_batches:
            g = torch.Generator().manual_seed(1000 + bi)
            noise = torch.randn(past.shape, generator=g).to(device)
            s = past.shape[2] - model.k
            am = agent.bool()
            if s > 0:
                p2 = past.clone()
                p2[:, :, :s] += noise[:, :, :s]
                E2 = enc(*model.truncate(p2, avail), agent, p_cur=p_cur)[0]
                old_max = max(old_max, float((E2 - E)[am].abs().max().item()))
            p3 = past.clone()
            p3[:, :, -2] += 0.3 * noise[:, :, -2]
            E3 = enc(*model.truncate(p3, avail), agent, p_cur=p_cur)[0]
            recent_min_batch = min(recent_min_batch, float((E3 - E)[am].abs().max().item()))
            n_checked += 1
        tm = tmask.to(device)
        if not tm.any():
            continue
        m_nb = aux["m_nb"]
        n_adm = m_nb.sum(dim=2).to(torch.float32).mean(dim=-1) if m_nb.shape[2] > 0 else E.new_zeros(E.shape[:2])
        cols["E"].append(E[tm].cpu().numpy().astype(np.float32))
        cols["R"].append(R[tm].cpu().numpy().astype(np.float64))
        cols["p_ref"].append(p_ref[tm].cpu().numpy().astype(np.float64))
        cols["past"].append(batch["past"][tmask].numpy().astype(np.float64))
        cols["future"].append(batch["future"][tmask].numpy().astype(np.float64))
        cols["n_adm"].append(n_adm[tm].cpu().numpy().astype(np.float32))
        b_idx, n_idx = torch.where(tmask)
        peds = batch["ped_ids"][b_idx, n_idx].numpy()
        for b, ped in zip(b_idx.tolist(), peds.tolist()):
            rec, t0 = batch["recording"][b], batch["frame_t0"][b]
            cols["keys"].append(f"{rec}|{t0}|{ped}")
            cols["tracks"].append(f"{rec}|{ped}")
            cols["recs"].append(rec)
    out = {k: (np.concatenate(v, axis=0) if k not in ("keys", "tracks", "recs") else np.array(v)) for k, v in cols.items()}
    checks = {
        "k": model.k,
        "n_windows": int(len(out["keys"])),
        "n_tracks": int(len(set(out["tracks"].tolist()))),
        "mc_t1a_batches_checked": n_checked,
        "mc_t1a_old_frames_max_abs_dE": old_max if model.k < FULL_OBS else None,
        "mc_t1a_recent_frame_min_batch_max_abs_dE": recent_min_batch,
        "mc_t1a_pass": bool((model.k == FULL_OBS or old_max == 0.0) and recent_min_batch > 1e-6),
        "mean_admitted_per_frame": float(out["n_adm"].mean()) if len(out["n_adm"]) else None,
    }
    return out, checks


# ---------------------------------------------------------------------------------------------------------------
# T2: features, targets, probes, statistics (numpy / torch-cpu)
# ---------------------------------------------------------------------------------------------------------------
def canonical_frame_np(past: np.ndarray, eps_v: float = EPS_V) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R (columns = local x, local y in world coords) from the LAST displacement only; world frame if slow.

    Equals EncoderV22Spec.compute_local_frames when |v_last| >= eps_v (MC-T2a). For slower windows the model falls back
    to a multi-frame displacement; the probe frame does not, so that no feature set gets older-frame information
    through the frame itself. Returns (R [M,2,2], fast mask [M]).
    """
    v = past[:, -1] - past[:, -2]
    nv = np.linalg.norm(v, axis=-1)
    fast = nv >= eps_v
    h = np.tile(np.array([1.0, 0.0]), (len(past), 1))
    h[fast] = v[fast] / nv[fast, None]
    c, s = h[:, 0], h[:, 1]
    R = np.stack((np.stack((c, -s), axis=-1), np.stack((s, c), axis=-1)), axis=-2)
    return R, fast


def to_local(R: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.einsum("mji,m...j->m...i", R, vec)


def raw_features(past: np.ndarray, R: np.ndarray, k: int) -> np.ndarray:
    """Raw self-history features from the last k frames only, in the probe frame.

    positions of frames 8-k..6 relative to the last frame (2(k-1)), velocities of frames 9-k..8 (2(k-1)), speeds (k-1).
    k=2 -> 5 dims (velocity only), k=4 -> 15, k=8 -> 35.
    """
    loc = to_local(R, past - past[:, -1:, :])
    vel = np.diff(loc, axis=1)
    spd = np.linalg.norm(vel, axis=-1)
    s = FULL_OBS - k
    m = len(past)
    return np.concatenate((loc[:, s:FULL_OBS - 1].reshape(m, -1), vel[:, s:].reshape(m, -1), spd[:, s:]), axis=1)


def probe_targets(past: np.ndarray, future: np.ndarray, R: np.ndarray) -> dict[str, np.ndarray]:
    """end / mid: deviation of the true position at t+12 / t+6 from constant-velocity extrapolation (local, metres);
    spd: log((mean future step speed + 0.05) / (last observed step speed + 0.05))."""
    v_loc = to_local(R, past[:, -1] - past[:, -2])
    fut = to_local(R, future - past[:, -1:, :])
    steps = np.linalg.norm(np.diff(np.concatenate((np.zeros_like(fut[:, :1]), fut), axis=1), axis=1), axis=-1)
    return {
        "end": fut[:, PRED - 1] - PRED * v_loc,
        "mid": fut[:, 5] - 6.0 * v_loc,
        "spd": np.log((steps.mean(axis=1) + 0.05) / (np.linalg.norm(v_loc, axis=-1) + 0.05))[:, None],
    }


def group_folds(tracks: np.ndarray, n_folds: int = N_OUTER, seed: int = SPLIT_SEED) -> np.ndarray:
    uniq = np.unique(tracks)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = np.empty(len(uniq), dtype=np.int64)
    fold_of[perm] = np.arange(len(uniq)) % n_folds
    return fold_of[np.searchsorted(uniq, tracks)]


def _standardize(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def ridge_fit_predict(Xtr, Ytr, Xte, groups_tr, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)) -> np.ndarray:
    """Standardised ridge; alpha chosen by 3-fold track-grouped inner CV on the probe-training part only."""
    def fit(X, Y, a):
        Xs, _ = _standardize(X, X)
        mu, sd = X.mean(0), np.where(X.std(0) > 1e-8, X.std(0), 1.0)
        ym = Y.mean(0)
        A = Xs.T @ Xs + a * np.eye(Xs.shape[1])
        W = np.linalg.solve(A, Xs.T @ (Y - ym))
        return lambda Z: ((Z - mu) / sd) @ W + ym

    inner = group_folds(groups_tr, n_folds=3, seed=SPLIT_SEED + 1)
    best_a, best_err = alphas[0], np.inf
    for a in alphas:
        err = 0.0
        for f in range(3):
            tr, va = inner != f, inner == f
            if tr.sum() < 5 or va.sum() < 1:
                continue
            err += float(((fit(Xtr[tr], Ytr[tr], a)(Xtr[va]) - Ytr[va]) ** 2).sum())
        if err < best_err:
            best_a, best_err = a, err
    return fit(Xtr, Ytr, best_a)(Xte)


def mlp_fit_predict(Xtr, Ytr, Xte, groups_tr, seed: int, hidden: int = 64, max_steps: int = 3000, lr: float = 1e-3,
                    wd: float = 1e-4, eval_every: int = 10, patience: int = 300) -> np.ndarray:
    """2-hidden-layer GELU MLP, full-batch AdamW, early stopping on a 20% track-grouped split of the probe-training part."""
    g = torch.Generator().manual_seed(int(seed))
    inner = group_folds(groups_tr, n_folds=5, seed=SPLIT_SEED + 2 + int(seed))
    fit_m, es_m = inner != 0, inner == 0
    if es_m.sum() == 0 or fit_m.sum() == 0:
        fit_m = es_m = np.ones(len(Xtr), dtype=bool)
    Xf, Xe_ = Xtr[fit_m], Xtr[es_m]
    mu, sd = Xf.mean(0), np.where(Xf.std(0) > 1e-8, Xf.std(0), 1.0)
    ym, ys = Ytr[fit_m].mean(0), np.where(Ytr[fit_m].std(0) > 1e-8, Ytr[fit_m].std(0), 1.0)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    xf, yf = T((Xf - mu) / sd), T((Ytr[fit_m] - ym) / ys)
    xe, ye = T((Xe_ - mu) / sd), T((Ytr[es_m] - ym) / ys)
    xt = T((Xte - mu) / sd)
    d_in, d_out = xf.shape[1], yf.shape[1]
    lin = []
    for a, b in ((d_in, hidden), (hidden, hidden), (hidden, d_out)):
        layer = nn.Linear(a, b)
        bound = 1.0 / np.sqrt(a)
        with torch.no_grad():
            layer.weight.uniform_(-bound, bound, generator=g)
            layer.bias.uniform_(-bound, bound, generator=g)
        lin.append(layer)
    net = nn.Sequential(lin[0], nn.GELU(), lin[1], nn.GELU(), lin[2])
    import os as _os
    dev = _os.environ.get("SELFINFO_PROBE_DEVICE", "cpu")
    if dev != "cpu" and torch.cuda.is_available():
        net = net.to(dev)
        xf, yf, xe, ye, xt = xf.to(dev), yf.to(dev), xe.to(dev), ye.to(dev), xt.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    best, best_state, since = np.inf, None, 0
    for step in range(max_steps):
        opt.zero_grad(set_to_none=True)
        loss = ((net(xf) - yf) ** 2).mean()
        loss.backward()
        opt.step()
        if step % eval_every == 0:
            with torch.no_grad():
                v = float(((net(xe) - ye) ** 2).mean().item())
            if v < best - 1e-7:
                best, best_state, since = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
            else:
                since += eval_every
                if since >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    with torch.no_grad():
        return net(xt).detach().cpu().numpy().astype(np.float64) * ys + ym


def crossfit_se(X: np.ndarray, Y: np.ndarray, tracks: np.ndarray, kind: str, split_seed: int = SPLIT_SEED,
                mlp_seeds=MLP_SEEDS) -> np.ndarray:
    """Per-window squared error (summed over target dims) of out-of-fold predictions; folds grouped by track."""
    folds = group_folds(tracks, N_OUTER, split_seed)
    pred = np.zeros_like(Y, dtype=np.float64)
    for f in range(N_OUTER):
        tr, te = folds != f, folds == f
        if te.sum() == 0:
            continue
        if kind == "mean":
            pred[te] = Y[tr].mean(axis=0)
        elif kind == "ridge":
            pred[te] = ridge_fit_predict(X[tr], Y[tr], X[te], tracks[tr])
        elif kind == "mlp":
            pred[te] = np.mean([mlp_fit_predict(X[tr], Y[tr], X[te], tracks[tr], seed=s) for s in mlp_seeds], axis=0)
        else:
            raise ValueError(kind)
    return ((pred - Y) ** 2).sum(axis=1)


def fit_on_predict_se(Xtr, Ytr, groups_tr, Xte, Yte, kind: str, mlp_seeds=MLP_SEEDS) -> np.ndarray:
    """Protocol P-B: fit the probe on another split (e.g. validation windows), score on test windows."""
    if kind == "mean":
        pred = np.broadcast_to(Ytr.mean(axis=0), Yte.shape)
    elif kind == "ridge":
        pred = ridge_fit_predict(Xtr, Ytr, Xte, groups_tr)
    else:
        pred = np.mean([mlp_fit_predict(Xtr, Ytr, Xte, groups_tr, seed=s) for s in mlp_seeds], axis=0)
    return ((pred - Yte) ** 2).sum(axis=1)


def paired_rel(se_a: np.ndarray, se_b: np.ndarray, tracks: np.ndarray, B: int = BOOT_B, seed: int = BOOT_SEED) -> dict[str, Any]:
    """rel_pct = (mean se_b - mean se_a) / mean se_b * 100 (positive: a has lower error). Track-cluster bootstrap CI."""
    uniq, inv = np.unique(tracks, return_inverse=True)
    sa = np.bincount(inv, weights=se_a, minlength=len(uniq))
    sb = np.bincount(inv, weights=se_b, minlength=len(uniq))
    rel = (sb.sum() - sa.sum()) / sb.sum() * 100.0
    rng = np.random.default_rng(seed)
    draws = np.empty(B)
    u = len(uniq)
    for i in range(B):
        idx = rng.integers(0, u, size=u)
        tb = sb[idx].sum()
        draws[i] = (tb - sa[idx].sum()) / tb * 100.0 if tb > 0 else 0.0
    lo, hi = np.percentile(draws, [2.5, 97.5])
    diff = np.abs(sb - sa)
    top10 = float(np.sort(diff)[::-1][:10].sum() / diff.sum()) if diff.sum() > 0 else 0.0
    return {"rel_pct": float(rel), "ci": [float(lo), float(hi)], "n_windows": int(len(se_a)), "n_tracks": int(u),
            "top10_track_share_abs": top10}


def skill_pct(se: np.ndarray, se_mean: np.ndarray) -> float:
    """R^2-like skill against the cross-fitted mean predictor (percent)."""
    return float((1.0 - se.sum() / se_mean.sum()) * 100.0)


def classify_t2(per_fold: dict[str, dict], folds=PRIMARY_FOLDS) -> str:
    """per_fold[fold] = {'rel_pct', 'ci'}: INFORMATIVE / NULL / PARTIAL by the pre-registered rule."""
    # one-sided: these contrasts ask whether a feature set ADDS information; a negative value (the larger probe
    # over-fits) means nothing is added and counts towards NULL.
    pos = sum(1 for f in folds if f in per_fold and per_fold[f]["rel_pct"] >= T2_INFORMATIVE_REL_PCT and per_fold[f]["ci"][0] > 0)
    nul = sum(1 for f in folds if f in per_fold and per_fold[f]["rel_pct"] < T2_NULL_REL_PCT and per_fold[f]["ci"][1] < T2_NULL_CI_PCT)
    if pos >= T2_MIN_FOLDS:
        return "INFORMATIVE"
    if nul >= T2_MIN_FOLDS:
        return "NULL"
    return "PARTIAL"

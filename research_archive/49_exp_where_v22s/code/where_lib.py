"""EXP-WHERE diagnostic library.

Pieces used by the zero-training runner (E2a, E4, E5) and by the training add-ons (E1, E2b, E3).
Imports repo code from the Phase 48 code dir (encoder_v22s with h_seq, demo_fair_decoder, losses_v2b)
and the Phase 47 code dir (encoder_n2, losses_anc_sup). Put CODE48 before CODE47 on sys.path.
"""
from __future__ import annotations

import contextlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

DT = 0.4
FUT_STEPS = (3, 7, 11)  # 0-based indices of future steps +4, +8, +12


# ---------------------------------------------------------------------------
# Per-target losses and metrics
# ---------------------------------------------------------------------------
def per_target_loss_anc(Y_world: Tensor, logits: Tensor, gt: Tensor, tmask: Tensor,
                        soft_weight: float = 0.15, cls_weight: float = 0.10, tau_resp: float = 0.10) -> Tensor:
    """Per-target version of losses_anc_sup.trajectory_loss (Phase 43/47). Mean over targets == original total."""
    pred, conf, g = Y_world[tmask], logits[tmask], gt[tmask]
    dist = torch.sqrt(((pred - g.unsqueeze(1)) ** 2).sum(dim=-1) + 1.0e-8)
    joint = dist.mean(dim=-1) + 0.5 * dist[..., -1]
    best = joint.detach().argmin(dim=-1)
    rows = torch.arange(pred.shape[0], device=pred.device)
    resp = torch.softmax(-joint.detach() / tau_resp, dim=-1)
    return joint[rows, best] + soft_weight * (resp * joint).sum(-1) + cls_weight * F.cross_entropy(conf, best, reduction="none")


def loss_variant(Y_local_t: Tensor, logits_t: Tensor, gt_local_t: Tensor, *, reg: str, select: str,
                 soft_weight: float, tau_resp: float, cls_weight: float, sl1_beta: float = 0.5) -> Tensor:
    """E3 factorised loss on target rows (local frame; rotation does not change Euclidean distances).

    reg   : 'euclid' -> ADE + 0.5*FDE of Euclidean distance (Phase 47) | 'sl1' -> sum over T,xy of SmoothL1 (Phase 48)
    select: 'joint'  -> winner by ADE + 0.5*FDE                         | 'ade' -> winner by ADE
    soft  : weight * sum_k resp_k * reg_k, resp = softmax(-sel_cost / tau)
    """
    dist = torch.sqrt(((Y_local_t - gt_local_t.unsqueeze(1)) ** 2).sum(dim=-1) + 1.0e-8)
    ade, fde = dist.mean(-1), dist[..., -1]
    sel_cost = (ade + 0.5 * fde) if select == "joint" else ade
    if reg == "euclid":
        reg_k = ade + 0.5 * fde
    elif reg == "sl1":
        reg_k = F.smooth_l1_loss(Y_local_t, gt_local_t.unsqueeze(1).expand_as(Y_local_t), beta=sl1_beta,
                                 reduction="none").sum(dim=(-2, -1))
    else:
        raise ValueError(reg)
    best = sel_cost.detach().argmin(-1)
    rows = torch.arange(Y_local_t.shape[0], device=Y_local_t.device)
    total = reg_k[rows, best].mean()
    if soft_weight > 0:
        resp = torch.softmax(-sel_cost.detach() / tau_resp, dim=-1)
        total = total + soft_weight * (resp * reg_k).sum(-1).mean()
    return total + cls_weight * F.cross_entropy(logits_t, best)


E3_ARMS = {
    # name: (reg, select, soft_mode, tau_resp, cls_weight)
    "L_anc": ("euclid", "joint", "const", 0.10, 0.10),   # Phase 47 loss
    "F1_sl1": ("sl1", "joint", "const", 0.10, 0.10),
    "F2_ade": ("euclid", "ade", "const", 0.10, 0.10),
    "F3_anneal": ("euclid", "joint", "anneal", 0.25, 0.10),
    "F4_cls": ("euclid", "joint", "const", 0.10, 0.20),
    "L_v2b": ("sl1", "ade", "anneal", 0.25, 0.20),        # Phase 48 R_ART loss
}


def e3_soft_weight(soft_mode: str, epoch: int, soft_init: float = 0.15, anneal_epochs: int = 10) -> float:
    if soft_mode == "const":
        return soft_init
    if epoch > anneal_epochs:
        return 0.0
    return soft_init * max(0.0, 1.0 - (epoch - 1) / anneal_epochs)


@torch.no_grad()
def per_target_metrics(Y_world: Tensor, logits: Tensor, gt: Tensor, tmask: Tensor) -> dict[str, Tensor]:
    pred, g = Y_world[tmask], gt[tmask]
    dist = torch.sqrt(((pred - g.unsqueeze(1)) ** 2).sum(-1))
    ade, fde = dist.mean(-1), dist[..., -1]
    top = logits[tmask].argmax(-1)
    rows = torch.arange(pred.shape[0], device=pred.device)
    return {"minADE": ade.min(-1).values, "minFDE": fde.min(-1).values,
            "top1_ADE": ade[rows, top], "top1_FDE": fde[rows, top]}


# ---------------------------------------------------------------------------
# E4: per-neighbour counterfactual removal and STE slot gradients
# ---------------------------------------------------------------------------
def remove_agent(avail: Tensor, agent: Tensor, j: int) -> tuple[Tensor, Tensor]:
    a2, ag2 = avail.clone(), agent.clone()
    a2[:, j] = False
    ag2[:, j] = False
    return a2, ag2


@torch.no_grad()
def neighbor_counterfactual(model, past, future, avail, agent, target, p_cur: float = 0.9,
                            only_pool: bool = False) -> dict[str, np.ndarray]:
    """For every scene b, target i and other agent j: effect on i of deleting j from the scene.

    dL > 0 means j was useful to i (removing j raises i's loss). Uses per_target_loss_anc as L.
    Returns flat arrays over (b, i, j) with j != i, plus slot facts from the unmodified forward.
    """
    model.eval()
    Yw, lg, aux = model(past, avail, agent, p_cur=p_cur)
    base_L = _dense_per_target(per_target_loss_anc(Yw, lg, future, target), target)
    base_M = {k: _dense_per_target(v, target) for k, v in per_target_metrics(Yw, lg, future, target).items()}
    b, n = agent.shape
    pool_idx, pool_valid, m_nb, t_last = aux["pool_idx"], aux["pool_valid"], aux["m_nb"], aux["t_last"]
    rows = []
    pooled = set((pool_idx[(pool_valid & target.unsqueeze(-1))]).tolist())
    for j in range(n):
        if not agent[:, j].any():
            continue
        if only_pool and j not in pooled:  # removing a non-pool agent has exactly zero effect (MC T3)
            continue
        a2, ag2 = remove_agent(avail, agent, j)
        Yw2, lg2, _ = model(past, a2, ag2, p_cur=p_cur)
        t2 = target & ag2
        L2 = _dense_per_target(per_target_loss_anc(Yw2, lg2, future, t2), t2)
        M2 = {k: _dense_per_target(v, t2) for k, v in per_target_metrics(Yw2, lg2, future, t2).items()}
        for bi in range(b):
            if not agent[bi, j]:
                continue
            for i in range(n):
                if i == j or not t2[bi, i]:
                    continue
                slot = ((pool_idx[bi, i] == j) & pool_valid[bi, i]).nonzero().flatten()
                in_pool = slot.numel() > 0
                if only_pool and not in_pool:
                    continue
                adm_any = bool(m_nb[bi, i, slot[0]].any()) if in_pool else False
                adm_last = bool(m_nb[bi, i, slot[0], t_last[bi, i]]) if in_pool else False
                rows.append((bi, i, j, in_pool, adm_any, adm_last,
                             float(L2[bi, i] - base_L[bi, i]),
                             float(M2["minFDE"][bi, i] - base_M["minFDE"][bi, i]),
                             float(M2["top1_FDE"][bi, i] - base_M["top1_FDE"][bi, i])))
    arr = np.array(rows, dtype=np.float64).reshape(-1, 9)
    keys = ("b", "i", "j", "in_pool", "adm_any", "adm_last", "dL", "dminFDE", "dtop1FDE")
    return {k: arr[:, c] for c, k in enumerate(keys)}


@torch.no_grad()
def slot_drop_counterfactual(model, past, future, avail, agent, target, p_cur: float = 0.9) -> dict[str, np.ndarray]:
    """E4 primary counterfactual: switch off pool slot m (all frames) for every target at once, m = 0..M-1.

    With a one-layer encoder a target's output depends only on its own slots, so dropping slot m for all
    targets in one pass gives each target's individual effect. Nothing else changes (no pool replacement).
    dL > 0 means the neighbour in that slot was useful. Returns flat arrays over valid (b, i, m) of targets.
    """
    model.eval()
    enc = model.encoder
    Yw, lg, aux = model(past, avail, agent, p_cur=p_cur)
    base_L = _dense_per_target(per_target_loss_anc(Yw, lg, future, target), target)
    base_M = {k: _dense_per_target(v, target) for k, v in per_target_metrics(Yw, lg, future, target).items()}
    pool_idx, pool_valid, m_nb = aux["pool_idx"], aux["pool_valid"], aux["m_nb"]
    n_slots = pool_idx.shape[2]
    orig = enc._select_gate
    cols = {k: [] for k in ("b", "i", "m", "j", "adm_any", "dL", "dminFDE", "dtop1FDE")}
    for m in range(n_slots):
        def patched(s_nb, s_self, pool_avail, avail_mask, p_c, _m=m):
            mm, gam, pis, q = orig(s_nb, s_self, pool_avail, avail_mask, p_c)
            keep = torch.ones_like(mm)
            keep[:, :, _m, :] = False
            return mm & keep, gam * keep.to(gam.dtype), pis, q
        enc._select_gate = patched
        try:
            Yw2, lg2, _ = model(past, avail, agent, p_cur=p_cur)
        finally:
            del enc._select_gate
        L2 = _dense_per_target(per_target_loss_anc(Yw2, lg2, future, target), target)
        M2 = {k: _dense_per_target(v, target) for k, v in per_target_metrics(Yw2, lg2, future, target).items()}
        sel = pool_valid[:, :, m] & target
        bb, ii = sel.nonzero(as_tuple=True)
        cols["b"].append(bb.cpu().numpy()); cols["i"].append(ii.cpu().numpy()); cols["m"].append(np.full(len(bb), m))
        cols["j"].append(pool_idx[bb, ii, m].cpu().numpy()); cols["adm_any"].append(m_nb[bb, ii, m].any(-1).cpu().numpy())
        cols["dL"].append((L2 - base_L)[bb, ii].cpu().numpy())
        cols["dminFDE"].append((M2["minFDE"] - base_M["minFDE"])[bb, ii].cpu().numpy())
        cols["dtop1FDE"].append((M2["top1_FDE"] - base_M["top1_FDE"])[bb, ii].cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}


def _dense_per_target(vals: Tensor, tmask: Tensor) -> Tensor:
    out = torch.full(tmask.shape, float("nan"), dtype=vals.dtype, device=vals.device)
    out[tmask] = vals
    return out


def slot_gradients(model, past, future, avail, agent, target, p_cur: float = 0.9,
                   lam: float = 0.003, tau: float = 1.0) -> dict[str, np.ndarray]:
    """dL_traj/ds_ij (summed over frames) through the STE gate, and the analytic price gradient at lam.

    Normalisation follows training: L_traj = mean over targets in the batch; L_price = sum q / #target-frames.
    Returns flat arrays over (b, i, slot m) of valid pool slots of targets.
    """
    model.eval()
    with torch.enable_grad():
        Yw, lg, aux = model(past, avail, agent, p_cur=p_cur)
        s_nb = aux["s_nb"]
        if aux.get("q_prob") is None or not s_nb.requires_grad:
            raise RuntimeError("Model has no STE gate (selection_mode must be N2 or M1).")
        s_nb.retain_grad()
        per_target_loss_anc(Yw, lg, future, target).mean().backward()
    G = s_nb.grad.detach()                                   # [B,N,M,T]
    q = aux["q_prob"].detach()
    pav = aux["pool_avail"]
    tf = (avail & target.unsqueeze(-1)).to(q.dtype)
    Pg = lam * q * (1 - q) / tau * tf.unsqueeze(2) / tf.sum().clamp(min=1.0) * pav.to(q.dtype)
    G = G * pav.to(G.dtype)
    sel = aux["pool_valid"] & target.unsqueeze(-1)
    bb, ii, mm = sel.nonzero(as_tuple=True)
    return {
        "b": bb.cpu().numpy(), "i": ii.cpu().numpy(), "m": mm.cpu().numpy(), "j": aux["pool_idx"][bb, ii, mm].cpu().numpy(),
        "G": G.sum(-1)[bb, ii, mm].cpu().numpy(), "P": Pg.sum(-1)[bb, ii, mm].cpu().numpy(),
        "adm_any": aux["m_nb"].any(-1)[bb, ii, mm].cpu().numpy(),
    }


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(allv)).astype(float) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ---------------------------------------------------------------------------
# E2a: cap the number of neighbour tokens the social decoder sees (inference only)
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def cap_social_tokens(model, k: int | None, mode: str = "score", seed: int = 0):
    """Keep at most k admitted neighbour tokens per target (by gate score at t_last, or at random)."""
    builder = model.decoder.social_ctx
    orig = builder.forward
    gen = torch.Generator().manual_seed(seed)

    def capped(aux):
        Fc, Fm, cnt = orig(aux)
        if k is None or Fm.shape[2] <= 2:
            return Fc, Fm, cnt
        nb_mask = Fm[..., 2:]
        b, n, m = nb_mask.shape
        if mode == "score":
            t_last = aux["t_last"]
            idx = t_last.view(b, n, 1, 1).expand(-1, -1, m, 1)
            s = torch.gather(aux["s_nb"] - aux["s_self"].unsqueeze(2), 3, idx).squeeze(3)
        elif mode == "random":
            s = torch.rand((b, n, m), generator=gen).to(nb_mask.device)
        else:
            raise ValueError(mode)
        s = s.masked_fill(~nb_mask, float("-inf"))
        kk = min(k, m)
        keep = torch.zeros_like(nb_mask)
        if kk > 0:
            top = s.topk(kk, dim=-1).indices
            keep.scatter_(-1, top, True)
        new_mask = nb_mask & keep
        Fc2 = torch.cat((Fc[..., :2, :], Fc[..., 2:, :] * new_mask.unsqueeze(-1).to(Fc.dtype)), dim=2)
        return Fc2, torch.cat((Fm[..., :2], new_mask), dim=2), new_mask.to(torch.float32).sum(-1)

    builder.forward = capped
    try:
        yield
    finally:
        builder.forward = orig


# ---------------------------------------------------------------------------
# E1: information-ceiling add-on (neighbour future features pooled into E)
# ---------------------------------------------------------------------------
def neighbor_future_feats(aux: dict, future: Tensor, target: Tensor, mode: str) -> tuple[Tensor, Tensor]:
    """Per pool slot features in target i's local frame at t_last.

    mode 'zero' | 'cv' (neighbour constant-velocity extrapolation) | 'gt' (neighbour ground-truth future).
    Feature (9): rel. position of neighbour at +4/+8/+12 (6), closest approach distance and its time/12
    against target i's own CV path (2), flag (1). Slots are usable only if the neighbour has a full GT future
    (is a target), in every mode, so that the three modes share one mask.
    """
    P, V, R, p_ref, t_last = aux["P"], aux["V"], aux["R"], aux["p_ref"], aux["t_last"]
    pool_idx, pool_valid = aux["pool_idx"], aux["pool_valid"]
    b, n, m = pool_idx.shape
    t_pred = future.shape[2]
    v_ref = torch.gather(V, 2, t_last.view(b, n, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)        # [B,N,2] per frame
    k = torch.arange(1, t_pred + 1, device=P.device, dtype=P.dtype).view(1, 1, t_pred, 1)
    cv_all = p_ref.unsqueeze(2) + v_ref.unsqueeze(2) * k                                         # [B,N,Tp,2]
    if mode == "gt":
        fut_all = future
    elif mode in ("cv", "zero"):
        fut_all = cv_all
    else:
        raise ValueError(mode)
    gi = pool_idx.clamp(min=0).reshape(b, n * m, 1, 1).expand(-1, -1, t_pred, 2)
    fut_j = torch.gather(fut_all, 1, gi).reshape(b, n, m, t_pred, 2)
    has_fut = torch.gather(target, 1, pool_idx.clamp(min=0).reshape(b, n * m)).reshape(b, n, m)
    fmask = pool_valid & has_fut & target.unsqueeze(-1)
    rel = fut_j - p_ref.view(b, n, 1, 1, 2)
    rel_loc = torch.einsum("bnji,bnmtj->bnmti", R, rel)                                          # local frame
    gap = fut_j - cv_all.unsqueeze(2)                    # neighbour future vs target's own CV path (no target GT)
    dist = torch.sqrt((gap ** 2).sum(-1) + 1e-8)                                                 # [B,N,M,Tp]
    dca, t_dca = dist.min(-1)
    feats = torch.cat((rel_loc[..., FUT_STEPS, :].flatten(-2), dca.unsqueeze(-1),
                       ((t_dca + 1).to(P.dtype) / t_pred).unsqueeze(-1), torch.ones_like(dca).unsqueeze(-1)), dim=-1)
    feats = feats * fmask.unsqueeze(-1).to(P.dtype)
    if mode == "zero":
        feats = torch.zeros_like(feats)
    return feats, fmask


class OracleNeighborPool(nn.Module):
    """E <- E + W_out * sum_m a_m * (phi(f_m) - phi(0)); exactly E when all features are zero."""

    def __init__(self, d_model: int = 64, f_dim: int = 9, d_hidden: int = 32) -> None:
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(f_dim, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_model))
        self.wq = nn.Linear(d_model, d_hidden, bias=False)
        self.wk = nn.Linear(d_model, d_hidden, bias=False)
        self.w_out = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.w_out.weight)  # start as the base model

    def forward(self, E: Tensor, feats: Tensor, fmask: Tensor) -> Tensor:
        h = self.phi(feats) - self.phi(torch.zeros_like(feats))
        logit = (self.wq(E).unsqueeze(2) * self.wk(h)).sum(-1) / math.sqrt(self.wq.out_features)
        logit = logit.masked_fill(~fmask, -1.0e4)
        a = torch.softmax(logit, dim=-1) * fmask.to(E.dtype)
        return E + self.w_out((a.unsqueeze(-1) * h).sum(2))


class OracleModel(nn.Module):
    """A0 encoder (or self-only encoder) + OracleNeighborPool + ART decoder.

    Drop-in for TrajectoryDemoFairModel in train_eval_demo_fair.py: call set_batch_future(future, target_mask)
    right before every forward (training: the SE(2)-augmented future; evaluation: the raw future).
    """

    def __init__(self, encoder: nn.Module, decoder: nn.Module, mode: str) -> None:
        super().__init__()
        assert mode in ("zero", "cv", "gt")
        self.encoder, self.decoder, self.mode = encoder, decoder, mode
        self.pool = OracleNeighborPool(d_model=decoder.d_model)
        self._future = self._target = None

    def set_batch_future(self, future: Tensor, target_mask: Tensor) -> None:
        self._future, self._target = future, target_mask

    def forward(self, P, avail_mask, agent_mask, p_cur=None, target_mask=None, *, state_ablation=None,
                return_queries=False, future=None):
        fut = future if future is not None else self._future
        tgt = self._target if self._target is not None else target_mask
        if fut is None or tgt is None or fut.shape[:2] != P.shape[:2]:
            raise ValueError("OracleModel: call set_batch_future(future, target_mask) for this batch first")
        E, frame_info, aux = self.encoder(P, avail_mask, agent_mask, p_cur=p_cur)
        feats, fmask = neighbor_future_feats(aux, fut, tgt, self.mode)
        Yw, lg, Yl = self.decoder(self.pool(E, feats, fmask), frame_info)
        self._future = self._target = None  # one batch only: a stale future can never leak into the next batch
        aux.update({"Y_local": Yl, "oracle_fmask": fmask, "dec_tgt": None, "nb_tok_cnt": None})
        return Yw, lg, aux


def build_e1_model(arm: str, device: str, seed: int):
    """E1 arms on the Phase 48 R_ART configuration: E1_SELF / E1_BASE / E1_CV / E1_GT."""
    import copy as _copy
    from arms_demo_fair import ARM_SPECS_DEMO_FAIR
    from art_decoder import ARTNonARDecoder
    from encoder_v22s import EncoderV22Spec
    torch.manual_seed(seed)
    spec = ARM_SPECS_DEMO_FAIR["R_ART"]
    cfg = _copy.deepcopy(spec["enc_cfg"])
    enc_cls = make_self_only_encoder(EncoderV22Spec) if arm == "E1_SELF" else EncoderV22Spec
    mode = {"E1_SELF": "zero", "E1_BASE": "zero", "E1_CV": "cv", "E1_GT": "gt"}[arm]
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout)
    return OracleModel(enc_cls(cfg), dec, mode).to(device), spec


def e3_loss(logits: Tensor, aux: dict, gt_future: Tensor, target_mask: Tensor, arm: str, epoch: int) -> Tensor:
    """E3 loss for an ART model output (drop-in replacement of decoder_v2b_loss in the R_ART training loop)."""
    reg, sel, smode, tau, clsw = E3_ARMS[arm]
    dec_tgt = aux.get("dec_tgt")
    if dec_tgt is not None:  # model was called with target_mask: decoder ran on targets only (same branch as decoder_v2b_loss)
        y_local, conf, R, p_ref = dec_tgt["Y_local"], dec_tgt["logits"], dec_tgt["R"], dec_tgt["p_ref"]
    else:
        y_local, conf = aux["Y_local"][target_mask], logits[target_mask]
        R, p_ref = aux["R"][target_mask], aux["p_ref"][target_mask]
    gl = torch.einsum("mji,mtj->mti", R, gt_future[target_mask] - p_ref.unsqueeze(1))
    return loss_variant(y_local, conf, gl, reg=reg, select=sel,
                        soft_weight=e3_soft_weight(smode, epoch), tau_resp=tau, cls_weight=clsw)


def apply_subsample(ds, target_count: int, seed: int) -> dict:
    """E2b: keep whole training scenes until target_count targets are reached (in place)."""
    keep = subsample_scenes(ds, target_count, seed)
    ds.scenes = [ds.scenes[i] for i in keep]
    ds.scene_sizes = [sc["n_agents"] for sc in ds.scenes]
    ds.total_targets = int(sum(sc["n_targets"] for sc in ds.scenes))
    return {"kept_scenes": len(keep), "total_targets": ds.total_targets}


def make_self_only_encoder(base_cls):
    """Subclass of an EncoderV22Spec-type class whose second stage admits nobody (E1-0 SELF)."""

    class EncoderSelfOnly(base_cls):
        def _select_gate(self, s_nb, s_self, pool_avail, avail_mask, p_cur):
            b, n, m, t = s_nb.shape
            m_nb = torch.zeros((b, n, m, t), dtype=torch.bool, device=s_nb.device)
            gamma = s_nb.new_zeros((b, n, m, t))
            pi_self = s_self.new_ones((b, n, t))
            return m_nb, gamma, pi_self, None

    return EncoderSelfOnly


# ---------------------------------------------------------------------------
# E2b: subsample a training dataset to a target count (whole scenes)
# ---------------------------------------------------------------------------
def subsample_scenes(ds, target_count: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds.scenes))
    keep, tot = [], 0
    for idx in order:
        if tot >= target_count:
            break
        keep.append(int(idx))
        tot += int(ds.scenes[idx]["n_targets"])
    return sorted(keep)


# ---------------------------------------------------------------------------
# E5: interaction strata (observation only, except enc_gt) and scene collisions
# ---------------------------------------------------------------------------
def interaction_strata(past: np.ndarray, future: np.ndarray, agent: np.ndarray, target: np.ndarray,
                       r_threat: float = 1.0, ttc_max_s: float = 3.0, r_group: float = 1.5,
                       dv_group: float = 0.12, r_enc: float = 1.0) -> dict[str, np.ndarray]:
    """past [N,8,2], future [N,12,2] for one scene. Velocities in m/frame (0.4 s).

    d_obs   : nearest other agent at the last observed frame (m)
    threat  : some agent approaches with CV closest-approach < r_threat within ttc_max_s
    group   : some agent stays within r_group over the last 4 frames with |dv| < dv_group (m/frame ~ 0.3 m/s)
    enc_gt  : (evaluation-only label) some target comes within r_enc in the GT future
    """
    n = past.shape[0]
    idx = np.where(agent)[0]
    p, v = past[:, -1], past[:, -1] - past[:, -2]
    out = {k: np.zeros(n, dtype=float if k == "d_obs" else bool) for k in ("d_obs", "threat", "group", "enc_gt")}
    out["d_obs"][:] = np.inf
    ks = np.arange(0, int(round(ttc_max_s / DT)) + 1)
    for i in idx:
        for j in idx:
            if i == j:
                continue
            dp, dv = p[j] - p[i], v[j] - v[i]
            out["d_obs"][i] = min(out["d_obs"][i], float(np.linalg.norm(dp)))
            rel = dp[None] + dv[None] * ks[:, None]
            dist = np.linalg.norm(rel, axis=1)
            if dist.min() < r_threat and np.dot(dp, dv) < 0:
                out["threat"][i] = True
            close = np.linalg.norm(past[j, -4:] - past[i, -4:], axis=1).max() < r_group
            if close and np.linalg.norm(dv) < dv_group:
                out["group"][i] = True
            if target[i] and target[j]:
                if np.linalg.norm(future[j] - future[i], axis=1).min() < r_enc:
                    out["enc_gt"][i] = True
    return out


def collisions_top1(y_top1: np.ndarray, p_last: np.ndarray, valid: np.ndarray,
                    radii=(0.2, 0.5), n_sub: int = 5) -> dict[float, np.ndarray]:
    """Per-agent indicator: agent's top-1 path comes within r of any other valid agent's top-1 path.

    y_top1 [N,12,2] world, p_last [N,2]; linear sub-steps (0.4 s / n_sub = 0.08 s), including t = 0.
    """
    traj = np.concatenate([p_last[:, None], y_top1], axis=1)                      # [N,13,2]
    w = np.linspace(0, 1, n_sub, endpoint=False)
    seg = traj[:, :-1, None] * (1 - w)[None, None, :, None] + traj[:, 1:, None] * w[None, None, :, None]
    dense = np.concatenate([seg.reshape(traj.shape[0], -1, 2), traj[:, -1:]], axis=1)
    idx = np.where(valid)[0]
    dmin = np.full(traj.shape[0], np.inf)
    if len(idx) > 1:
        dv = dense[idx]
        d = np.linalg.norm(dv[:, None] - dv[None, :], axis=-1).min(-1)                   # [n,n]
        np.fill_diagonal(d, np.inf)
        dmin[idx] = d.min(1)
    return {r: (dmin < r) & valid for r in radii}

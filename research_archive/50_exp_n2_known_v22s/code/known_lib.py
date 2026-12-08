"""EXP-N2-KNOWN core library: known-benefit agent injection, W2C gate, arms, injected evaluation.

Builds on the Phase 47 code base (research_archive/47_n2_paid_gate_v22s/code). Set env P47_CODE to that folder
if this file does not live in research_archive/<phase>/code.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import Tensor

_P47 = Path(os.environ.get("P47_CODE", Path(__file__).resolve().parents[2] / "47_n2_paid_gate_v22s" / "code"))
if str(_P47) not in sys.path:
    sys.path.insert(0, str(_P47))

from arms_n2 import _base  # noqa: E402
from encoder_n2 import EncoderN2  # noqa: E402
from encoder_v22s import _safe_masked_softmax  # noqa: E402
from eth_ucy_untruncated import collate_scenes  # noqa: E402

# ----------------------------------------------------------------------------- constants (all pre-registered)
OBS, PRED = 8, 12
DELTA = 6                        # leader is DELTA route steps ahead of the host
LEVELS_DEG = (0.0, 15.0, 35.0, 70.0)   # leader degradation: rotation of its path about the host's current position
P_INJ_TRAIN = 0.5                # share of training scenes that receive one host + leader + distractor
MAX_HOSTS_TEST = 4               # test: up to 4 host copies per scene (each copy is a separate item)
STATIC_THR = 1.5                 # host must move >= 1.5 m over the 8 observed frames (observed-only rule; keeps leaders >~1 m away)
EPS_V = 0.05                     # same heading rule as EncoderV22Spec.compute_local_frames
JITTER = 0.02                    # m, i.i.d. per-frame noise on injected positions
DIST_CONE_DEG = 60.0             # distractor bearing outside the host's forward +-60 deg cone
CLEAR_M = 1.0                    # distractor stays >= 1.0 m from the host route (past + future)
SPEED_CLIP = (0.5, 2.0)          # distractor shape rescaled to host speed, ratio clipped
MAX_TRIES = 20
TEST_INJ_SEED = 20261208
FOLDS = ("univ", "zara02")
SEEDS = (42, 43, 44)
ARMS = {                         # arm -> (selection_mode, lambda)
    "B1_inj": ("full", 0.0),
    "N2_l0": ("N2", 0.0),
    "N2_l1e3": ("N2", 1.0e-3),
    "N2_l1e2": ("N2", 1.0e-2),
    "N2_l5e2": ("N2", 5.0e-2),
    "W2C_inj": ("W2C", 0.0),
}
LEADER_ID, DIST_ID = -100, -101


# ----------------------------------------------------------------------------- geometry
def heading_R(past: np.ndarray) -> np.ndarray:
    """Local frame of an agent (columns = heading, left), same rule as the encoder."""
    v = past[-1] - past[-2]
    d = past[-1] - past[0]
    if np.linalg.norm(v) >= EPS_V:
        h = v / np.linalg.norm(v)
    elif np.linalg.norm(d) >= EPS_V:
        h = d / np.linalg.norm(d)
    else:
        h = np.array([1.0, 0.0])
    return np.array([[h[0], -h[1]], [h[1], h[0]]], dtype=np.float64)


def rot2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def route(past: np.ndarray, future: np.ndarray) -> np.ndarray:
    """Route r(s), s = -7..12, stored at index s + 7; r(0) = last observed position."""
    return np.concatenate([past, future], axis=0).astype(np.float64)


def make_leader(past, future, level_deg: float, sign: int, rng: np.random.Generator | None, jitter: float = JITTER):
    """Leader walks the host's own route DELTA steps ahead: L[k] = r(k - 7 + DELTA), k = 0..7.

    Degradation: the whole path is rotated about r(0) by sign * level (distance to r(0) is preserved exactly).
    """
    r = route(past, future)
    L = r[np.arange(OBS) + DELTA]  # index = s + 7 with s = k - 7 + DELTA

    c = r[OBS - 1]
    L = c + (L - c) @ rot2(math.radians(sign * level_deg)).T
    if jitter > 0 and rng is not None:
        L = L + rng.normal(0.0, jitter, L.shape)
    return L.astype(np.float32)


def leader_distance(past, future) -> float:
    r = route(past, future)
    return float(np.linalg.norm(r[OBS - 1 + DELTA] - r[OBS - 1]))


def _speed(past) -> float:
    return float(np.linalg.norm(past[-1] - past[0]) / (OBS - 1))


def make_distractor(past, future, donor_past, donor_future, rng: np.random.Generator, jitter: float = JITTER):
    """Walking agent with another person's (speed-rescaled) leader shape, ending at the same distance from the host as
    the leader but outside the host's forward cone, with >= CLEAR_M clearance from the host route. None if impossible."""
    r = route(past, future)
    c = r[OBS - 1]
    Rh = heading_R(past)
    d = leader_distance(past, future)
    rd = route(donor_past, donor_future)
    Rd = heading_R(donor_past)
    shape = rd[np.arange(OBS) + DELTA] - rd[OBS - 1]  # the donor's own (undegraded) leader path, relative to its r(0)
    shape = shape @ Rd  # donor local frame
    s = np.clip(_speed(past) / max(_speed(donor_past), 1e-6), *SPEED_CLIP)
    shape = shape * s
    for _ in range(MAX_TRIES):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        phi = math.radians(rng.uniform(DIST_CONE_DEG, 360.0 - DIST_CONE_DEG))
        sh = shape @ rot2(theta).T
        end_local = np.array([d * math.cos(phi), d * math.sin(phi)])
        pts_local = end_local + (sh - sh[-1])
        D = c + pts_local @ Rh.T
        clear = np.linalg.norm(D[:, None, :] - r[None, :, :], axis=-1).min()
        if clear >= CLEAR_M:
            if jitter > 0:
                D = D + rng.normal(0.0, jitter, D.shape)
            return D.astype(np.float32)
    return None


def eligible_hosts(scene: dict) -> np.ndarray:
    past = scene["past"]
    mov = np.linalg.norm(past[:, -1] - past[:, 0], axis=-1)
    ok = scene["target_mask"] & scene["avail_mask"].all(axis=1) & (mov >= STATIC_THR)
    return np.where(ok)[0]


def inject_scene(scene: dict, host: int, leader: np.ndarray | None, distractor: np.ndarray | None,
                 level_deg: float, item_key: str) -> dict:
    """Append leader then distractor (if any). Injected agents: all frames available, never targets, zero future."""
    add = [a for a in (leader, distractor) if a is not None]
    na = scene["n_agents"]
    out = dict(scene)
    if add:
        k = len(add)
        out["past"] = np.concatenate([scene["past"], np.stack(add, 0)], 0)
        out["future"] = np.concatenate([scene["future"], np.zeros((k, PRED, 2), np.float32)], 0)
        out["avail_mask"] = np.concatenate([scene["avail_mask"], np.ones((k, OBS), bool)], 0)
        out["target_mask"] = np.concatenate([scene["target_mask"], np.zeros((k,), bool)], 0)
        ids = [LEADER_ID] if leader is not None else []
        ids += [DIST_ID] if distractor is not None else []
        out["ped_ids"] = np.concatenate([scene["ped_ids"], np.array(ids, np.int64)], 0)
        out["n_agents"] = na + k
    out["inj_host"] = int(host)
    out["inj_leader"] = na if leader is not None else -1
    out["inj_dist"] = (na + (1 if leader is not None else 0)) if distractor is not None else -1
    out["inj_level"] = float(level_deg) if leader is not None else -1.0
    out["item_key"] = item_key
    return out


def _no_injection(scene: dict, key: str) -> dict:
    out = dict(scene)
    out.update(inj_host=-1, inj_leader=-1, inj_dist=-1, inj_level=-1.0, item_key=key)
    return out


def _scene_key(scene: dict) -> str:
    return f"{scene['recording']}|{scene['frame_t0']}"


class InjectedDataset:
    """mode='train': each item injected with prob P_INJ_TRAIN (random host/level/sign/donor; reseeded per epoch).
    mode='test': deterministic list of (scene, host) items, up to MAX_HOSTS_TEST hosts per scene, independent of the
    model seed, so items are identical across arms and seeds (paired design)."""

    def __init__(self, base, mode: str, seed: int = 0) -> None:
        assert mode in ("train", "test")
        self.base, self.mode, self.seed, self.epoch = base, mode, int(seed), 0
        self.elig = [eligible_hosts(sc) for sc in base.scenes]
        self.donors = [(si, int(a)) for si, e in enumerate(self.elig) for a in e]
        if not self.donors:
            raise ValueError("no eligible host/donor in dataset")
        if mode == "test":
            rng = np.random.default_rng(TEST_INJ_SEED)
            self.items = []
            for si, e in enumerate(self.elig):
                if len(e) == 0:
                    continue
                hosts = rng.choice(e, size=min(MAX_HOSTS_TEST, len(e)), replace=False)
                for h in sorted(int(x) for x in hosts):
                    lvl = float(LEVELS_DEG[int(rng.integers(len(LEVELS_DEG)))])
                    sign = int(rng.choice([-1, 1]))
                    dj = int(rng.integers(len(self.donors)))
                    while self.donors[dj][0] == si and len(self.donors) > 1:
                        dj = int(rng.integers(len(self.donors)))
                    self.items.append((si, h, lvl, sign, dj))
            self.scene_sizes = [base.scenes[si]["n_agents"] + 2 for si, *_ in self.items]
        else:
            self.scene_sizes = list(base.scene_sizes)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.items) if self.mode == "test" else len(self.base)

    def _build(self, si, h, lvl, sign, dj, rng, key):
        sc = self.base.scenes[si]
        L = make_leader(sc["past"][h], sc["future"][h], lvl, sign, rng)
        ds, da = self.donors[dj]
        dsc = self.base.scenes[ds]
        D = make_distractor(sc["past"][h], sc["future"][h], dsc["past"][da], dsc["future"][da], rng)
        return inject_scene(sc, h, L, D, lvl, key)

    def __getitem__(self, idx: int) -> dict:
        if self.mode == "test":
            si, h, lvl, sign, dj = self.items[idx]
            rng = np.random.default_rng([TEST_INJ_SEED, idx])
            key = f"{_scene_key(self.base.scenes[si])}|{h}"
            return self._build(si, h, lvl, sign, dj, rng, key)
        sc = self.base.scenes[idx]
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        e = self.elig[idx]
        if len(e) == 0 or rng.random() >= P_INJ_TRAIN:
            return _no_injection(sc, _scene_key(sc))
        h = int(rng.choice(e))
        lvl = float(LEVELS_DEG[int(rng.integers(len(LEVELS_DEG)))])
        sign = int(rng.choice([-1, 1]))
        dj = int(rng.integers(len(self.donors)))
        if self.donors[dj][0] == idx and len(self.donors) > 1:
            dj = (dj + 1) % len(self.donors)
        return self._build(idx, h, lvl, sign, dj, rng, f"{_scene_key(sc)}|{h}")


def collate_injected(batch: list[dict]) -> dict:
    out = collate_scenes(batch)
    for k in ("inj_host", "inj_leader", "inj_dist"):
        out[k] = torch.tensor([it[k] for it in batch], dtype=torch.int64)
    out["inj_level"] = torch.tensor([it["inj_level"] for it in batch], dtype=torch.float32)
    out["item_key"] = [it["item_key"] for it in batch]
    return out


# ----------------------------------------------------------------------------- encoder with W2C gate
class EncoderKnown(EncoderN2):
    """Adds selection_mode='W2C': When2com-style gate. Softmax over [self, pool], keep a neighbor iff its weight
    >= 1/(1 + #available pool) (delta = 1/N with self counted), no price. Same warm-up switch as N2 (n2_gate_on)."""

    def _select_gate(self, s_nb, s_self, pool_avail, avail_mask, p_cur):
        if self.cfg.selection_mode != "W2C":
            return super()._select_gate(s_nb, s_self, pool_avail, avail_mask, p_cur)
        b, n, m, t = s_nb.shape
        if m == 0:
            return (torch.zeros((b, n, 0, t), dtype=torch.bool, device=s_nb.device),
                    torch.zeros((b, n, 0, t), dtype=s_nb.dtype, device=s_nb.device),
                    torch.ones((b, n, t), dtype=s_self.dtype, device=s_self.device), None)
        logits = torch.cat((s_self.unsqueeze(-1), s_nb.permute(0, 1, 3, 2)), dim=-1) / self.cfg.tau_s
        valid = torch.cat((avail_mask.unsqueeze(-1), pool_avail.permute(0, 1, 3, 2)), dim=-1)
        pi = _safe_masked_softmax(logits, valid, dim=-1)
        thr = 1.0 / valid.sum(dim=-1, keepdim=True).clamp(min=1).to(pi.dtype)
        keep = (pi >= thr) & valid
        pi_nb = pi[..., 1:].permute(0, 1, 3, 2)
        if getattr(self, "n2_gate_on", True):
            m_nb = keep[..., 1:].permute(0, 1, 3, 2) & pool_avail
        else:
            m_nb = pool_avail.clone()
        gamma = (m_nb.to(pi.dtype) + pi_nb - pi_nb.detach()) * pool_avail.to(pi.dtype)
        return m_nb, gamma, pi[..., 0], None


def arm_cfg(arm: str):
    mode, lam = ARMS[arm]
    cfg = _base(retriever_mode="fixed_anchor", selection_mode=mode, p_target=1.0)
    return cfg, float(lam)


# ----------------------------------------------------------------------------- injected evaluation
def _host_slot(aux: dict, b: int, h: int, j: int):
    if j < 0:
        return None
    hit = (aux["pool_idx"][b, h] == j) & aux["pool_valid"][b, h]
    if not bool(hit.any()):
        return None
    return int(hit.nonzero()[0, 0])


def _admission(aux: dict, b: int, h: int, slot: int | None):
    """Frame-averaged admission over frames where the slot is available; NaN if not in pool."""
    if slot is None:
        return float("nan"), float("nan"), float("nan")
    av = aux["pool_avail"][b, h, slot]
    if not bool(av.any()):
        return float("nan"), float("nan"), float("nan")
    ar = aux["m_nb"][b, h, slot][av].float().mean().item()
    dlt = (aux["s_nb"][b, h, slot] - aux["s_self"][b, h])[av].float().mean().item()
    beta = aux["beta_nb"][b, h, slot][av].float().mean().item()
    return ar, dlt, beta


def _host_err(Y, fut, b, h):
    d = torch.linalg.vector_norm(Y[b, h] - fut[b, h].unsqueeze(0), dim=-1)  # [K, T]
    ade, fde = d.mean(-1), d[:, -1]
    return float(fde.min()), float(ade.min()), float((ade + 0.5 * fde).min())


@torch.no_grad()
def evaluate_injected(model, inj_ds: InjectedDataset, device: str, batch_size: int = 32) -> dict[str, np.ndarray]:
    """Per test item: admission of leader / distractor for the host (full scene), and host errors for three
    variants: full, leader removed (noL), distractor removed (noD). Removal = agent_mask/avail_mask False."""
    from torch.utils.data import DataLoader
    from eth_ucy_untruncated import SceneBatchSampler

    model.eval()
    sampler = SceneBatchSampler(inj_ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(inj_ds, batch_sampler=sampler, collate_fn=collate_injected)
    cols = {k: [] for k in ("key", "level", "inpool_L", "ar_L", "delta_L", "beta_L", "inpool_D", "ar_D", "delta_D",
                            "beta_D", "has_D", "fde_full", "ade_full", "joint_full", "fde_noL", "ade_noL",
                            "joint_noL", "fde_noD", "ade_noD", "joint_noD", "dist_L", "dist_D", "host_track")}
    for batch in loader:
        P = batch["past"].to(device)
        av = batch["avail_mask"].to(device)
        ag = batch["agent_mask"].to(device)
        fut = batch["future"].to(device)
        Yf, _, aux = model(P, av, ag)
        ag_l, av_l = ag.clone(), av.clone()
        ag_d, av_d = ag.clone(), av.clone()
        B = P.shape[0]
        for b in range(B):
            jl, jd = int(batch["inj_leader"][b]), int(batch["inj_dist"][b])
            ag_l[b, jl], av_l[b, jl] = False, False
            if jd >= 0:
                ag_d[b, jd], av_d[b, jd] = False, False
        Yl, _, _ = model(P, av_l, ag_l)
        Yd, _, _ = model(P, av_d, ag_d)
        for b in range(B):
            h, jl, jd = int(batch["inj_host"][b]), int(batch["inj_leader"][b]), int(batch["inj_dist"][b])
            sl, sd = _host_slot(aux, b, h, jl), _host_slot(aux, b, h, jd)
            arL, dL, bL = _admission(aux, b, h, sl)
            arD, dD, bD = _admission(aux, b, h, sd)
            f0, a0, j0 = _host_err(Yf, fut, b, h)
            f1, a1, j1 = _host_err(Yl, fut, b, h)
            f2, a2, j2 = _host_err(Yd, fut, b, h)
            p_last = P[b, h, -1]
            cols["key"].append(batch["item_key"][b])
            cols["host_track"].append(f"{batch['recording'][b]}|{int(batch['ped_ids'][b, h])}")
            cols["level"].append(float(batch["inj_level"][b]))
            cols["inpool_L"].append(sl is not None)
            cols["ar_L"].append(arL); cols["delta_L"].append(dL); cols["beta_L"].append(bL)
            cols["has_D"].append(jd >= 0)
            cols["inpool_D"].append(sd is not None)
            cols["ar_D"].append(arD); cols["delta_D"].append(dD); cols["beta_D"].append(bD)
            cols["fde_full"].append(f0); cols["ade_full"].append(a0); cols["joint_full"].append(j0)
            cols["fde_noL"].append(f1); cols["ade_noL"].append(a1); cols["joint_noL"].append(j1)
            cols["fde_noD"].append(f2); cols["ade_noD"].append(a2); cols["joint_noD"].append(j2)
            cols["dist_L"].append(float(torch.linalg.vector_norm(P[b, jl, -1] - p_last)))
            cols["dist_D"].append(float(torch.linalg.vector_norm(P[b, jd, -1] - p_last)) if jd >= 0 else float("nan"))
    out = {k: np.asarray(v) for k, v in cols.items()}
    order = np.argsort(out["key"], kind="stable")
    return {k: v[order] for k, v in out.items()}


def items_digest(keys: np.ndarray) -> str:
    return hashlib.sha256("\n".join(map(str, keys)).encode()).hexdigest()

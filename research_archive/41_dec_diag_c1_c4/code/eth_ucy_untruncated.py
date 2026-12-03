"""Untruncated raw ETH/UCY scene loader with zero future leakage, optional stratified train budget, and bucketed batching."""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
TEST_STEMS = {
    "eth": ("biwi_eth",),
    "hotel": ("biwi_hotel",),
    "univ": ("students001", "students003"),
    "zara01": ("crowds_zara01",),
    "zara02": ("crowds_zara02",),
}
DT = 0.4
OBS_LEN = 8
PRED_LEN = 12


def _parse_label_file(path: Path) -> tuple[dict[int, dict[int, np.ndarray]], list[int]]:
    table = np.genfromtxt(path, dtype=str)
    if table.ndim == 1:
        table = table[None, :]
    frames_col = table[:, 0].astype(np.float64).astype(np.int64)
    pids_col = table[:, 1].astype(np.float64).astype(np.int64)
    xy_col = table[:, [13, 15]].astype(np.float32)
    if not np.isfinite(xy_col).all():
        raise ValueError(f"Non-finite coordinates in {path}")
    frames: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    for t, pid, pt in zip(frames_col, pids_col, xy_col):
        t_i = int(t)
        p_i = int(pid)
        if p_i in frames[t_i]:
            raise ValueError(f"Duplicate (frame={t_i}, ped={p_i}) in {path}")
        frames[t_i][p_i] = pt.copy()
    return dict(frames), sorted(frames.keys())


def _split_files(data_root: Path, fold: str, split: str) -> list[Path]:
    if fold not in FOLDS:
        raise ValueError(f"Unknown fold {fold!r}; expected one of {FOLDS}")
    fold_dir = data_root / fold
    if not fold_dir.is_dir():
        raise FileNotFoundError(f"Fold directory not found: {fold_dir}")
    all_txt = sorted(fold_dir.glob("*.txt"))
    test_prefixes = TEST_STEMS[fold]

    if split == "test":
        files = [p for p in all_txt if p.stem in test_prefixes]
    elif split == "train":
        files = [p for p in all_txt if p.stem.endswith("_train")]
    elif split == "val":
        files = [p for p in all_txt if p.stem.endswith("_val")]
    else:
        raise ValueError(f"Unknown split {split!r}")

    if split in ("train", "val"):
        for p in files:
            for ts in test_prefixes:
                if p.stem == ts or p.stem.startswith(f"{ts}_"):
                    raise RuntimeError(f"Recording leakage detected: {p.name} in {fold}/{split}")
    if not files:
        raise FileNotFoundError(f"No files resolved for {fold}/{split} under {fold_dir}")
    return files


def _recording_stratified_subsample(
    scenes: list[dict],
    target_budget: int,
    subsample_seed: int,
) -> list[dict]:
    """Deterministically subsample train scenes stratified by recording to ~target_budget targets."""
    total_targets = sum(s["n_targets"] for s in scenes)
    if target_budget <= 0 or target_budget >= total_targets:
        return scenes

    by_rec: dict[str, list[int]] = defaultdict(list)
    for idx, sc in enumerate(scenes):
        by_rec[sc["recording"]].append(idx)

    frac = float(target_budget) / float(total_targets)
    kept_indices: list[int] = []
    for rec_idx, rec_name in enumerate(sorted(by_rec.keys())):
        rec_idxs = np.asarray(by_rec[rec_name], dtype=np.int64)
        rec_targets = sum(scenes[int(i)]["n_targets"] for i in rec_idxs)
        goal = max(1, int(round(rec_targets * frac)))
        rng = np.random.default_rng(int(subsample_seed) + rec_idx)
        perm = rng.permutation(len(rec_idxs))
        acc = 0
        for p_i in perm:
            sc_idx = int(rec_idxs[int(p_i)])
            kept_indices.append(sc_idx)
            acc += int(scenes[sc_idx]["n_targets"])
            if acc >= goal:
                break

    kept_indices.sort()
    return [scenes[i] for i in kept_indices]


class UntruncatedETHUCYDataset(Dataset):
    """Scene-level untruncated ETH/UCY dataset preserving all visible agents."""

    def __init__(
        self,
        data_root: str | Path,
        fold: str,
        split: str,
        obs_len: int = OBS_LEN,
        pred_len: int = PRED_LEN,
        max_scenes: int | None = None,
        target_budget: int | None = None,
        subsample_seed: int = 20261203,
    ) -> None:
        self.data_root = Path(data_root)
        self.fold = fold
        self.split = split
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.target_budget = int(target_budget) if target_budget is not None else None
        self.subsample_seed = int(subsample_seed)
        self.files = _split_files(self.data_root, fold, split)
        self.scenes: list[dict] = []

        for fpath in self.files:
            rec_name = fpath.stem
            frames, sorted_t = _parse_label_file(fpath)
            frame_set = set(sorted_t)
            for t0 in sorted_t:
                obs_ts = [t0 - (obs_len - 1) + dt for dt in range(obs_len)]
                fut_ts = [t0 + 1 + dt for dt in range(pred_len)]
                if not all(t in frame_set for t in obs_ts):
                    continue
                if not all(t in frame_set for t in fut_ts):
                    continue

                obs_agents = set(frames[obs_ts[0]].keys())
                for t in obs_ts[1:]:
                    obs_agents &= frames[t].keys()
                if not obs_agents:
                    continue

                sorted_obs = sorted(obs_agents)
                fut_agents = set(sorted_obs)
                for t in fut_ts:
                    fut_agents &= frames[t].keys()
                if not fut_agents:
                    continue

                n_agents = len(sorted_obs)
                past = np.zeros((n_agents, obs_len, 2), dtype=np.float32)
                future = np.zeros((n_agents, pred_len, 2), dtype=np.float32)
                avail_mask = np.ones((n_agents, obs_len), dtype=bool)
                target_mask = np.zeros((n_agents,), dtype=bool)
                ped_ids = np.array(sorted_obs, dtype=np.int64)

                for i, pid in enumerate(sorted_obs):
                    past[i] = np.stack([frames[t][pid] for t in obs_ts], axis=0)
                    if pid in fut_agents:
                        target_mask[i] = True
                        future[i] = np.stack([frames[t][pid] for t in fut_ts], axis=0)

                self.scenes.append(
                    {
                        "past": past,
                        "future": future,
                        "avail_mask": avail_mask,
                        "target_mask": target_mask,
                        "ped_ids": ped_ids,
                        "frame_t0": int(t0),
                        "recording": rec_name,
                        "n_agents": int(n_agents),
                        "n_targets": int(target_mask.sum()),
                    }
                )
                if max_scenes is not None and len(self.scenes) >= max_scenes:
                    break
            if max_scenes is not None and len(self.scenes) >= max_scenes:
                break

        if self.split == "train" and self.target_budget is not None:
            self.scenes = _recording_stratified_subsample(
                self.scenes, target_budget=self.target_budget, subsample_seed=self.subsample_seed
            )

        self.scene_sizes = [s["n_agents"] for s in self.scenes]
        self.total_targets = int(sum(s["n_targets"] for s in self.scenes))
        rec_counts: dict[str, int] = defaultdict(int)
        for s in self.scenes:
            rec_counts[s["recording"]] += int(s["n_targets"])
        self.recording_target_counts = dict(sorted(rec_counts.items()))

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, idx: int) -> dict:
        return self.scenes[idx]


class SceneBatchSampler(Sampler[list[int]]):
    """Bucketed scene sampler grouping similar agent counts to minimize padding waste."""

    def __init__(
        self,
        sizes: Iterable[int],
        batch_size: int,
        seed: int = 42,
        shuffle: bool = True,
        bucket_jitter: int = 2,
    ) -> None:
        self.sizes = np.asarray(list(sizes), dtype=np.int64)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.bucket_jitter = int(bucket_jitter)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches(self) -> list[list[int]]:
        n = len(self.sizes)
        if n == 0:
            return []
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        if self.shuffle:
            keys = self.sizes.astype(np.float64) + rng.uniform(
                -self.bucket_jitter, self.bucket_jitter + 1e-6, size=n
            )
            order = np.argsort(keys, kind="mergesort")
        else:
            order = np.argsort(self.sizes, kind="stable")

        batches = [
            order[i : i + self.batch_size].tolist()
            for i in range(0, n, self.batch_size)
        ]
        if self.shuffle and len(batches) > 1:
            perm = rng.permutation(len(batches))
            batches = [batches[i] for i in perm]
        return batches

    def __iter__(self):
        return iter(self._build_batches())

    def __len__(self) -> int:
        return math.ceil(len(self.sizes) / self.batch_size)


def collate_scenes(batch: list[dict]) -> dict:
    """Pad variable-N scene batch to batch N_max."""
    b = len(batch)
    n_max = max(item["n_agents"] for item in batch)
    obs_len = batch[0]["past"].shape[1]
    pred_len = batch[0]["future"].shape[1]

    past = torch.zeros((b, n_max, obs_len, 2), dtype=torch.float32)
    future = torch.zeros((b, n_max, pred_len, 2), dtype=torch.float32)
    agent_mask = torch.zeros((b, n_max), dtype=torch.bool)
    avail_mask = torch.zeros((b, n_max, obs_len), dtype=torch.bool)
    target_mask = torch.zeros((b, n_max), dtype=torch.bool)
    ped_ids = torch.full((b, n_max), -1, dtype=torch.int64)
    n_agents = torch.zeros((b,), dtype=torch.int64)
    frame_t0 = []
    recording = []

    for bi, item in enumerate(batch):
        na = item["n_agents"]
        past[bi, :na] = torch.from_numpy(item["past"])
        future[bi, :na] = torch.from_numpy(item["future"])
        agent_mask[bi, :na] = True
        avail_mask[bi, :na] = torch.from_numpy(item["avail_mask"])
        target_mask[bi, :na] = torch.from_numpy(item["target_mask"])
        ped_ids[bi, :na] = torch.from_numpy(item["ped_ids"])
        n_agents[bi] = na
        frame_t0.append(item["frame_t0"])
        recording.append(item["recording"])

    return {
        "past": past,
        "future": future,
        "agent_mask": agent_mask,
        "avail_mask": avail_mask,
        "target_mask": target_mask,
        "ped_ids": ped_ids,
        "n_agents": n_agents,
        "frame_t0": frame_t0,
        "recording": recording,
    }

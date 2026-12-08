"""Zero-training pre-check of the injected test set (MC-B, MC-C, MC-D before any training).

Pool membership depends only on positions and the fixed anchors, so in-pool rates computed here equal those of
every trained arm. Usage: python -I precheck_geometry.py --data <labels_root> --folds univ,zara02 --out PRECHECK.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import known_lib as K  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset  # noqa: E402


@torch.no_grad()
def precheck(data: str, fold: str) -> dict:
    base = UntruncatedETHUCYDataset(data, fold=fold, split="test")
    ds = K.InjectedDataset(base, "test")
    cfg, _ = K.arm_cfg("N2_l1e2")
    enc = K.EncoderKnown(cfg).eval()
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=64, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=K.collate_injected)
    inL, inD, hasD, dL, dD, lv, nag = [], [], [], [], [], [], []
    for batch in loader:
        P, av, ag = batch["past"], batch["avail_mask"], batch["agent_mask"]
        _, p_ref, R, _ = enc.compute_local_frames(P, av)
        z = torch.zeros(P.shape[0], P.shape[1], cfg.d_model)
        _, pool_idx, pool_valid, _, _ = enc.retrieve_pool(p_ref, R, z, ag)
        for b in range(P.shape[0]):
            h, jl, jd = int(batch["inj_host"][b]), int(batch["inj_leader"][b]), int(batch["inj_dist"][b])
            inL.append(bool(((pool_idx[b, h] == jl) & pool_valid[b, h]).any()))
            hasD.append(jd >= 0)
            inD.append(bool(((pool_idx[b, h] == jd) & pool_valid[b, h]).any()) if jd >= 0 else False)
            dL.append(float(torch.linalg.vector_norm(P[b, jl, -1] - P[b, h, -1])))
            dD.append(float(torch.linalg.vector_norm(P[b, jd, -1] - P[b, h, -1])) if jd >= 0 else np.nan)
            lv.append(float(batch["inj_level"][b]))
            nag.append(int(batch["n_agents"][b]))
    inL, inD, hasD, dL, dD, lv = map(np.asarray, (inL, inD, hasD, dL, dD, lv))
    diff = np.abs(dD - dL)[hasD]
    return {
        "fold": fold, "scenes": len(base), "items": len(ds), "items_sha256": K.items_digest(
            np.sort(np.array([f"{base.scenes[si]['recording']}|{base.scenes[si]['frame_t0']}|{h}" for si, h, *_ in ds.items]))),
        "items_per_level": {int(a): int((lv == a).sum()) for a in K.LEVELS_DEG},
        "MC_D_hasD": float(hasD.mean()),
        "MC_C_inpool_L": float(inL.mean()), "MC_C_inpool_D": float(inD[hasD].mean()),
        "MC_C_inpool_L_by_level": {int(a): float(inL[lv == a].mean()) for a in K.LEVELS_DEG},
        "MC_B_absdiff_median": float(np.median(diff)), "MC_B_absdiff_p95": float(np.quantile(diff, 0.95)),
        "leader_dist_quantiles": [float(x) for x in np.quantile(dL, [0.05, 0.5, 0.95])],
        "scene_agents_median": float(np.median(nag)), "share_items_over_17_agents": float(np.mean(np.array(nag) > 17)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--folds", default=",".join(K.FOLDS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {f: precheck(a.data, f) for f in a.folds.split(",")}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

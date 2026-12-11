"""EXP-BZ-WHT Stage 0: fit the per-fold head transforms on clean training windows and report conditioning.

    python fit_whitening.py --data <data_root> --out stage0 \
        --code48 research_archive/48_demo_fair_v22s/code --code57 research_archive/57_exp_bzphys_v22s/code

Writes stage0/WHITEN_<fold>_<mode>_<prior>.json (read by whiten_modes.build_model) and STAGE0_SUMMARY.json.
CPU, no training. The test split is read only to report held-out conditioning; it is never used for fitting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="stage0")
    ap.add_argument("--code48", required=True)
    ap.add_argument("--code57", required=True)
    ap.add_argument("--folds", nargs="*", default=["eth", "hotel", "univ", "zara01", "zara02"])
    a = ap.parse_args()
    sys.path[:0] = [str(Path(__file__).resolve().parent), a.code57, a.code48]

    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from arms_demo_fair import ARM_SPECS_DEMO_FAIR
    from encoder_v22s import EncoderV22Spec
    from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes
    import whiten_fit as WF
    import whiten_modes as W58

    import copy
    torch.manual_seed(0)
    enc = EncoderV22Spec(copy.deepcopy(ARM_SPECS_DEMO_FAIR["R_ART"]["enc_cfg"])).eval()   # frames are geometry only

    @torch.no_grad()
    def collect(ds):
        sampler = SceneBatchSampler(ds.scene_sizes, batch_size=32, seed=0, shuffle=True, bucket_jitter=2)
        sampler.set_epoch(1)
        Ys, vs = [], []
        for b in DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes):
            tm = b["target_mask"]
            if not tm.any():
                continue
            _, _, aux = enc(b["past"], b["avail_mask"], b["agent_mask"], p_cur=0.9)
            R, p_ref, P = aux["R"][tm], aux["p_ref"][tm], aux["P"][tm]
            Ys.append(torch.einsum("mji,mtj->mti", R, b["future"][tm] - p_ref.unsqueeze(1)).numpy())
            vs.append(torch.einsum("mji,mj->mi", R, P[:, 7] - P[:, 6]).numpy())
        return np.concatenate(Ys), np.concatenate(vs)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, ok = [], True
    for fold in a.folds:
        Ytr, vtr = collect(UntruncatedETHUCYDataset(a.data, fold=fold, split="train"))
        Yte, vte = collect(UntruncatedETHUCYDataset(a.data, fold=fold, split="test"))
        sp_tr, sp_te = np.linalg.norm(vtr, axis=1) / WF.DT, np.linalg.norm(vte, axis=1) / WF.DT
        for mode, prior in W58.WHITEN_FILES:
            d_tr = WF.target_increments(Ytr, vtr, prior)
            d_te = WF.target_increments(Yte, vte, prior)
            W = WF.fit_whitening(d_tr, sp_tr, mode)
            W.update({"fold": fold, "prior": prior, "n_train_windows": int(len(d_tr)), "n_test_windows": int(len(d_te))})
            W["cond_inc_test"] = WF.cond_of(d_te)
            W["cond_head_test"] = WF.cond_of(WF.head_targets(d_te, sp_te, W))
            W58.whiten_path(out, fold, mode, prior).write_text(json.dumps(W, indent=2) + "\n", encoding="utf-8")
            row = {k: W[k] for k in ("fold", "mode", "prior", "n_train_windows", "n_test_windows", "kappa", "cond_inc",
                                     "cond_head", "cond_inc_test", "cond_head_test", "mean_sq_singular_A", "A_sha256")}
            if W["law"] is not None:
                row.update({k: W["law"][k] for k in ("beta_long", "beta_lat", "v_ref")})
            rows.append(row)
            ok &= bool(np.isfinite(W["kappa"]) and W["cond_head"] <= 1.05)
            if mode == "global":
                ok &= bool(abs(W["mean_sq_singular_A"] - 1.0) < 1.0e-6)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    summary = {"study": W58.STUDY, "stage": "0", "decision": "OK" if ok else "FAIL", "rows": rows,
               "constants": {k: getattr(WF, k) for k in ("N_ORDER", "T_PRED", "DT", "V_LO", "V_HI", "V_FIT_MIN", "N_BINS", "MIRROR")}}
    (out / "STAGE0_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("STAGE 0:", summary["decision"])


if __name__ == "__main__":
    main()

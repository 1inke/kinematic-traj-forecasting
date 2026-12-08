"""EXP-SELF-INFO T1 runner: train one history-truncated arm with the unchanged Phase 49 training loop, then dump
encoder outputs for T2.

Arms: T1_SELF_K2 / T1_SELF_K4 / T1_SELF_K8 / T1_BASE_K2 / T1_BASE_K8 (R_ART configuration, v2b loss, 40 epochs,
same optimiser, schedule, EMA and augmentation as Phase 48/49 -- train_eval_where.train_and_eval_demo_fair is used
as is; only build_model_and_spec is extended).

Outputs in --out: RESULT.json and METRICS.npz (as train_eval_where.py), EMB_test.npz and EMB_val.npz (encoder output
per target window), DUMP.json (MC-T1a truncation invariance + counts).

PYTHONPATH=<repo>/research_archive/48_demo_fair_v22s/code:<repo>/research_archive/49_exp_where_v22s/code:<this dir>
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

import train_eval_where as TEW  # Phase 49 runner (itself a copy of the Phase 48 runner)
import selfinfo_lib as S

_orig_build = TEW.build_model_and_spec


def build_model_and_spec(arm: str, device: str, seed: int):
    if arm.startswith("T1_"):
        TEW.seed_all(seed)
        model, spec = S.build_t1_model(arm, device, seed)
        model.dec_cfg = copy.deepcopy(spec["dec_cfg"])
        return model, spec
    return _orig_build(arm, device, seed)


TEW.build_model_and_spec = build_model_and_spec  # train_and_eval_demo_fair resolves this module-level name at call time


def dump_split(arm: str, ckpt_path: Path, data_root: str, fold: str, split: str, device: str, out_file: Path) -> dict:
    from eth_ucy_untruncated import UntruncatedETHUCYDataset

    model, _ = build_model_and_spec(arm, device, seed=0)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["ema"])
    ds = UntruncatedETHUCYDataset(data_root, fold=fold, split=split)
    arrays, checks = S.dump_embeddings(model, ds, device=device)
    np.savez_compressed(out_file, **arrays)
    checks["split"] = split
    checks["ckpt_epoch"] = int(ck["epoch"])
    return checks


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fold", required=True, choices=S.FOLDS)
    p.add_argument("--arm", required=True, choices=S.T1_ALL)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--keep-ckpt", action="store_true", help="keep ckpt_latest.pt after the embedding dump")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    ckpt = out / "ckpt_latest.pt"
    dump_json = out / "DUMP.json"

    res = TEW.train_and_eval_demo_fair(args.data, out, fold=args.fold, arm=args.arm, seed=args.seed, epochs=args.epochs,
                                       batch_size=args.batch_size, keep_ckpt=True, device=dev)
    if not dump_json.is_file():
        if not ckpt.is_file():
            raise FileNotFoundError(f"{ckpt} missing: RESULT.json exists but embeddings were never dumped; "
                                    f"delete RESULT.json in {out} and rerun")
        checks = {sp: dump_split(args.arm, ckpt, args.data, args.fold, sp, dev, out / f"EMB_{sp}.npz")
                  for sp in ("test", "val")}
        dump_json.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    if not args.keep_ckpt and ckpt.is_file():
        ckpt.unlink()
    d = json.loads(dump_json.read_text())
    ts = res["test_summary"]
    print(f"SELFINFO_DONE {args.fold} {args.arm} s{args.seed}: minFDE={ts['minFDE']:.4f} Top1={ts['Top1_FDE']:.4f} "
          f"params={res['parameters']} k_star={ts['mean_k_star']:.2f} mc_t1a={d['test']['mc_t1a_pass']} "
          f"time={res['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

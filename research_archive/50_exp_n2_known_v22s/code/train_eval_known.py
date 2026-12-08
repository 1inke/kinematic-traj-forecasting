"""EXP-N2-KNOWN single run: train one arm on one fold with known-benefit injection, then evaluate.

Same optimiser, schedule, loss and augmentation as Phase 47 (train_eval_n2.py); differences: training scenes go
through InjectedDataset('train'); arms from known_lib.ARMS; extra test evaluation on InjectedDataset('test').

Usage: python -I train_eval_known.py --data <labels_root> --out <run_dir> --fold univ --arm N2_l1e2 --seed 42
"""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import known_lib as K  # noqa: E402  (also puts the Phase 47 code on sys.path)
from art_decoder import ARTNonARDecoder, TrajectoryV21Model  # noqa: E402
from encoder_n2 import lam_schedule  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset  # noqa: E402
from eval_anc_sup import evaluate_anc_sup  # noqa: E402
from losses_n2 import compute_n2_loss  # noqa: E402
from train_eval_n2 import ModelEMA, augment_scene_se2, seed_all  # noqa: E402


def build_model(arm: str, device: str, seed: int):
    seed_all(seed)
    cfg, lam = K.arm_cfg(arm)
    enc = K.EncoderKnown(cfg)
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout)
    return TrajectoryV21Model(enc, dec).to(device), lam


def summarize_inj(d: dict) -> dict:
    out = {"n_items": int(len(d["key"])), "items_sha256": K.items_digest(d["key"]),
           "inpool_L": float(np.mean(d["inpool_L"])), "inpool_D": float(np.mean(d["inpool_D"][d["has_D"]])),
           "has_D": float(np.mean(d["has_D"]))}
    for lv in K.LEVELS_DEG:
        m = d["level"] == lv
        out[f"AR_L_{int(lv)}"] = float(np.nanmean(d["ar_L"][m])) if m.any() else None
        out[f"benefit_fde_{int(lv)}"] = float(1 - d["fde_full"][m].mean() / d["fde_noL"][m].mean()) if m.any() else None
    out["AR_D"] = float(np.nanmean(d["ar_D"])) if np.isfinite(d["ar_D"]).any() else None
    hd = d["has_D"]
    out["benefit_fde_D"] = float(1 - d["fde_full"][hd].mean() / d["fde_noD"][hd].mean()) if hd.any() else None
    out["host_minFDE_full"] = float(d["fde_full"].mean())
    return out


def run(args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "RESULT.json").is_file():
        return json.loads((out / "RESULT.json").read_text())
    t0 = time.perf_counter()
    dev = args.device
    train_base = UntruncatedETHUCYDataset(args.data, fold=args.fold, split="train")
    val_ds = UntruncatedETHUCYDataset(args.data, fold=args.fold, split="val")
    test_ds = UntruncatedETHUCYDataset(args.data, fold=args.fold, split="test")
    train_ds = K.InjectedDataset(train_base, "train", seed=args.seed)
    inj_test = K.InjectedDataset(test_ds, "test")

    model, lam_price = build_model(args.arm, dev, args.seed)
    cfg = model.encoder.cfg
    ema = ModelEMA(model, decay=0.995)
    sampler = SceneBatchSampler(train_ds.scene_sizes, batch_size=args.batch_size, seed=args.seed, shuffle=True)
    spe = max(len(sampler), 1)
    total = args.epochs * spe
    warm = min(spe * 2, max(total // 10, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(max((s - warm) / max(total - warm, 1), 0.0), 1.0))))
    aug_rng = torch.Generator(device=dev).manual_seed(args.seed + 17)
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        sampler.set_epoch(ep)
        train_ds.set_epoch(ep)
        if cfg.selection_mode in ("N2", "W2C"):
            lam_cur, gate_on = lam_schedule(ep, lam_price, warmup=5, ramp=10)
            if cfg.selection_mode == "W2C":
                lam_cur = 0.0
        else:
            lam_cur, gate_on = 0.0, True
        model.encoder.n2_gate_on = gate_on
        loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=K.collate_injected)
        acc = {"loss": 0.0, "price": 0.0, "steps": 0, "arL_sum": 0.0, "arL_n": 0}
        for batch in loader:
            tm = batch["target_mask"].to(dev)
            if not tm.any():
                continue
            P, F = augment_scene_se2(batch["past"].to(dev), batch["future"].to(dev), aug_rng)
            av, ag = batch["avail_mask"].to(dev), batch["agent_mask"].to(dev)
            Y, logits, aux = model(P, av, ag, p_cur=1.0)
            loss, det = compute_n2_loss(Y, logits, aux, F, tm, av, lam_cur=lam_cur)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss epoch {ep}: {det}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            ema.update(model)
            acc["loss"] += det["total"]; acc["price"] += det["price"]; acc["steps"] += 1
            with torch.no_grad():  # training-time leader admission (monitoring only)
                for b in range(P.shape[0]):
                    h, jl = int(batch["inj_host"][b]), int(batch["inj_leader"][b])
                    if h < 0:
                        continue
                    ar, _, _ = K._admission(aux, b, h, K._host_slot(aux, b, h, jl))
                    if ar == ar:
                        acc["arL_sum"] += ar; acc["arL_n"] += 1
        row = {"epoch": ep, "lam_cur": lam_cur, "gate_on": gate_on, "loss": acc["loss"] / max(acc["steps"], 1),
               "price": acc["price"] / max(acc["steps"], 1), "train_AR_leader": acc["arL_sum"] / max(acc["arL_n"], 1)}
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            _, _, vs = evaluate_anc_sup(ema.module, val_ds, device=dev, batch_size=args.batch_size)
            row.update(val_minFDE=vs["minFDE"], val_mean_k_star=vs["mean_k_star"])
        history.append(row)

    ema.module.encoder.n2_gate_on = True
    _, _, clean = evaluate_anc_sup(ema.module, test_ds, device=dev, batch_size=args.batch_size)
    inj = K.evaluate_injected(ema.module, inj_test, device=dev, batch_size=args.batch_size)
    np.savez_compressed(out / "INJ.npz", **inj)
    if args.keep_ckpt:
        torch.save({"ema": ema.module.state_dict(), "arm": args.arm}, out / "ckpt_ema.pt")
    res = {
        "status": "PASS", "fold": args.fold, "arm": args.arm, "seed": args.seed, "lambda": lam_price,
        "selection_mode": cfg.selection_mode, "epochs": args.epochs,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "clean_test": {k: clean.get(k) for k in ("minADE", "minFDE", "J_cov", "mean_k_star", "nonsolo_zero_nb_rate")},
        "inj_test": summarize_inj(inj),
        "inj_npz_sha256": sha256((out / "INJ.npz").read_bytes()).hexdigest(),
        "history": history, "elapsed_sec": time.perf_counter() - t0,
    }
    (out / "RESULT.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fold", required=True)
    p.add_argument("--arm", required=True, choices=list(K.ARMS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--keep-ckpt", action="store_true")
    r = run(p.parse_args())
    print(json.dumps(r["inj_test"], indent=1))


if __name__ == "__main__":
    main()

"""EXP-WHERE zero-training runner: MC0 reproduction, E4 (gate signal), E5 (evaluation lens), E2a (token cap).

Example (on the server that holds the Phase 47/48 univ checkpoints):
  python -I run_where_zero.py --repo <repo>/research_archive --data-root <labels_root> \
      --ckpt47 "<p47_stage2_out>/runs/univ_{arm}_s{seed}/ckpt_latest.pt" \
      --ckpt48 "<p48_out>/runs/univ_{arm}_s{seed}/ckpt_latest.pt" --out WHERE_ZERO --device cuda
Checkpoints are the files kept by --keep-ckpt (Phase 47: all 4 arms on univ; Phase 48: R_ART/S_D0/S_D1 on univ).
EMA weights (key "ema") are evaluated, as in both studies.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
ARMS47 = ("B0_A0", "B1_full", "N2_0", "N2_star")
ARMS48 = ("R_ART", "S_D0", "S_D1")
CAPS = (None, 12, 9, 6, 3, 0)
RANDOM_CAPS = (6, 3)
N_RANDOM = 5
USEFUL_M = 0.01


def setup_paths(repo: Path) -> None:
    here = Path(__file__).resolve().parent
    for p in (here, repo / "47_n2_paid_gate_v22s" / "code", repo / "48_demo_fair_v22s" / "code"):
        sys.path.insert(0, str(p))


def load_models(args, torch):
    from train_eval_n2 import build_model_and_spec as build47
    from train_eval_demo_fair import build_model_and_spec as build48
    import where_lib as W
    from encoder_n2 import EncoderN2
    models = {}
    for arm in ARMS47:
        for s in SEEDS:
            p = Path(args.ckpt47.format(arm=arm, seed=s))
            if not p.is_file():
                continue
            m, spec = build47(arm, args.device, s, lam_star=0.003)
            sd = _ema(torch, p)
            m.encoder.load_state_dict(sd["encoder"], strict=True)
            m.decoder.load_state_dict(sd["decoder"], strict=True)
            models[(arm, s)] = (m.eval(), "p47")
            if arm in ("B1_full", "N2_star"):  # inference-time self-only variant with the same weights (I1-like)
                m_i1, _ = build47(arm, args.device, s, lam_star=0.003)
                enc_cls = W.make_self_only_encoder(EncoderN2)
                enc = enc_cls(copy.deepcopy(spec["cfg"])).to(args.device)
                enc.load_state_dict(m.encoder.state_dict(), strict=True)
                m_i1.encoder = enc
                m_i1.decoder.load_state_dict(m.decoder.state_dict(), strict=True)
                models[(arm + "_I1", s)] = (m_i1.eval(), "p47")
    for arm in ARMS48:
        for s in SEEDS:
            p = Path(args.ckpt48.format(arm=arm, seed=s))
            if not p.is_file():
                continue
            m, _ = build48(arm, args.device, s)
            m.load_state_dict(torch.load(p, map_location=args.device, weights_only=False)["ema"], strict=True)
            models[(arm, s)] = (m.eval(), "p48")
    return models


def _ema(torch, p):
    sd = torch.load(p, map_location="cpu", weights_only=False)["ema"]
    return {"encoder": {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")},
            "decoder": {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}}


def forward(model, kind, batch, device):
    past, av, ag, tg = (batch[k].to(device) for k in ("past", "avail_mask", "agent_mask", "target_mask"))
    p_cur = model.encoder.cfg.p_target
    if kind == "p48":
        return model(past, av, ag, p_cur=p_cur, target_mask=tg)
    return model(past, av, ag, p_cur=p_cur)


def scene_loader(ds, batch_size):
    from torch.utils.data import DataLoader
    from eth_ucy_untruncated import SceneBatchSampler, collate_scenes
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=batch_size, seed=0, shuffle=False, bucket_jitter=0)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)


def run_e5_and_mc0(args, models, ds, torch, out: Path) -> dict:
    """Per-window metrics + top-1 collisions + interaction strata for every model; MC0 vs RESULT.json."""
    import where_lib as W
    rows = {key: {k: [] for k in ("minADE", "minFDE", "top1_ADE", "top1_FDE", "col02", "col05")} for key in models}
    strata = {k: [] for k in ("d_obs", "threat", "group", "enc_gt", "gt_col02", "gt_col05")}
    keys = []
    cov = [0, 0]
    with torch.no_grad():
        for batch in scene_loader(ds, 16):
            tg_cpu = batch["target_mask"].numpy()
            for bi in range(tg_cpu.shape[0]):
                na = int(batch["n_agents"][bi])
                pst, fut = batch["past"][bi, :na].numpy(), batch["future"][bi, :na].numpy()
                st = W.interaction_strata(pst, fut, np.ones(na, bool), tg_cpu[bi, :na])
                gcol = W.collisions_top1(fut, pst[:, -1], tg_cpu[bi, :na])
                for i in np.where(tg_cpu[bi, :na])[0]:
                    for k in ("d_obs", "threat", "group", "enc_gt"):
                        strata[k].append(st[k][i])
                    strata["gt_col02"].append(gcol[0.2][i]); strata["gt_col05"].append(gcol[0.5][i])
                    keys.append(f"{batch['recording'][bi]}|{batch['frame_t0'][bi]}|{int(batch['ped_ids'][bi, i])}")  # = Phase 48 window_keys
            for key, (m, kind) in models.items():
                Yw, lg, aux_m = forward(m, kind, batch, args.device)
                if key[0] == "R_ART" and key[1] == 42:  # MC-E1c: share of pool slots for which E1 can build oracle features
                    _, fm = W.neighbor_future_feats(aux_m, batch["future"].to(args.device), batch["target_mask"].to(args.device), "zero")
                    pv = aux_m["pool_valid"] & batch["target_mask"].to(args.device).unsqueeze(-1)
                    cov[0] += int(fm.sum()); cov[1] += int(pv.sum())
                tg = batch["target_mask"].to(args.device)
                met = W.per_target_metrics(Yw, lg, batch["future"].to(args.device), tg)
                for k in ("minADE", "minFDE", "top1_ADE", "top1_FDE"):
                    rows[key][k].append(met[k].cpu().numpy())
                top = lg.argmax(-1)
                Yt = torch.gather(Yw, 2, top.view(*top.shape, 1, 1, 1).expand(-1, -1, 1, Yw.shape[3], 2)).squeeze(2).cpu().numpy()
                for bi in range(tg_cpu.shape[0]):
                    na = int(batch["n_agents"][bi])
                    c = W.collisions_top1(Yt[bi, :na], batch["past"][bi, :na, -1].numpy(), tg_cpu[bi, :na])
                    rows[key]["col02"].append(c[0.2][tg_cpu[bi, :na]]); rows[key]["col05"].append(c[0.5][tg_cpu[bi, :na]])
    arrays = {"keys": np.array(keys)}
    for k, v in strata.items():
        arrays[f"strata_{k}"] = np.array(v)
    mc0 = {}
    for key, d in rows.items():
        tag = f"{key[0]}_s{key[1]}"
        for k, v in d.items():
            arrays[f"{tag}__{k}"] = np.concatenate(v)
        rp = (args.repo / ("47_n2_paid_gate_v22s/results/stage2_runs" if models[key][1] == "p47" else "48_demo_fair_v22s/results/runs")
              / f"{args.fold}_{key[0]}_s{key[1]}" / "RESULT.json")
        if rp.is_file() and not args.max_scenes:
            ref = json.loads(rp.read_text())["test_summary"]["minFDE"]
            mine = float(arrays[f"{tag}__minFDE"].mean())
            mc0[tag] = {"recomputed": mine, "result_json": ref, "abs_diff": abs(mine - ref), "pass": abs(mine - ref) <= 1e-4}
    np.savez_compressed(out / "E5_WINDOWS.npz", **arrays)
    mc0["MC-E1c_oracle_slot_coverage"] = {"usable_slots": cov[0], "pool_slots_of_targets": cov[1],
                                          "share": (cov[0] / cov[1]) if cov[1] else None}
    return mc0


def run_e4(args, models, ds, torch, out: Path) -> None:
    import where_lib as W
    for (arm, s), (m, kind) in models.items():
        if arm not in ("N2_0", "B0_A0"):
            continue
        cf_all, sg_all, scene_id = [], [], 0
        for batch in scene_loader(ds, 1):
            past, fut, av, ag, tg = (batch[k].to(args.device) for k in ("past", "future", "avail_mask", "agent_mask", "target_mask"))
            p_cur = m.encoder.cfg.p_target
            cf = W.slot_drop_counterfactual(m, past, fut, av, ag, tg, p_cur=p_cur)
            if args.e4_agent_delete:
                ad = W.neighbor_counterfactual(m, past, fut, av, ag, tg, p_cur=p_cur, only_pool=True)
                cf.update({f"del_{k}": v for k, v in ad.items()})
            sg = W.slot_gradients(m, past, fut, av, ag, tg, p_cur=p_cur, lam=0.003, tau=m.encoder.cfg.tau_s)
            cf["scene"] = np.full(len(cf["i"]), scene_id); sg["scene"] = np.full(len(sg["i"]), scene_id)
            cf_all.append(cf); sg_all.append(sg); scene_id += 1
            if args.max_scenes and scene_id >= args.max_scenes:
                break
        cf, sg = _cat(cf_all), _cat(sg_all)
        np.savez_compressed(out / f"E4_{arm}_s{s}.npz", **{f"cf_{k}": v for k, v in cf.items()}, **{f"sg_{k}": v for k, v in sg.items()})


def _cat(lst):
    keys = set().union(*[d.keys() for d in lst])
    out = {}
    for k in keys:
        parts = [d[k] for d in lst if k in d]
        out[k] = np.concatenate(parts)
    # scene ids for the agent-deletion arrays (different length from slot-drop arrays)
    if any("del_i" in d for d in lst):
        out["del_scene"] = np.concatenate([np.full(len(d["del_i"]), d["scene"][0] if len(d["scene"]) else -1) for d in lst if "del_i" in d])
    return out


def run_e2a(args, models, ds, torch, out: Path) -> None:
    import where_lib as W
    res = {}
    for (arm, s), (m, kind) in models.items():
        if arm not in ("S_D0", "S_D1"):
            continue
        conds = [("score", c, 0) for c in CAPS] + [("random", c, r) for c in RANDOM_CAPS for r in range(N_RANDOM)]
        for mode, cap, r in conds:
            vals, tops, cnts = [], [], []
            with torch.no_grad(), W.cap_social_tokens(m, cap, mode, seed=1000 + r):
                for batch in scene_loader(ds, 16):
                    Yw, lg, aux = forward(m, kind, batch, args.device)
                    tg = batch["target_mask"].to(args.device)
                    met = W.per_target_metrics(Yw, lg, batch["future"].to(args.device), tg)
                    vals.append(met["minFDE"].cpu().numpy()); tops.append(met["top1_FDE"].cpu().numpy())
                    if aux.get("nb_tok_cnt") is not None and aux["nb_tok_cnt"].numel():
                        cnts.append(aux["nb_tok_cnt"].float().cpu().numpy())
            tag = f"{arm}_s{s}|{mode}|{cap}|{r}"
            res[tag] = float(np.concatenate(vals).mean())
            res[tag + "|top1"] = float(np.concatenate(tops).mean())
            res[tag + "|tok"] = float(np.concatenate(cnts).mean()) if cnts else None
    (out / "E2A_TOKEN_CAP.json").write_text(json.dumps(res, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--fold", default="univ")
    ap.add_argument("--ckpt47", required=True)
    ap.add_argument("--ckpt48", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", default="e5,e4,e2a")
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--e4-agent-delete", action="store_true", help="also run the agent-deletion counterfactual (slower)")
    args = ap.parse_args()
    args.repo = args.repo.resolve()
    setup_paths(args.repo)
    import torch
    from eth_ucy_untruncated import UntruncatedETHUCYDataset
    args.out.mkdir(parents=True, exist_ok=True)
    ds = UntruncatedETHUCYDataset(args.data_root, fold=args.fold, split="test",
                                  max_scenes=args.max_scenes or None)
    models = load_models(args, torch)
    log = {"models": sorted(f"{a}_s{s}" for a, s in models), "n_scenes": len(ds), "n_targets": ds.total_targets}
    t0 = time.time()
    parts = set(args.parts.split(","))
    if "e5" in parts:
        log["MC0"] = run_e5_and_mc0(args, models, ds, torch, args.out)
    if "e4" in parts:
        run_e4(args, models, ds, torch, args.out)
    if "e2a" in parts:
        run_e2a(args, models, ds, torch, args.out)
    log["elapsed_sec"] = time.time() - t0
    (args.out / "WHERE_ZERO_LOG.json").write_text(json.dumps(log, indent=2, default=str) + "\n")
    print(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()

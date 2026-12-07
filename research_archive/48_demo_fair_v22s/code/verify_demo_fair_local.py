"""Local pre-flight checks for EXP-DEMO-FAIR: compile, MC1 gradient ratios, MC2 param counts, and N=1/12/30 smoke + real univ batch MC3."""
from __future__ import annotations

import copy
import glob
import json
import os
from pathlib import Path
import py_compile
import sys

if sys.platform == "win32":
    _lib_bin = Path(sys.executable).parent / "Library" / "bin"
    if _lib_bin.is_dir():
        os.add_dll_directory(str(_lib_bin))
        os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

EXP_ROOT = Path(__file__).resolve().parent
SRC_DIR = EXP_ROOT / "source"
OUT_DIR = EXP_ROOT / "outputs"
DATA_ROOT = Path("datasets/eth_ucy/labels")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arms_demo_fair import ALL8_ARMS  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402
from losses_v2b import decoder_v2b_loss  # noqa: E402
from train_eval_demo_fair import build_model_and_spec  # noqa: E402


def _synth_batch(n: int, seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    b, t = 2, 8
    start = torch.rand(b, n, 1, 2, generator=g) * 10.0
    vel = (torch.rand(b, n, 1, 2, generator=g) - 0.5) * 1.0
    past = start + vel * torch.arange(t).view(1, 1, t, 1) + 0.02 * torch.randn(b, n, t, 2, generator=g)
    future = past[:, :, -1:, :] + vel * torch.arange(1, 13).view(1, 1, 12, 1)
    avail = torch.ones(b, n, t, dtype=torch.bool)
    if n > 2:
        avail[:, -1, :3] = False
    agent = torch.ones(b, n, dtype=torch.bool)
    target = torch.ones(b, n, dtype=torch.bool)
    if n > 2:
        target[:, -1] = False
    return past, future, avail, agent, target


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    py_files = sorted(glob.glob(str(SRC_DIR / "*.py")))
    for pf in py_files:
        py_compile.compile(pf, doraise=True)

    # Parameter counts & MC2
    params = {}
    for arm in ALL8_ARMS:
        m, _ = build_model_and_spec(arm, device="cpu", seed=42)
        params[arm] = {
            "encoder": int(sum(p.numel() for p in m.encoder.parameters())),
            "decoder": int(sum(p.numel() for p in m.decoder.parameters())),
            "total": int(sum(p.numel() for p in m.parameters())),
        }

    sd1_dec = params["S_D1"]["decoder"]
    sd0w_dec = params["S_D0_wide"]["decoder"]
    mc2_rel = abs(sd0w_dec - sd1_dec) / float(sd1_dec)
    mc2_pass = mc2_rel <= 0.05

    # MC1: ||dY/dQ_s|| / ||dY/dQ_m|| at initialization
    mc1 = {}
    past, future, avail, agent, target = _synth_batch(24, seed=7)
    for arm in ("S_D1", "H_D1", "S_D1_byp", "S_D1_noaux"):
        mod, _ = build_model_and_spec(arm, device="cpu", seed=42)
        mod.train()
        Yw, _, aux = mod(past, avail, agent, p_cur=0.9, target_mask=target, return_queries=True)
        dtgt = aux["dec_tgt"]
        qm, qs = dtgt["Q_m"], dtgt["Q_s"]
        y_loc = dtgt["Y_local"]
        probe = (y_loc ** 2).sum()
        mod.zero_grad()
        probe.backward()
        gm = float(torch.linalg.vector_norm(qm.grad).item())
        gs = float(torch.linalg.vector_norm(qs.grad).item())
        ratio = gs / max(gm, 1e-12)
        if arm == "S_D1_byp":
            ok = ratio < 0.1
        else:
            ok = 0.3 <= ratio <= 3.0
        mc1[arm] = {
            "norm_dY_dQm": gm,
            "norm_dY_dQs": gs,
            "ratio_Qs_over_Qm": ratio,
            "res_rms_ratio": float(dtgt["res_rms_ratio"].item()) if dtgt.get("res_rms_ratio") is not None else None,
            "pass": ok,
        }
    mc1_pass = all(v["pass"] for v in mc1.values())

    # Smoke forward + loss + backward + U1 across N=1, 12, 30 and all 8 arms
    smoke_ok = True
    for n in (1, 12, 30):
        p_s, f_s, av_s, ag_s, tg_s = _synth_batch(n, seed=100 + n)
        for arm in ALL8_ARMS:
            mod, spec = build_model_and_spec(arm, device="cpu", seed=42)
            mod.train()
            y_w, lg, aux = mod(p_s, av_s, ag_s, p_cur=0.9, target_mask=tg_s)
            loss, _ = decoder_v2b_loss(
                mod, y_w, lg, aux, f_s, tg_s, ag_s,
                lam_anc=spec["lam_anc"], w_cls=spec["w_cls"], w_ts=spec["w_ts"], w_m=spec["w_m"], soft_weight=0.15,
            )
            assert torch.isfinite(loss), f"Non-finite loss {arm} n={n}"
            loss.backward()
            if mod.dec_cfg.has_state_branch:
                mod.eval()
                with torch.no_grad():
                    y_tm, _, _ = mod(p_s, av_s, ag_s, p_cur=0.9, target_mask=tg_s, state_ablation="time_mean")
                    y_sh, _, _ = mod(p_s, av_s, ag_s, p_cur=0.9, target_mask=tg_s, state_ablation="shuffle_batch")
                assert torch.isfinite(y_tm).all() and torch.isfinite(y_sh).all()

    # Check real univ batch MC3 (>50% targets have >=1 neighbor token)
    univ_test = UntruncatedETHUCYDataset(DATA_ROOT, fold="univ", split="test", max_scenes=64)
    sampler = SceneBatchSampler(univ_test.scene_sizes, batch_size=32, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(univ_test, batch_sampler=sampler, collate_fn=collate_scenes)
    mod_sd1, _ = build_model_and_spec("S_D1", device="cpu", seed=42)
    mod_sd1.eval()
    nb_cnts = []
    with torch.no_grad():
        for batch in loader:
            if not batch["target_mask"].any():
                continue
            _, _, aux = mod_sd1(batch["past"], batch["avail_mask"], batch["agent_mask"], p_cur=0.9, target_mask=batch["target_mask"])
            nb_cnts.append(aux["nb_tok_cnt"])
    nb_all = torch.cat(nb_cnts, dim=0)
    mc3_univ_rate = float((nb_all >= 1.0).float().mean().item())
    mc3_univ_mean = float(nb_all.mean().item())

    report = {
        "compiled_files": len(py_files),
        "params": params,
        "MC2": {
            "S_D1_decoder": sd1_dec,
            "S_D0_wide_decoder": sd0w_dec,
            "rel_diff": mc2_rel,
            "pass": mc2_pass,
        },
        "MC1": mc1,
        "MC1_all_pass": mc1_pass,
        "smoke_N1_N12_N30_all_8_arms": smoke_ok,
        "MC3_univ_sample64_init": {
            "has_nb_tok_rate": mc3_univ_rate,
            "mean_nb_tok_cnt": mc3_univ_mean,
            "pass": mc3_univ_rate >= 0.50,
        },
    }
    (OUT_DIR / "LOCAL_PREFLIGHT_MC1_MC2.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    assert mc2_pass and mc1_pass and mc3_univ_rate >= 0.50, "EXP-DEMO-FAIR pre-flight failed!"


if __name__ == "__main__":
    main()

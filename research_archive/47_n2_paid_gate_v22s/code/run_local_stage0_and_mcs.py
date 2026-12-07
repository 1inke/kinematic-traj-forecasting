"""Local pre-flight checks (MC1-MC5, MC8) + Stage 0 zero-training probe on Phase 43 A0 univ checkpoints."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

if sys.platform == "win32":
    _lib_bin = Path(sys.executable).parent / "Library" / "bin"
    if _lib_bin.is_dir():
        os.add_dll_directory(str(_lib_bin))
        os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")

import torch  # noqa: E402
import numpy as np  # noqa: E402

EXP_ROOT = Path(__file__).resolve().parent
SRC_DIR = EXP_ROOT / "source"
OUT_DIR = EXP_ROOT / "outputs"
REPO_WORK = EXP_ROOT.parent
DATA_ROOT = Path("datasets/eth_ucy/labels")
P43_RUNS = REPO_WORK / "EXP_ANC_SUP_20261205" / "outputs" / "local_anc_sup" / "runs"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arms_n2 import MAIN_ARMS, build_arm_spec  # noqa: E402
from art_decoder import ARTNonARDecoder, TrajectoryV21Model  # noqa: E402
from defs_path_keep import verify_mc5  # noqa: E402
from encoder_n2 import EncoderN2, price_loss  # noqa: E402
from eth_ucy_untruncated import UntruncatedETHUCYDataset  # noqa: E402
from eval_anc_sup import evaluate_anc_sup  # noqa: E402
from eval_n2 import evaluate_n2_mech  # noqa: E402
from losses_anc_sup import trajectory_loss  # noqa: E402


def _build_arm_model(arm: str, lam_star: float = 0.01, seed: int = 42, device: str = "cpu") -> TrajectoryV21Model:
    torch.manual_seed(seed)
    spec = build_arm_spec(arm, lam_star=lam_star)
    cfg = copy.deepcopy(spec["cfg"])
    enc = EncoderN2(cfg)
    dec = ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout)
    return TrajectoryV21Model(enc, dec).to(device)


def _synth_scene(n: int, seed: int) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    b, t = 2, 8
    start = torch.rand(b, n, 1, 2, generator=g) * 12.0
    vel = (torch.rand(b, n, 1, 2, generator=g) - 0.5) * 1.0
    past = start + vel * torch.arange(t).view(1, 1, t, 1) + 0.03 * torch.randn(b, n, t, 2, generator=g)
    future = past[:, :, -1:, :] + vel * torch.arange(1, 13).view(1, 1, 12, 1)
    avail = torch.ones(b, n, t, dtype=torch.bool)
    avail[:, -3:, :4] = False
    agent = torch.ones(b, n, dtype=torch.bool)
    target = torch.ones(b, n, dtype=torch.bool)
    target[:, -3:] = False
    return past, future, avail, agent, target


def run_mcs() -> dict:
    # MC1: forward gamma == m, and m == 1[s_nb > s_self] & pool_avail
    mc1_res = {}
    for n in (12, 30):
        model = _build_arm_model("N2_0", seed=42).eval()
        past, _, avail, agent, _ = _synth_scene(n, 1)
        with torch.no_grad():
            _, _, aux = model(past, avail, agent, p_cur=1.0)
        m, gmm, s_nb, s_self, pav = aux["m_nb"], aux["gamma_nb"], aux["s_nb"], aux["s_self"], aux["pool_avail"]
        rule = ((s_nb - s_self.unsqueeze(2)) > 0.0) & pav
        max_diff = float((gmm - m.to(gmm.dtype)).abs().max().item())
        eq_rule = bool(torch.equal(m, rule))
        mc1_res[f"n{n}"] = {
            "gamma_minus_mask_max": max_diff,
            "mask_eq_rule": eq_rule,
            "pass": (max_diff < 1e-6) and eq_rule,
        }
    mc1_pass = all(v["pass"] for v in mc1_res.values())

    # MC2: gate off == full on identical weights
    mc2_res = {}
    for n in (12, 30):
        m_n2 = _build_arm_model("N2_0", seed=42).eval()
        m_n2.encoder.n2_gate_on = False
        m_full = _build_arm_model("B1_full", seed=42).eval()
        m_full.load_state_dict(m_n2.state_dict(), strict=True)
        past, _, avail, agent, _ = _synth_scene(n, 2)
        with torch.no_grad():
            y1, l1, _ = m_n2(past, avail, agent, p_cur=1.0)
            y2, l2, _ = m_full(past, avail, agent, p_cur=1.0)
        diff = float(max((y1 - y2).abs().max().item(), (l1 - l2).abs().max().item()))
        mc2_res[f"n{n}"] = {"max_abs_diff": diff, "pass": diff < 1e-5}
    mc2_pass = all(v["pass"] for v in mc2_res.values())

    # MC3: analytic gradient check
    model = _build_arm_model("N2_0", seed=42).train()
    past, _, avail, agent, target = _synth_scene(30, 3)
    _, _, aux = model(past, avail, agent, p_cur=1.0)
    s_nb = aux["s_nb"]
    s_nb.retain_grad()
    lp = price_loss(aux["q_prob"], avail, target)
    lp.backward()
    q = aux["q_prob"].detach()
    tf = (avail & target.unsqueeze(-1)).float()
    den = tf.sum().clamp(min=1.0)
    pav = aux["pool_avail"]
    analytic = q * (1.0 - q) / model.encoder.cfg.tau_s * tf.unsqueeze(2) / den * pav.float()
    rel_err = float((s_nb.grad - analytic).abs().max().item() / analytic.abs().max().clamp(min=1e-12).item())
    # Note: d(+L_price)/d(s_nb) >= 0 so descent update (-lr * grad) <= 0 on target available slots.
    grad_nonneg = bool((s_nb.grad[(pav & tf.bool().unsqueeze(2))] >= 0.0).all().item())
    descent_nonpos = bool(((-s_nb.grad)[(pav & tf.bool().unsqueeze(2))] <= 0.0).all().item())
    mc3_pass = (rel_err < 1e-5) and grad_nonneg and descent_nonpos

    # MC4: zero admitted neighbors -> beta_nb == 0 & finite
    model = _build_arm_model("N2_0", seed=42).eval()
    past, _, avail, agent, _ = _synth_scene(30, 4)
    with torch.no_grad():
        orig = model.encoder._select_gate

        def all_reject(s_nb_in, s_self_in, pool_avail_in, avail_mask_in, p_cur):
            m_i, g_i, ps_i, q_i = orig(s_nb_in, s_self_in, pool_avail_in, avail_mask_in, p_cur)
            return torch.zeros_like(m_i), torch.zeros_like(g_i), torch.ones_like(ps_i), q_i

        model.encoder._select_gate = all_reject
        y0, l0, aux0 = model(past, avail, agent, p_cur=1.0)
        model.encoder._select_gate = orig
    beta_max = float(aux0["beta_nb"].abs().max().item())
    finite_ok = bool(torch.isfinite(y0).all().item() and torch.isfinite(l0).all().item())
    mc4_pass = (beta_max == 0.0) and finite_ok

    # MC5: identical parameter counts across all 4 arms
    param_counts = {}
    for arm in MAIN_ARMS:
        mod = _build_arm_model(arm, lam_star=0.01, seed=42)
        param_counts[arm] = {
            "total": int(sum(p.numel() for p in mod.parameters())),
            "trainable": int(sum(p.numel() for p in mod.parameters() if p.requires_grad)),
        }
    tot_set = {v["total"] for v in param_counts.values()}
    trn_set = {v["trainable"] for v in param_counts.values()}
    mc5_pass = (len(tot_set) == 1) and (len(trn_set) == 1)

    # MC-R5 short synthetic sanity check (verify optimizer pushes K down at lam=0.1)
    r5 = {}
    for lam in (0.0, 0.1):
        mod = _build_arm_model("N2_0", seed=7).train()
        opt = torch.optim.Adam(mod.parameters(), lr=1e-3)
        fr = []
        for step in range(40):
            p_s, f_s, av_s, ag_s, tg_s = _synth_scene(30, 100 + step % 6)
            y_s, lg_s, aux_s = mod(p_s, av_s, ag_s, p_cur=1.0)
            lt, _ = trajectory_loss(y_s, lg_s, f_s, tg_s)
            loss_s = lt + lam * price_loss(aux_s["q_prob"], av_s, tg_s)
            opt.zero_grad()
            loss_s.backward()
            opt.step()
            tf_s = av_s & tg_s.unsqueeze(-1)
            k_s = (aux_s["m_nb"].sum(dim=2).float() * tf_s).sum() / tf_s.sum()
            fr.append(float(k_s.item()))
        r5[str(lam)] = [sum(fr[:5]) / 5.0, sum(fr[-5:]) / 5.0]

    # MC8: Phase 46 synthetic unit check for D1/D2
    mc8_res = verify_mc5()
    mc8_pass = bool(mc8_res["pass"])

    return {
        "MC1": {"details": mc1_res, "pass": mc1_pass},
        "MC2": {"details": mc2_res, "pass": mc2_pass},
        "MC3": {
            "rel_err": rel_err,
            "grad_nonneg_on_targets": grad_nonneg,
            "descent_step_nonpos_on_targets": descent_nonpos,
            "price_value": float(lp.item()),
            "pass": mc3_pass,
        },
        "MC4": {"beta_nb_abs_max": beta_max, "outputs_finite": finite_ok, "pass": mc4_pass},
        "MC5": {"param_counts": param_counts, "pass": mc5_pass},
        "MC8": {"details": mc8_res, "pass": mc8_pass},
        "synthetic_price_direction_r5": r5,
        "all_local_mcs_pass": bool(mc1_pass and mc2_pass and mc3_pass and mc4_pass and mc5_pass and mc8_pass),
    }


def run_stage0() -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_ds = UntruncatedETHUCYDataset(DATA_ROOT, fold="univ", split="test")
    per_seed = []

    for seed in (42, 43, 44):
        ckpt_p = P43_RUNS / f"S_U_M1_v22s_fixanc_M16_s{seed}" / "ckpt_latest.pt"
        assert ckpt_p.is_file(), f"Missing ckpt: {ckpt_p}"
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)

        # Evaluate Phase 43 A0 baseline (M1, p=0.90) vs zero-training N2 inference rule (s_nb > s_ii)
        m_a0 = _build_arm_model("B0_A0", seed=seed, device=device).eval()
        m_a0.load_state_dict(ckpt["ema"], strict=True)
        _, _, sum_a0 = evaluate_anc_sup(m_a0, test_ds, device=device, batch_size=32)
        _, mech_a0 = evaluate_n2_mech(m_a0, test_ds, device=device, batch_size=32, compute_scene_defs=True)

        m_n2 = _build_arm_model("N2_0", seed=seed, device=device).eval()
        m_n2.load_state_dict(ckpt["ema"], strict=True)
        _, _, sum_n2 = evaluate_anc_sup(m_n2, test_ds, device=device, batch_size=32)
        _, mech_n2 = evaluate_n2_mech(m_n2, test_ds, device=device, batch_size=32, compute_scene_defs=True)

        per_seed.append(
            {
                "seed": seed,
                "A0_orig": {
                    "minFDE": sum_a0["minFDE"],
                    "minADE": sum_a0["minADE"],
                    "mean_k_star": sum_a0["mean_k_star"],
                    "nonsolo_zero_nb_rate": sum_a0["nonsolo_zero_nb_rate"],
                    "K_nonstat": mech_a0["K_nonstat"],
                    "pool_av_nonstat": mech_a0["pool_av_nonstat"],
                    "Z_nonstat": mech_a0["Z_nonstat"],
                    "Z_hy": mech_a0["Z_hy"],
                    "Z_hn": mech_a0["Z_hn"],
                    "delta_Z": mech_a0["delta_Z"],
                    "S_D1_hy": mech_a0["scene_defs"]["S_D1_hy"],
                    "S_D3_hy": mech_a0["scene_defs"]["S_D3_hy"],
                    "delta_S_hy": mech_a0["scene_defs"]["delta_S_hy"],
                },
                "A0_with_N2_rule": {
                    "minFDE": sum_n2["minFDE"],
                    "minADE": sum_n2["minADE"],
                    "mean_k_star": sum_n2["mean_k_star"],
                    "nonsolo_zero_nb_rate": sum_n2["nonsolo_zero_nb_rate"],
                    "K_nonstat": mech_n2["K_nonstat"],
                    "pool_av_nonstat": mech_n2["pool_av_nonstat"],
                    "Z_nonstat": mech_n2["Z_nonstat"],
                    "Z_hy": mech_n2["Z_hy"],
                    "Z_hn": mech_n2["Z_hn"],
                    "delta_Z": mech_n2["delta_Z"],
                    "delta_mean_nonstat": mech_n2["delta_mean_nonstat"],
                    "delta_pos_frac_nonstat": mech_n2["delta_pos_frac_nonstat"],
                    "S_D1_hy": mech_n2["scene_defs"]["S_D1_hy"],
                    "S_D3_hy": mech_n2["scene_defs"]["S_D3_hy"],
                    "delta_S_hy": mech_n2["scene_defs"]["delta_S_hy"],
                },
            }
        )

    def _mean_block(key: str) -> dict:
        keys = [k for k in per_seed[0][key].keys() if per_seed[0][key][k] is not None]
        return {k: float(np.mean([r[key][k] for r in per_seed])) for k in keys}

    return {
        "device": device,
        "dataset": "univ_test",
        "checkpoints": "EXP_ANC_SUP_20261205 S_U_M1_v22s_fixanc_M16_s42..44",
        "per_seed": per_seed,
        "mean_A0_orig": _mean_block("A0_orig"),
        "mean_A0_with_N2_rule": _mean_block("A0_with_N2_rule"),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    mcs = run_mcs()
    (OUT_DIR / "LOCAL_MC1_MC5_MC8.json").write_text(json.dumps(mcs, indent=2) + "\n", encoding="utf-8")
    print("LOCAL_MCS:", json.dumps({k: v.get("pass") if isinstance(v, dict) else v for k, v in mcs.items()}), flush=True)
    assert mcs["all_local_mcs_pass"], "Pre-flight local MCs failed!"

    st0 = run_stage0()
    st0["elapsed_sec"] = float(time.perf_counter() - t0)
    (OUT_DIR / "STAGE0_PROBE.json").write_text(json.dumps(st0, indent=2) + "\n", encoding="utf-8")
    print("STAGE0_MEAN_A0_ORIG:", json.dumps(st0["mean_A0_orig"], indent=2), flush=True)
    print("STAGE0_MEAN_A0_N2_RULE:", json.dumps(st0["mean_A0_with_N2_rule"], indent=2), flush=True)


if __name__ == "__main__":
    main()

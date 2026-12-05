"""Local RTX 5070 preflight checks (SE(2), grad isolation, MC2/MC3, mini E2E) for EXP-ANC-SUP."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source"
sys.path.insert(0, str(SRC))

from arms_anc_sup import ARM_SPECS_ANC_SUP  # noqa: E402
from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402
from losses_anc_sup import anchor_align_loss, compute_total_loss, gt_encounter_anchor_loss  # noqa: E402
from train_eval_anc_sup import augment_scene_se2, build_model_and_spec  # noqa: E402

DATA_ROOT = Path("datasets/eth_ucy/labels")


def test_se2_and_masking(device: str) -> None:
    model, spec = build_model_and_spec("M1_v22s_gtanc_p09", device=device, seed=42)
    model.eval()
    torch.manual_seed(123)
    b, n, t_obs, t_fut = 2, 10, 8, 12
    past = torch.randn(b, n, t_obs, 2, device=device) * 2.0
    future = past[:, :, -1:, :] + torch.randn(b, n, t_fut, 2, device=device) * 0.5
    avail = torch.ones((b, n, t_obs), dtype=torch.bool, device=device)
    agent_mask = torch.ones((b, n), dtype=torch.bool, device=device)
    target_mask = torch.ones((b, n), dtype=torch.bool, device=device)
    target_mask[:, -2:] = False  # last 2 agents have no future labels

    # Make sure agent 0 encounters agent 1 tightly, and agent 0 also comes close to non-target agent -1
    future[:, 1] = future[:, 0] + 0.05
    future[:, -1] = future[:, 0] + 0.01

    _, _, aux1 = model(past, avail, agent_mask, p_cur=0.9)
    l1 = gt_encounter_anchor_loss(model.encoder, aux1, future, target_mask, r_lab=1.0)

    # Modify non-target future positions drastically -> loss MUST remain identical
    future_mod = future.clone()
    future_mod[:, -2:] += 50.0
    l1_mod = gt_encounter_anchor_loss(model.encoder, aux1, future_mod, target_mask, r_lab=1.0)
    mask_diff = float((l1 - l1_mod).abs().item())
    assert mask_diff < 1e-7, f"Non-target leakage detected: {mask_diff}"

    # Zero-positive test -> returns exact 0.0 without NaN
    future_far = future + torch.arange(n, device=device).view(1, n, 1, 1) * 100.0
    l_zero = gt_encounter_anchor_loss(model.encoder, aux1, future_far, target_mask, r_lab=1.0)
    assert float(l_zero.item()) == 0.0 and torch.isfinite(l_zero)

    # SE(2) invariance under random rotation + translation
    theta = torch.tensor(1.2345, device=device)
    c, s = torch.cos(theta), torch.sin(theta)
    rot = torch.tensor([[c, -s], [s, c]], device=device)
    trans = torch.tensor([12.3, -4.5], device=device)
    past_se2 = torch.einsum("ij,bntj->bnti", rot, past) + trans
    fut_se2 = torch.einsum("ij,bntj->bnti", rot, future) + trans
    _, _, aux2 = model(past_se2, avail, agent_mask, p_cur=0.9)
    l2 = gt_encounter_anchor_loss(model.encoder, aux2, fut_se2, target_mask, r_lab=1.0)
    se2_diff = float((l1 - l2).abs().item())
    assert se2_diff < 1e-5, f"SE(2) variance too high: {se2_diff}"

    # Verify x_j matches anchor_align_loss geometry when candidate set equals all valid agents
    p_ref = aux1["p_ref"]
    dp = p_ref.unsqueeze(1) - p_ref.unsqueeze(2)
    x_gt = torch.einsum("bnji,bnmj->bnmi", aux1["R"], dp)
    idx_gather = aux1["pool_idx"]
    b_i, n_i, c_i = idx_gather.shape
    p_j_ref = torch.gather(p_ref, 1, idx_gather.reshape(b_i, n_i * c_i, 1).expand(-1, -1, 2)).reshape(b_i, n_i, c_i, 2)
    x_beta = torch.einsum("bnji,bncj->bnci", aux1["R"], p_j_ref - p_ref.unsqueeze(2))
    x_from_gt = torch.gather(x_gt, 2, idx_gather.unsqueeze(-1).expand(-1, -1, -1, 2))
    xj_diff = float((x_beta - x_from_gt).abs().max().item())
    assert xj_diff < 1e-6, f"x_j geometry mismatch: {xj_diff}"
    print(f"[PASS] Unit 1 SE(2) & masking: se2_diff={se2_diff:.2e} nontarget_diff={mask_diff:.2e} xj_diff={xj_diff:.2e}")


def test_grad_isolation(device: str) -> None:
    model, _ = build_model_and_spec("M1_v22s_gtanc_p09", device=device, seed=42)
    model.train()
    torch.manual_seed(7)
    b, n = 2, 22
    past = torch.randn(b, n, 8, 2, device=device)
    future = past[:, :, -1:, :] + torch.randn(b, n, 12, 2, device=device) * 0.4
    avail = torch.ones((b, n, 8), dtype=torch.bool, device=device)
    agent_mask = torch.ones((b, n), dtype=torch.bool, device=device)
    target_mask = torch.ones((b, n), dtype=torch.bool, device=device)
    _, _, aux = model(past, avail, agent_mask, p_cur=0.9)
    l_anc = gt_encounter_anchor_loss(model.encoder, aux, future, target_mask, r_lab=1.0)
    model.zero_grad(set_to_none=True)
    l_anc.backward()

    offset_grads = []
    leaked = []
    for name, p in model.named_parameters():
        g_norm = 0.0 if p.grad is None else float(p.grad.detach().abs().max().item())
        if "offset_head" in name:
            offset_grads.append((name, g_norm))
        elif g_norm > 0.0:
            leaked.append((name, g_norm))
    assert not leaked, f"Gradient leaked outside offset_head: {leaked}"
    assert all(g > 0.0 for _, g in offset_grads), f"Expected nonzero offset_head grads: {offset_grads}"
    print(f"[PASS] Unit 2 Grad isolation: offset_head={offset_grads}, leaked={leaked}")


def test_mc2_mc3(device: str) -> None:
    arms = ("M1_v22s_fixanc_M16", "M1_v22s_L1_p09", "M1_v22s_gtanc_p09")
    for fold in ("univ", "zara01"):
        ds = UntruncatedETHUCYDataset(DATA_ROOT, fold=fold, split="train", max_scenes=64)
        sampler = SceneBatchSampler(ds.scene_sizes, batch_size=32, seed=42, shuffle=True, bucket_jitter=2)
        sampler.set_epoch(1)
        batch = next(iter(DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)))
        past = batch["past"].to(device)
        future = batch["future"].to(device)
        amask = batch["agent_mask"].to(device)
        avmask = batch["avail_mask"].to(device)
        tmask = batch["target_mask"].to(device)

        params = {}
        trajs = {}
        for arm in arms:
            model, spec = build_model_and_spec(arm, device=device, seed=42)
            model.train()
            rng = torch.Generator(device=device).manual_seed(42 + 17)
            p_aug, f_aug = augment_scene_se2(past, future, rng)
            torch.manual_seed(999)  # align dropout mask across arms on step 0 verification
            Yw, logits, aux = model(p_aug, avmask, amask, p_cur=1.0)
            _, detail = compute_total_loss(
                model, Yw, logits, aux, f_aug, tmask, amask,
                lam_anc=spec["lam_anc"], anc_label=spec["anc_label"], r_lab=spec["r_lab"],
            )
            params[arm] = int(sum(p.numel() for p in model.parameters()))
            trajs[arm] = detail["traj"]
        assert len(set(params.values())) == 1, f"MC2 mismatch on {fold}: {params}"
        max_diff = max(abs(trajs["M1_v22s_gtanc_p09"] - trajs[a]) for a in arms[:2])
        assert max_diff <= 1e-6, f"MC3 mismatch on {fold}: {trajs}"
        print(f"[PASS] Unit 3 MC2 & MC3 [{fold}]: params={list(params.values())[0]} max_traj_diff={max_diff:.2e} trajs={trajs}")


def test_mini_e2e() -> None:
    with tempfile.TemporaryDirectory(prefix="anc_sup_e2e_") as tmp:
        out_dir = Path(tmp) / "out"
        cmd = [
            sys.executable, "-u", str(SRC / "anc_sup_batch.py"),
            "--data", str(DATA_ROOT),
            "--out", str(out_dir),
            "--gpus", "0",
            "--workers-per-gpu", "1",
            "--epochs", "2",
            "--batch-size", "32",
            "--max-train-scenes", "32",
            "--max-val-scenes", "0",
            "--max-test-scenes", "64",
        ]
        subprocess.run(cmd, check=True)
        st = json.loads((out_dir / "STATUS.json").read_bytes())
        summ = json.loads((out_dir / "STUDY_SUMMARY.json").read_bytes())
        assert st["status"] == "COMPLETE" and summ["status"] == "COMPLETE"
        assert summ["MC2_MC3"]["S_U"]["MC2_identical"] is True
        assert summ["MC2_MC3"]["S_Z"]["MC2_identical"] is True
        # Note max_abs_diff with dropout varies slightly only if batch order or dropout RNG shifts; check same-fold MC3 reported
        print(f"[PASS] Unit 4 Mini E2E: verdict_S_U={summ['verdict_S_U']['verdict']} MC3_SU={summ['MC2_MC3']['S_U']['MC3_ep1_step0_traj']['42']['max_abs_diff']:.2e}")


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"VERIFY_ANC_SUP device={dev}")
    test_se2_and_masking(dev)
    test_grad_isolation(dev)
    test_mc2_mc3(dev)
    test_mini_e2e()
    print("ALL_ANC_SUP_PREFLIGHT_PASSED")


if __name__ == "__main__":
    main()

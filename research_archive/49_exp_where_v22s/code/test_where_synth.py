"""Synthetic rehearsal of EXP-WHERE computations with the repo's Phase 47/48 code.

Usage: python -I test_where_synth.py <repo>/research_archive
Writes WHERE_SYNTH_TESTS.json next to this file.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ARCH = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
for p in (HERE, ARCH / "47_n2_paid_gate_v22s" / "code", ARCH / "48_demo_fair_v22s" / "code"):
    sys.path.insert(0, str(p))  # last inserted (CODE48) wins for encoder_v22s (superset with h_seq)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import where_lib as W  # noqa: E402
from art_decoder import ARTNonARDecoder, TrajectoryV21Model  # noqa: E402
from arms_n2 import build_arm_spec  # noqa: E402
from encoder_n2 import EncoderN2, price_loss  # noqa: E402
from encoder_v22s import EncoderV22Spec  # noqa: E402
from losses_anc_sup import trajectory_loss  # noqa: E402
from losses_v2b import decoder_v2b_loss  # noqa: E402
from arms_demo_fair import ARM_SPECS_DEMO_FAIR  # noqa: E402
from demo_fair_decoder import TrajectoryDemoFairModel  # noqa: E402

torch.set_default_dtype(torch.float32)
RES: dict = {}


def synth(n: int, seed: int, b: int = 2):
    g = torch.Generator().manual_seed(seed)
    start = torch.rand(b, n, 1, 2, generator=g) * 12.0
    vel = (torch.rand(b, n, 1, 2, generator=g) - 0.5) * 1.0
    past = start + vel * torch.arange(8).view(1, 1, 8, 1) + 0.03 * torch.randn(b, n, 8, 2, generator=g)
    turn = 0.05 * torch.randn(b, n, 1, 2, generator=g)
    k = torch.arange(1, 13).view(1, 1, 12, 1).float()
    future = past[:, :, -1:, :] + vel * k + turn * k ** 2
    avail = torch.ones(b, n, 8, dtype=torch.bool)
    agent = torch.ones(b, n, dtype=torch.bool)
    target = torch.ones(b, n, dtype=torch.bool)
    target[:, -4:] = False
    return past, future, avail, agent, target


def n2_model(arm: str, seed: int = 42) -> TrajectoryV21Model:
    torch.manual_seed(seed)
    cfg = copy.deepcopy(build_arm_spec(arm, lam_star=0.003)["cfg"])
    enc = EncoderN2(cfg)
    return TrajectoryV21Model(enc, ARTNonARDecoder(d_model=cfg.d_model, num_modes=20, pred_len=12, dropout=cfg.dropout))


def demo_model(arm: str, seed: int = 42) -> TrajectoryDemoFairModel:
    torch.manual_seed(seed)
    spec = ARM_SPECS_DEMO_FAIR[arm]
    return TrajectoryDemoFairModel(EncoderV22Spec(copy.deepcopy(spec["enc_cfg"])), copy.deepcopy(spec["dec_cfg"]))


def check(name: str, ok: bool, **info):
    RES[name] = {"pass": bool(ok), **info}
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")


# T1/T2 loss equivalences ------------------------------------------------------
m = n2_model("B0_A0").eval()
past, fut, av, ag, tg = synth(20, 1)
Yw, lg, aux = m(past, av, ag, p_cur=0.9)
ref, _ = trajectory_loss(Yw, lg, fut, tg)
mine = W.per_target_loss_anc(Yw, lg, fut, tg).mean()
check("T1_per_target_loss_anc_equals_trajectory_loss", abs(float(ref - mine)) < 1e-6, diff=float(ref - mine))

R_t, p_t = aux["R"][tg], aux["p_ref"][tg]
yl_t, lg_t = aux["Y_local"][tg], lg[tg]
gl_t = torch.einsum("mji,mtj->mti", R_t, fut[tg] - p_t.unsqueeze(1))
reg, sel, smode, tau, clsw = W.E3_ARMS["L_anc"]
v = W.loss_variant(yl_t, lg_t, gl_t, reg=reg, select=sel, soft_weight=W.e3_soft_weight(smode, 7), tau_resp=tau, cls_weight=clsw)
check("T2a_variant_L_anc_equals_phase47_loss", abs(float(v - ref)) < 1e-5, diff=float(v - ref))

dm = demo_model("R_ART").eval()
Yw2, lg2, aux2 = dm(past, av, ag, p_cur=0.9)
diffs = []
for ep in (1, 4, 11, 30):
    sw = W.e3_soft_weight("anneal", ep)
    refv, _ = decoder_v2b_loss(dm, Yw2, lg2, aux2, fut, tg, ag, lam_anc=0.0, w_cls=0.2, w_ts=0.0, w_m=0.0, soft_weight=sw)
    R2, p2 = aux2["R"][tg], aux2["p_ref"][tg]
    gl2 = torch.einsum("mji,mtj->mti", R2, fut[tg] - p2.unsqueeze(1))
    reg, sel, smode, tau, clsw = W.E3_ARMS["L_v2b"]
    vv = W.loss_variant(aux2["Y_local"][tg], lg2[tg], gl2, reg=reg, select=sel, soft_weight=sw, tau_resp=tau, cls_weight=clsw)
    diffs.append(abs(float(vv - refv)))
check("T2b_variant_L_v2b_equals_phase48_loss_epochs_1_4_11_30", max(diffs) < 1e-5, max_diff=max(diffs))

# T3 counterfactual: non-pool agents have exactly zero effect ------------------
m = n2_model("N2_0").eval()
past, fut, av, ag, tg = synth(30, 3)
cf = W.neighbor_counterfactual(m, past, fut, av, ag, tg, p_cur=0.9)
notpool = cf["in_pool"] == 0
check("T3_nonpool_removal_zero_effect", np.abs(cf["dL"][notpool]).max() < 1e-6 and notpool.sum() > 0,
      n_pairs=int(len(cf["dL"])), n_nonpool=int(notpool.sum()), max_abs=float(np.abs(cf["dL"][notpool]).max()),
      n_pool_nonzero=int((np.abs(cf["dL"][~notpool]) > 1e-6).sum()))

# T3b slot-drop counterfactual: non-admitted slots have exactly zero effect; admitted ones generally not
m = n2_model("N2_0").eval()
past, fut, av, ag, tg = synth(30, 3)
sd = W.slot_drop_counterfactual(m, past, fut, av, ag, tg, p_cur=0.9)
na = sd["adm_any"] == 0
check("T3b_slot_drop_nonadmitted_zero", (na.sum() == 0 or np.abs(sd["dL"][na]).max() < 1e-6) and (np.abs(sd["dL"][~na]) > 1e-7).mean() > 0.5,
      n=int(len(sd["dL"])), n_nonadmitted=int(na.sum()), frac_admitted_nonzero=float((np.abs(sd["dL"][~na]) > 1e-7).mean()))
# T3b2: a slot that is never admitted must give exactly zero (force slot 0 closed via the class method)
cls = type(m.encoder); orig_cls = cls._select_gate
def closed0(self, s_nb, s_self, pool_avail, avail_mask, p_c):
    mm, gam, pis, q = orig_cls(self, s_nb, s_self, pool_avail, avail_mask, p_c)
    keep = torch.ones_like(mm); keep[:, :, 0, :] = False
    return mm & keep, gam * keep.to(gam.dtype), pis, q
cls._select_gate = closed0
try:
    sd0 = W.slot_drop_counterfactual(m, past, fut, av, ag, tg, p_cur=0.9)
finally:
    cls._select_gate = orig_cls
z = sd0["m"] == 0
check("T3b2_never_admitted_slot_exact_zero", z.sum() > 0 and (sd0["adm_any"][z] == 0).all() and np.abs(sd0["dL"][z]).max() == 0.0,
      n_slot0=int(z.sum()))
# T3c: slot-drop of slot m for one target equals dropping it for all targets (independence across targets)
m.eval()
with torch.no_grad():
    enc = m.encoder; orig = enc._select_gate
    def only_target0_slot0(s_nb, s_self, pool_avail, avail_mask, p_c):
        mm, gam, pis, q = orig(s_nb, s_self, pool_avail, avail_mask, p_c)
        keep = torch.ones_like(mm); keep[0, 0, 0, :] = False
        return mm & keep, gam * keep.to(gam.dtype), pis, q
    enc._select_gate = only_target0_slot0
    Yw1, lg1, _ = m(past, av, ag, p_cur=0.9)
    del enc._select_gate
    Yb, lgb, _ = m(past, av, ag, p_cur=0.9)
    L1 = W.per_target_loss_anc(Yw1, lg1, fut, tg); Lb = W.per_target_loss_anc(Yb, lgb, fut, tg)
row = (sd["b"] == 0) & (sd["i"] == 0) & (sd["m"] == 0)
others_unchanged = float((Yw1[:, 1:] - Yb[:, 1:]).abs().max()) < 1e-6 and float((Yw1[1] - Yb[1]).abs().max()) < 1e-6
check("T3c_slot_drop_independent_across_targets", others_unchanged and abs(float(L1[0] - Lb[0]) - float(sd["dL"][row][0])) < 1e-5)

# T4 slot gradients: price part equals autograd of price_loss; traj part finite, only on pool_avail -----
m = n2_model("N2_0").eval()
sg = W.slot_gradients(m, past, fut, av, ag, tg, p_cur=0.9, lam=0.003, tau=1.0)
m.zero_grad()
with torch.enable_grad():
    _, _, auxp = m(past, av, ag, p_cur=0.9)
    s = auxp["s_nb"]
    s.retain_grad()
    (0.003 * price_loss(auxp["q_prob"], av, tg)).backward()
sel = auxp["pool_valid"] & tg.unsqueeze(-1)
Pauto = s.grad.sum(-1)[sel].numpy()
check("T4a_price_gradient_matches_autograd", np.allclose(sg["P"], Pauto, rtol=1e-5, atol=1e-12),
      max_rel=float(np.max(np.abs(sg["P"] - Pauto)) / max(np.abs(Pauto).max(), 1e-12)))
check("T4b_traj_gradient_finite_nonzero", np.isfinite(sg["G"]).all() and np.abs(sg["G"]).max() > 0,
      n_slots=int(len(sg["G"])), median_abs_G=float(np.median(np.abs(sg["G"]))),
      median_abs_P=float(np.median(np.abs(sg["P"]))))

# T5 token cap ------------------------------------------------------------------
dm = demo_model("S_D1").eval()
past, fut, av, ag, tg = synth(30, 5)
with torch.no_grad():
    y0, l0, a0 = dm(past, av, ag, p_cur=0.9)
    with W.cap_social_tokens(dm, 16, "score"):
        y16, l16, _ = dm(past, av, ag, p_cur=0.9)
    with W.cap_social_tokens(dm, 3, "score"):
        y3, l3, a3 = dm(past, av, ag, p_cur=0.9)
    with W.cap_social_tokens(dm, 0, "score"):
        yz, lz, _ = dm(past, av, ag, p_cur=0.9)
    with W.cap_social_tokens(dm, 0, "random", seed=1):
        yz2, lz2, _ = dm(past, av, ag, p_cur=0.9)
    cnt_full = dm.decoder.social_ctx(a0)[2]
check("T5a_cap_ge_pool_identical", float((y0 - y16).abs().max()) < 1e-6, max_diff=float((y0 - y16).abs().max()))
check("T5b_cap0_score_equals_cap0_random", float((yz - yz2).abs().max()) < 1e-6)
check("T5c_cap3_changes_output", float((y0 - y3).abs().max()) > 1e-6, mean_tokens_uncapped=float(cnt_full.mean()))
check("T5d_restored_after_context", dm.decoder.social_ctx.forward.__name__ != "capped")

# T6 oracle add-on --------------------------------------------------------------
past, fut, av, ag, tg = synth(30, 6)
base = n2_model("B0_A0", seed=7).eval()
orc = {md: W.OracleModel(copy.deepcopy(base.encoder), copy.deepcopy(base.decoder), md).eval() for md in ("zero", "cv", "gt")}
with torch.no_grad():
    yb, lb, _ = base(past, av, ag, p_cur=0.9)
    yo, lo, ao = orc["zero"](past, av, ag, p_cur=0.9, future=fut, target_mask=tg)
check("T6a_zero_mode_equals_base_model", float((yb - yo).abs().max()) < 1e-6, max_diff=float((yb - yo).abs().max()))
for md in ("cv", "gt"):
    torch.nn.init.normal_(orc[md].pool.w_out.weight, std=0.1)
    orc[md].pool.load_state_dict(orc["cv"].pool.state_dict())
with torch.no_grad():
    _, _, auxe = base(past, av, ag, p_cur=0.9)
    fz, mz = W.neighbor_future_feats(auxe, fut, tg, "zero")
    fc, mc = W.neighbor_future_feats(auxe, fut, tg, "cv")
    fg, mg = W.neighbor_future_feats(auxe, fut, tg, "gt")
    fut2 = fut + 0.5
    fc2, _ = W.neighbor_future_feats(auxe, fut2, tg, "cv")
    fg2, _ = W.neighbor_future_feats(auxe, fut2, tg, "gt")
    ycv, _, _ = orc["cv"](past, av, ag, p_cur=0.9, future=fut, target_mask=tg)
    ygt, _, _ = orc["gt"](past, av, ag, p_cur=0.9, future=fut, target_mask=tg)
check("T6b_masks_identical_across_modes", bool(torch.equal(mz, mc) and torch.equal(mc, mg)), usable_slots=int(mc.sum()))
check("T6c_cv_feats_do_not_see_future_gt_feats_do", float((fc - fc2).abs().max()) == 0.0 and float((fg - fg2).abs().max()) > 0)
check("T6d_cv_and_gt_outputs_differ", float((ycv - ygt).abs().max()) > 1e-6)
# CV extrapolation sanity: for an exactly constant-velocity neighbour, cv feats == gt feats
past_c = torch.zeros(1, 2, 8, 2); past_c[0, 0, :, 0] = torch.arange(8) * 0.5; past_c[0, 1, :, 0] = 3 + torch.arange(8) * 0.5; past_c[0, 1, :, 1] = 1.0
fut_c = torch.zeros(1, 2, 12, 2); fut_c[0, 0, :, 0] = 3.5 + torch.arange(1, 13) * 0.5; fut_c[0, 1, :, 0] = 6.5 + torch.arange(1, 13) * 0.5; fut_c[0, 1, :, 1] = 1.0
av_c = torch.ones(1, 2, 8, dtype=torch.bool); ag_c = torch.ones(1, 2, dtype=torch.bool)
with torch.no_grad():
    _, _, auxc = base(past_c, av_c, ag_c, p_cur=0.9)
    f1, _ = W.neighbor_future_feats(auxc, fut_c, ag_c, "cv")
    f2, _ = W.neighbor_future_feats(auxc, fut_c, ag_c, "gt")
# own-future leakage: changing target 0's own GT future must not change target 0's prediction in GT mode
past, fut, av, ag, tg = synth(30, 6)
with torch.no_grad():
    ya, _, _ = orc["gt"](past, av, ag, p_cur=0.9, future=fut, target_mask=tg)
    fut_b = fut.clone(); fut_b[:, 0] += 3.0
    yb2, _, _ = orc["gt"](past, av, ag, p_cur=0.9, future=fut_b, target_mask=tg)
check("T6f_no_own_future_leak_in_gt_mode", float((ya[:, 0] - yb2[:, 0]).abs().max()) < 1e-6 and float((ya[:, 1:] - yb2[:, 1:]).abs().max()) > 0)
check("T6e_cv_equals_gt_for_exact_cv_motion", float((f1 - f2).abs().max()) < 1e-5, max_diff=float((f1 - f2).abs().max()))

# T7 self-only encoder: targets invariant to other agents' motion -------------------
SelfEnc = W.make_self_only_encoder(EncoderN2)
torch.manual_seed(3)
cfg = copy.deepcopy(build_arm_spec("B0_A0")["cfg"])
se = SelfEnc(cfg).eval()
past, fut, av, ag, tg = synth(30, 8)
with torch.no_grad():
    E1, _, a1 = se(past, av, ag, p_cur=0.9)
    past2 = past.clone(); past2[:, 1:] += torch.randn_like(past2[:, 1:]) * 0.7
    E2, _, _ = se(past2, av, ag, p_cur=0.9)
check("T7_self_only_invariant_to_others", float((E1[:, 0] - E2[:, 0]).abs().max()) < 1e-6 and not bool(a1["m_nb"].any()),
      max_diff=float((E1[:, 0] - E2[:, 0]).abs().max()))

# T8 strata and collisions on hand-made scenes ------------------------------------------------
p = np.zeros((4, 8, 2)); f = np.zeros((4, 12, 2))
p[0, :, 0] = np.arange(8) * 0.5; f[0, :, 0] = 3.5 + np.arange(1, 13) * 0.5            # walks +x
p[1, :, 0] = 9.0 - np.arange(8) * 0.5; f[1, :, 0] = 5.5 - np.arange(1, 13) * 0.5      # head-on, 2 m ahead at T
p[2, :, 0] = np.arange(8) * 0.5; p[2, :, 1] = -0.8; f[2] = f[0] + np.array([0, -0.8])    # walks beside 0 (group)
p[3, :, 1] = 20 + np.arange(8) * 0.5; f[3, :, 1] = 23.5 + np.arange(1, 13) * 0.5     # far away
st = W.interaction_strata(p, f, np.ones(4, bool), np.ones(4, bool))
check("T8a_strata", bool(st["threat"][0] and st["threat"][1] and not st["threat"][3] and st["group"][0]
                          and st["group"][2] and not st["group"][1] and st["enc_gt"][0] and not st["enc_gt"][3]),
      threat=st["threat"].tolist(), group=st["group"].tolist(), enc=st["enc_gt"].tolist(), d_obs=np.round(st["d_obs"], 2).tolist())
col = W.collisions_top1(f, p[:, -1], np.ones(4, bool))
check("T8b_collisions", bool(col[0.2][0] and col[0.2][1] and not col[0.2][3]), col02=col[0.2].tolist(), col05=col[0.5].tolist())

# T9 subsample -------------------------------------------------------------------
class _DS:  # minimal stand-in with the same .scenes structure
    scenes = [{"n_targets": int(x)} for x in np.random.default_rng(0).integers(1, 40, 2000)]
keep = W.subsample_scenes(_DS, 9874, seed=42)
tot = sum(_DS.scenes[i]["n_targets"] for i in keep)
check("T9_subsample_hits_target", 9874 <= tot < 9874 + 40, total=int(tot), scenes=len(keep))


# T10 E1 drop-in compatibility with Phase 48 loss & eval call; short training smoke test ----------
from losses_v2b import decoder_v2b_loss as _v2b  # noqa: E402
past, fut, av, ag, tg = synth(30, 11)
sm = {}
for arm in ("E1_SELF", "E1_BASE", "E1_CV", "E1_GT"):
    mdl, _ = W.build_e1_model(arm, "cpu", 42)
    sm[arm] = sum(p.numel() for p in mdl.parameters())
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)
    losses = []
    for step in range(25):
        mdl.train()
        mdl.set_batch_future(fut, tg)
        Yw, lg, aux = mdl(past, av, ag, p_cur=0.9, target_mask=tg)
        loss, _ = _v2b(mdl, Yw, lg, aux, fut, tg, ag, lam_anc=0.0, w_cls=0.2, w_ts=0.0, w_m=0.0, soft_weight=0.15)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss))
    pool_grad = sum(float(p.grad.abs().sum()) for p in mdl.pool.parameters() if p.grad is not None)
    sm[arm + "_loss_first_last"] = (round(losses[0], 3), round(losses[-1], 3))
    sm[arm + "_pool_grad"] = pool_grad
    try:
        mdl.eval(); mdl(past, av, ag, p_cur=0.9, target_mask=tg); stale = False
    except ValueError:
        stale = True
    sm[arm + "_refuses_without_future"] = stale
same_params = len({sm[a] for a in ("E1_SELF", "E1_BASE", "E1_CV", "E1_GT")}) == 1
check("T10_e1_dropin_and_training", same_params and all(sm[a + "_loss_first_last"][1] < sm[a + "_loss_first_last"][0] for a in ("E1_BASE", "E1_CV", "E1_GT"))
      and sm["E1_BASE_pool_grad"] == 0.0 and sm["E1_GT_pool_grad"] > 0 and all(sm[a + "_refuses_without_future"] for a in ("E1_BASE", "E1_GT")), **{k: v for k, v in sm.items()})

# T11 E3 loss drop-in equals Phase 48 loss for L_v2b and Phase 47 loss for L_anc ---------------
dm = demo_model("R_ART").eval()
past, fut, av, ag, tg = synth(20, 12)
Yw2, lg2, aux2 = dm(past, av, ag, p_cur=0.9)
ref48, _ = _v2b(dm, Yw2, lg2, aux2, fut, tg, ag, lam_anc=0.0, w_cls=0.2, w_ts=0.0, w_m=0.0, soft_weight=W.e3_soft_weight("anneal", 3))
ref47, _ = trajectory_loss(Yw2, lg2, fut, tg)
# same check through the training-time call path (model called with target_mask -> aux["dec_tgt"])
Yw3, lg3, aux3 = dm(past, av, ag, p_cur=0.9, target_mask=tg)
ref48t, _ = _v2b(dm, Yw3, lg3, aux3, fut, tg, ag, lam_anc=0.0, w_cls=0.2, w_ts=0.0, w_m=0.0, soft_weight=W.e3_soft_weight("anneal", 3))
check("T11_e3_loss_dropin", abs(float(W.e3_loss(lg2, aux2, fut, tg, "L_v2b", 3) - ref48)) < 1e-5
      and abs(float(W.e3_loss(lg2, aux2, fut, tg, "L_anc", 3) - ref47)) < 1e-5
      and abs(float(W.e3_loss(lg3, aux3, fut, tg, "L_v2b", 3) - ref48t)) < 1e-5,
      dec_tgt_path_used=aux3.get("dec_tgt") is not None)

out = HERE / "WHERE_SYNTH_TESTS.json"
out.write_text(json.dumps(RES, indent=2, default=str) + "\n")
print("ALL_PASS" if all(v["pass"] for v in RES.values()) else "SOME_FAIL", out)

"""Unit checks for EXP-SELF-INFO (synthetic tensors, CPU). Usage: python -I test_selfinfo_synth.py <repo>/research_archive"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ARCH = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ARCH / "48_demo_fair_v22s" / "code"), str(ARCH / "49_exp_where_v22s" / "code"), str(HERE)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import selfinfo_lib as S  # noqa: E402
import where_lib as W  # noqa: E402
from losses_v2b import decoder_v2b_loss  # noqa: E402

RES: dict[str, object] = {}


def check(name: str, ok: bool, info=None) -> None:
    RES[name] = {"pass": bool(ok), "info": info}
    print(("PASS " if ok else "FAIL ") + name + ("" if info is None else f"  {info}"), flush=True)


def scene_batch(b=3, n=7, seed=0, slow_frac=0.0):
    g = torch.Generator().manual_seed(seed)
    v = (torch.rand((b, n, 1, 2), generator=g) - 0.5) * 0.8
    a = (torch.rand((b, n, 1, 2), generator=g) - 0.5) * 0.05
    t = torch.arange(20, dtype=torch.float32).view(1, 1, 20, 1)
    start = torch.rand((b, n, 1, 2), generator=g) * 8.0
    traj = start + v * t + 0.5 * a * t * t + 0.01 * torch.randn((b, n, 20, 2), generator=g)
    if slow_frac > 0:
        slow = torch.rand((b, n), generator=g) < slow_frac
        traj[slow] = start[slow] + 0.005 * torch.randn((int(slow.sum()), 20, 2), generator=g)
    P, F = traj[:, :, :8].contiguous(), traj[:, :, 8:].contiguous()
    avail = torch.ones((b, n, 8), dtype=torch.bool)
    agent = torch.ones((b, n), dtype=torch.bool)
    if b > 1:
        agent[0, -2:] = False
    tmask = agent.clone()
    if b > 1:
        tmask[1, 0] = False
    return P, F, avail, agent, tmask


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


# T1 parameter counts
models = {arm: S.build_t1_model(arm, "cpu", 42)[0] for arm in S.T1_ALL}
cnt = {a: nparams(m) for a, m in models.items()}
check("T1_params_k8_equals_E1_120724", cnt["T1_SELF_K8"] == 120724 and cnt["T1_BASE_K8"] == 120724, cnt)
check("T1_params_only_positional_rows_differ",
      all(cnt[a] == 120724 - (8 - S.parse_t1_arm(a)[1]) * 64 for a in S.T1_ALL), cnt)

# T2 K8 == Phase 49 E1 builders (same RNG order -> same initial weights and outputs)
for arm, e1 in (("T1_SELF_K8", "E1_SELF"), ("T1_BASE_K8", "E1_BASE")):
    m1 = S.build_t1_model(arm, "cpu", 43)[0].eval()
    m0 = W.build_e1_model(e1, "cpu", 43)[0].eval()
    sd1, sd0 = m1.inner.state_dict(), m0.state_dict()
    same = sd1.keys() == sd0.keys() and all(torch.equal(sd1[k], sd0[k]) for k in sd0)
    P, F, av, ag, tm = scene_batch(seed=1)
    with torch.no_grad():
        m1.set_batch_future(F, tm)
        y1 = m1(P, av.clone(), ag, target_mask=tm)[0]
        m0.set_batch_future(F, tm)
        y0 = m0(P, av.clone(), ag, target_mask=tm)[0]
    check(f"T2_{arm}_identical_to_{e1}", same and torch.equal(y1, y0), float((y1 - y0).abs().max()))

# T3 truncation invariance (frames older than k cannot influence the output) + positive control
for arm in ("T1_SELF_K2", "T1_BASE_K2", "T1_SELF_K4", "T1_BASE_K8"):
    m = models[arm].eval()
    k = m.k
    P, F, av, ag, tm = scene_batch(seed=2)
    with torch.no_grad():
        m.set_batch_future(F, tm)
        y = m(P, av.clone(), ag, target_mask=tm)[0]
        P2 = P.clone()
        P2[:, :, : 8 - k] += torch.randn_like(P2[:, :, : 8 - k]) if k < 8 else 0.0
        m.set_batch_future(F, tm)
        y2 = m(P2, av.clone(), ag, target_mask=tm)[0]
        P3 = P.clone()
        P3[:, :, 6] += 0.3 * torch.randn_like(P3[:, :, 6])
        m.set_batch_future(F, tm)
        y3 = m(P3, av.clone(), ag, target_mask=tm)[0]
    am = ag
    d_old = float((y2 - y)[am].abs().max())
    d_new = float((y3 - y)[am].abs().max())
    check(f"T3_{arm}_old_frames_invisible_recent_visible", (k == 8 or d_old == 0.0) and d_new > 1e-6,
          {"d_old": d_old, "d_recent": d_new})

# T4 aux padding + in-place mask: caller statistics over the 8-frame mask equal statistics over the k frames seen
m = models["T1_BASE_K2"].eval()
P, F, av, ag, tm = scene_batch(seed=3)
with torch.no_grad():
    av_call = av.clone()
    m.set_batch_future(F, tm)
    _, _, aux = m(P, av_call, ag, target_mask=tm)
    P_k, av_k = m.truncate(P, av)
    m.inner.set_batch_future(F, tm)
    _, _, aux_k = m.inner(P_k, av_k, ag, target_mask=tm)
deg_caller = aux["m_nb"].sum(dim=2).float()[av_call]
deg_direct = aux_k["m_nb"].sum(dim=2).float()[av_k]
ok = (aux["m_nb"].shape[-1] == 8 and aux["pool_avail"].shape[-1] == 8 and not av_call[:, :, :6].any()
      and av_call[:, :, 6:].all() and torch.equal(deg_caller, deg_direct)
      and torch.equal(aux["pi_self"][av_call], aux_k["pi_self"][av_k]))
check("T4_padded_stats_equal_k_frame_stats", ok, {"mean_k_caller": float(deg_caller.mean()), "mean_k_direct": float(deg_direct.mean())})

# T5 the unchanged v2b loss runs on the wrapper output and back-propagates
m = models["T1_SELF_K2"].train()
P, F, av, ag, tm = scene_batch(seed=4)
m.set_batch_future(F, tm)
Yw, lg, aux = m(P, av.clone(), ag, target_mask=tm)
loss, det = decoder_v2b_loss(m, Yw, lg, aux, F, tm, ag, lam_anc=0.0, w_cls=0.2, w_ts=0.0, w_m=0.0, soft_weight=0.15)
loss.backward()
gn = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
check("T5_v2b_loss_finite_and_backprops", bool(torch.isfinite(loss)) and gn > 0, {"loss": float(loss), "grad_l1": gn})

# T6 numpy probe frame == encoder frame (fast windows); slow windows fall back differently by design
P, F, av, ag, tm = scene_batch(b=4, n=9, seed=5, slow_frac=0.2)
enc = models["T1_SELF_K8"].encoder
_, _, R_t, _ = enc.compute_local_frames(P, av)
past = P.reshape(-1, 8, 2).double().numpy()
Rn, fast = S.canonical_frame_np(past)
d = np.abs(Rn - R_t.reshape(-1, 2, 2).double().numpy()).reshape(len(Rn), -1).max(axis=1)
check("T6_probe_frame_equals_model_frame_on_fast_windows", float(d[fast].max()) < 1e-6 and (~fast).sum() > 0,
      {"max_diff_fast": float(d[fast].max()), "n_slow": int((~fast).sum())})

# T7 raw features use only the last k frames; dimensions 5 / 15 / 35
rng = np.random.default_rng(0)
past = np.cumsum(rng.normal(0, 0.3, (50, 8, 2)), axis=1)
Rn, _ = S.canonical_frame_np(past)
ok, dims = True, {}
for k in (2, 4, 8):
    f1 = S.raw_features(past, Rn, k)
    p2 = past.copy()
    p2[:, : 8 - k] += rng.normal(0, 1, p2[:, : 8 - k].shape)
    f2 = S.raw_features(p2, Rn, k)
    dims[k] = f1.shape[1]
    ok &= (k == 8 or np.array_equal(f1, f2))
check("T7_raw_features_local_to_last_k", ok and dims == {2: 5, 4: 15, 8: 35}, dims)

# T8 targets vanish for constant-velocity futures
v = rng.normal(0, 0.4, (40, 1, 2))
traj = rng.normal(0, 5, (40, 1, 2)) + v * np.arange(20).reshape(1, 20, 1)
Rn, _ = S.canonical_frame_np(traj[:, :8])
T = S.probe_targets(traj[:, :8], traj[:, 8:], Rn)
check("T8_targets_zero_for_constant_velocity", max(np.abs(T["end"]).max(), np.abs(T["mid"]).max(), np.abs(T["spd"]).max()) < 1e-9)

# T9 detection power of the probe pipeline on synthetic windows with known structure
n_tr, per = 600, 6
tracks = np.repeat(np.array([f"r|{i}" for i in range(n_tr)]), per)
m_ = len(tracks)
speed = rng.uniform(0.15, 0.6, m_)
acc = rng.normal(0, 0.02, m_)
t = np.arange(8, dtype=np.float64)
xs = speed[:, None] * (t - 7) + 0.5 * acc[:, None] * (t - 7) ** 2
past = np.stack((xs, np.zeros_like(xs)), axis=-1) + rng.normal(0, 0.003, (m_, 8, 2))
Rn, _ = S.canonical_frame_np(past)
F2, F8 = S.raw_features(past, Rn, 2), S.raw_features(past, Rn, 8)
y_acc = np.stack((60.0 * acc + rng.normal(0, 0.15, m_), rng.normal(0, 0.15, m_)), axis=1)   # depends on older frames
y_vel = np.stack((-1.5 * speed + rng.normal(0, 0.15, m_), rng.normal(0, 0.15, m_)), axis=1)  # velocity only
r_acc = S.paired_rel(S.crossfit_se(F8, y_acc, tracks, "mlp"), S.crossfit_se(F2, y_acc, tracks, "mlp"), tracks, B=200)
r_vel = S.paired_rel(S.crossfit_se(F8, y_vel, tracks, "mlp"), S.crossfit_se(F2, y_vel, tracks, "mlp"), tracks, B=200)
E_lossy = np.concatenate((F2, rng.normal(0, 1, (m_, 20))), axis=1)          # an 'encoder' that dropped older frames
E_full = F8 @ rng.normal(0, 1, (35, 40))                                      # an 'encoder' that kept them (linear mix)
inc_lossy = S.paired_rel(S.crossfit_se(np.concatenate((E_lossy, F8), 1), y_acc, tracks, "mlp"),
                         S.crossfit_se(E_lossy, y_acc, tracks, "mlp"), tracks, B=200)
inc_full = S.paired_rel(S.crossfit_se(np.concatenate((E_full, F8), 1), y_acc, tracks, "mlp"),
                        S.crossfit_se(E_full, y_acc, tracks, "mlp"), tracks, B=200)
check("T9a_detects_information_beyond_velocity", r_acc["rel_pct"] >= 20 and r_acc["ci"][0] > 0, r_acc["rel_pct"])
check("T9b_no_false_gain_when_only_velocity_matters", abs(r_vel["rel_pct"]) < S.T2_NULL_CI_PCT, r_vel["rel_pct"])
check("T9c_incremental_test_flags_lossy_encoder", inc_lossy["rel_pct"] >= 20, inc_lossy["rel_pct"])
check("T9d_incremental_test_passes_full_encoder", abs(inc_full["rel_pct"]) < S.T2_INFORMATIVE_REL_PCT, inc_full["rel_pct"])

# T10 bootstrap identity and T11 grouped folds
se = rng.random(m_)
r0 = S.paired_rel(se, se, tracks, B=100)
check("T10_identical_inputs_zero_rel", r0["rel_pct"] == 0.0 and r0["ci"] == [0.0, 0.0])
folds = S.group_folds(tracks)
check("T11_folds_disjoint_by_track", all(len(set(folds[tracks == u])) == 1 for u in np.unique(tracks)[:200])
      and set(np.unique(folds)) == set(range(S.N_OUTER)))

# T12 dump_embeddings on an in-memory dataset: E equals the encoder output, MC-T1a holds
class MemDS:
    def __init__(self, n_scenes=7, seed=7):
        self.scenes = []
        for i in range(n_scenes):
            P, F, av, ag, tm = scene_batch(b=1, n=5 + i % 3, seed=seed + i)
            na = int(ag[0].sum())
            self.scenes.append({"past": P[0, :na].numpy(), "future": F[0, :na].numpy(), "avail_mask": av[0, :na].numpy(),
                                "target_mask": tm[0, :na].numpy(), "ped_ids": np.arange(na), "frame_t0": 10 * i,
                                "recording": "students001", "n_agents": na, "n_targets": int(tm[0, :na].sum())})
        self.scene_sizes = [s["n_agents"] for s in self.scenes]

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, i):
        return self.scenes[i]


ds = MemDS()
ok_all, info = True, {}
for arm in ("T1_SELF_K2", "T1_BASE_K8"):
    m = models[arm].eval()
    arr, chk = S.dump_embeddings(m, ds, "cpu", batch_size=3)
    sc = ds.scenes[0]
    P = torch.from_numpy(sc["past"])[None]
    av = torch.from_numpy(sc["avail_mask"])[None]
    ag = torch.ones((1, P.shape[1]), dtype=torch.bool)
    with torch.no_grad():
        E = m.encoder(*m.truncate(P, av), ag, p_cur=m.encoder.cfg.p_target)[0][0]
    sel = [i for i, k_ in enumerate(arr["keys"]) if k_.startswith("students001|0|")]
    tm0 = np.where(sc["target_mask"])[0]
    same = np.allclose(arr["E"][sel], E.numpy()[tm0], atol=1e-6)
    ok_all &= bool(chk["mc_t1a_pass"] and same and len(set(arr["keys"].tolist())) == len(arr["keys"]))
    info[arm] = {"mc_t1a": chk["mc_t1a_pass"], "E_matches": bool(same), "n": chk["n_windows"]}
check("T12_dump_embeddings_consistent", ok_all, info)

n_pass = sum(v["pass"] for v in RES.values())
print(f"{n_pass}/{len(RES)} passed")
(HERE / "SELFINFO_SYNTH_TESTS.json").write_text(json.dumps(RES, indent=2, default=float) + "\n")
sys.exit(0 if n_pass == len(RES) else 1)

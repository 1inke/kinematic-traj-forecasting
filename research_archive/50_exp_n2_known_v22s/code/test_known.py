"""Unit tests + CPU smoke test for EXP-N2-KNOWN (synthetic label files; numbers in the smoke run are meaningless).

Usage: P47_CODE=<research_archive>/47_n2_paid_gate_v22s/code python -I test_known.py <tmp_dir> [--skip-smoke]
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import known_lib as K  # noqa: E402
from art_decoder import ARTNonARDecoder, TrajectoryV21Model  # noqa: E402
from eth_ucy_untruncated import UntruncatedETHUCYDataset  # noqa: E402

TMP = Path(sys.argv[1]).resolve()
SKIP_SMOKE = "--skip-smoke" in sys.argv
R: dict[str, bool] = {}


def write_rec(path: Path, n_ped: int, n_frames: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    start, vel = rng.uniform(0, 15, (n_ped, 2)), rng.uniform(-0.45, 0.45, (n_ped, 2))
    acc = rng.normal(0, 0.01, (n_ped, 2))
    rows = []
    for t in range(n_frames):
        for pid in range(n_ped):
            xy = start[pid] + vel[pid] * t + 0.5 * acc[pid] * t * t + rng.normal(0, 0.02, 2)
            r = ["0"] * 16
            r[0], r[1], r[13], r[15] = str(t), str(pid), f"{xy[0]:.4f}", f"{xy[1]:.4f}"
            rows.append(" ".join(r))
    path.write_text("\n".join(rows) + "\n")


STEM = {"univ": "students001", "zara02": "crowds_zara02"}
for i, (fold, stem) in enumerate(STEM.items()):
    d = TMP / "labels" / fold
    d.mkdir(parents=True, exist_ok=True)
    write_rec(d / f"{stem}.txt", 14 if fold == "univ" else 8, 40, 10 * i)
    write_rec(d / "other_scene_train.txt", 20, 60, 10 * i + 1)
    write_rec(d / "other_scene_val.txt", 10, 36, 10 * i + 2)

base = UntruncatedETHUCYDataset(TMP / "labels", fold="univ", split="test")
sc = next(s for s in base.scenes if len(K.eligible_hosts(s)) > 0)
h = int(K.eligible_hosts(sc)[0])
past, fut = sc["past"][h], sc["future"][h]
r = K.route(past, fut)

# T1 leader at level 0 walks the host route DELTA steps ahead
L = K.make_leader(past, fut, 0.0, 1, None, jitter=0.0)
R["T1_leader_is_route_ahead"] = bool(np.allclose(L, r[np.arange(8) + K.DELTA], atol=1e-5)
                                      and np.allclose(L[1], past[-1], atol=1e-5) and np.allclose(L[-1], fut[K.DELTA - 1], atol=1e-5))
# T2 rotation preserves distance to r(0) and rotates by the level
L35 = K.make_leader(past, fut, 35.0, -1, None, jitter=0.0)
c = r[7]
ang = lambda v: math.atan2(v[1], v[0])
R["T2_rotation_keeps_distance"] = bool(np.allclose(np.linalg.norm(L35 - c, axis=1), np.linalg.norm(L - c, axis=1), atol=1e-5)
                                        and abs(((ang(L35[-1] - c) - ang(L[-1] - c) + math.pi) % (2 * math.pi) - math.pi) + math.radians(35)) < 1e-4)
# T3 distractor: same last-frame distance as the leader, outside forward cone, clear of host route
rng = np.random.default_rng(0)
donor = next((s, int(K.eligible_hosts(s)[0])) for s in base.scenes[5:] if len(K.eligible_hosts(s)) > 0)
D = K.make_distractor(past, fut, donor[0]["past"][donor[1]], donor[0]["future"][donor[1]], rng, jitter=0.0)
ok3 = D is not None
if ok3:
    loc = (D[-1] - c) @ K.heading_R(past)
    bearing = abs(math.degrees(math.atan2(loc[1], loc[0])))
    ok3 = (abs(np.linalg.norm(D[-1] - c) - K.leader_distance(past, fut)) < 1e-4 and bearing >= K.DIST_CONE_DEG - 1e-6
           and np.linalg.norm(D[:, None] - r[None], axis=-1).min() >= K.CLEAR_M - 1e-6)
R["T3_distractor_geometry"] = bool(ok3)
# T4 injection bookkeeping
inj = K.inject_scene(sc, h, L, D, 0.0, "k")
na = sc["n_agents"]
R["T4_injection_meta"] = bool(inj["n_agents"] == na + 2 and inj["inj_leader"] == na and inj["inj_dist"] == na + 1
                              and not inj["target_mask"][na:].any() and inj["avail_mask"][na:].all()
                              and np.allclose(inj["future"][na:], 0) and inj["inj_host"] == h)
# T5 W2C gate rule and warm-up switch
cfg, _ = K.arm_cfg("W2C_inj")
enc = K.EncoderKnown(cfg)
g = torch.Generator().manual_seed(0)
s_nb, s_self = torch.randn(2, 3, 5, 8, generator=g), torch.randn(2, 3, 8, generator=g)
pav = torch.rand(2, 3, 5, 8, generator=g) > 0.3
avm = torch.ones(2, 3, 8, dtype=torch.bool)
enc.n2_gate_on = True
m, gam, _, _ = enc._select_gate(s_nb, s_self, pav, avm, 1.0)
logits = torch.cat((s_self.unsqueeze(-1), s_nb.permute(0, 1, 3, 2)), -1)
valid = torch.cat((avm.unsqueeze(-1), pav.permute(0, 1, 3, 2)), -1)
pi = torch.softmax(logits.masked_fill(~valid, -1e9), -1)
ref = (pi[..., 1:] >= 1.0 / valid.sum(-1, keepdim=True)).permute(0, 1, 3, 2) & pav
enc.n2_gate_on = False
m_off, _, _, _ = enc._select_gate(s_nb, s_self, pav, avm, 1.0)
R["T5_w2c_rule"] = bool(torch.equal(m, ref) and torch.equal(m_off, pav) and torch.allclose(gam, m.float() * pav.float()))
# T6 a masked (removed) agent has no influence: masked leader == masked leader with zeroed coordinates
torch.manual_seed(0)
model = TrajectoryV21Model(K.EncoderKnown(K.arm_cfg("N2_l1e2")[0]), ARTNonARDecoder(64, 20, 12, 0.1)).eval()
batch = K.collate_injected([inj])
P, av, ag = batch["past"], batch["avail_mask"].clone(), batch["agent_mask"].clone()
ag[0, na], av[0, na] = False, False
P2 = P.clone(); P2[0, na] = 0.0
with torch.no_grad():
    y1, _, _ = model(P, av, ag)
    y2, _, _ = model(P2, av, ag)
R["T6_removal_has_no_leak"] = bool((y1[0, :na] - y2[0, :na]).abs().max() < 1e-5)
# T7 test items deterministic and identical across constructions
d1, d2 = K.InjectedDataset(base, "test"), K.InjectedDataset(base, "test")
R["T7_test_items_deterministic"] = bool(d1.items == d2.items and len(d1) > 0
                                         and all(np.array_equal(d1[i]["past"], d2[i]["past"]) for i in range(min(5, len(d1)))))
# T8 admission extraction on a hand-made aux
aux = {"pool_idx": torch.tensor([[[3, 7, 0]]]), "pool_valid": torch.tensor([[[True, True, False]]]),
       "pool_avail": torch.ones(1, 1, 3, 4, dtype=torch.bool), "m_nb": torch.zeros(1, 1, 3, 4, dtype=torch.bool),
       "s_nb": torch.zeros(1, 1, 3, 4), "s_self": torch.zeros(1, 1, 4), "beta_nb": torch.zeros(1, 1, 3, 4)}
aux["m_nb"][0, 0, 1, :3] = True
sl = K._host_slot(aux, 0, 0, 7)
R["T8_admission_extraction"] = bool(sl == 1 and abs(K._admission(aux, 0, 0, sl)[0] - 0.75) < 1e-6
                                    and K._host_slot(aux, 0, 0, 5) is None)
# T9 train-mode injection rate close to P_INJ_TRAIN and reseeded per epoch
tr = K.InjectedDataset(UntruncatedETHUCYDataset(TMP / "labels", fold="univ", split="train"), "train", seed=1)
hits = [tr[i]["inj_host"] >= 0 for i in range(len(tr))]
tr.set_epoch(2)
hits2 = [tr[i]["inj_host"] >= 0 for i in range(len(tr))]
R["T9_train_injection"] = bool(0.3 < np.mean(hits) < 0.7 and hits != hits2)

if not SKIP_SMOKE:
    env = dict(os.environ, OMP_NUM_THREADS="2")
    runs = TMP / "runs"
    for fold in K.FOLDS:
        for arm in K.ARMS:
            subprocess.run([sys.executable, "-I", str(HERE / "train_eval_known.py"), "--data", str(TMP / "labels"),
                            "--out", str(runs / f"{fold}_{arm}_s42"), "--fold", fold, "--arm", arm, "--seed", "42",
                            "--epochs", "2", "--batch-size", "8", "--device", "cpu"], check=True, env=env,
                           stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "-I", str(HERE / "analyze_known.py"), "--runs", str(runs), "--out",
                    str(TMP / "KNOWN_SUMMARY.json")], check=True, env=env, stdout=subprocess.DEVNULL)
    S = json.loads((TMP / "KNOWN_SUMMARY.json").read_text())
    res = [json.loads((runs / f"{f}_{a}_s42" / "RESULT.json").read_text()) for f in K.FOLDS for a in K.ARMS]
    R["S1_all_runs_pass"] = all(x["status"] == "PASS" for x in res)
    R["S2_params_equal"] = len({x["n_params"] for x in res}) == 1
    R["S3_items_identical_within_fold"] = all(S["mc"]["T_items_identical"].values())
    R["S4_b1_admits_all"] = all(x["inj_test"]["AR_L_0"] in (None, 1.0) for x in res if x["arm"] == "B1_inj")
    R["S5_decision_present"] = S["decision"]["decision"] in (
        "INCONCLUSIVE", "CALIBRATION_FAIL", "INFEASIBLE", "SELECTS_BUT_NOT_BY_BENEFIT", "FEASIBLE",
        "FEASIBLE_P3_UNTESTABLE", "FEASIBLE_NO_PRICE_CONTROL", "SELECTS_AT_OTHER_PRICE_ONLY")
    R["S6_missing_runs_reported"] = len(S["missing_runs"]) == len(K.FOLDS) * len(K.ARMS) * 2

print(json.dumps(R, indent=1))
(TMP / "TEST_RESULTS.json").write_text(json.dumps(R, indent=1))
print("ALL_PASS" if all(R.values()) else "SOME_FAIL")

"""Smoke test for diag_bzsel_groups.py on synthetic runs with planted effects (no data, no model).

    python test_diag_smoke.py            # ~10 s on CPU, prints PASS/FAIL per planted effect

Planted (multiplicative on minFDE):
  * prior arms (C3*, A0_last, A0_phi6_N2): x0.92 where CV helps, x1.10 where CV hurts
  * C1_inc: x1.05 on univ moving, x1.01 elsewhere            -> B3 (component A) on univ moving
  * C3phi_N2: x1.06 vs C3phi on univ static+slow             -> L1 true on univ
  * gate weights: random Dirichlet                           -> gate AUC ~ 0.5
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_bzsel_groups as DG  # noqa: E402


def synth_fold(fold: str, rng: np.random.Generator, n_trk: int = 120, win_per_trk: int = 12):
    recs = ("students001", "students003") if fold == "univ" else (f"{fold}_rec",)
    P, Y, keys, tracks, recordings = [], [], [], [], []
    for t in range(n_trk):
        rec = recs[t % len(recs)]
        speed = rng.choice([0.03, 0.3, 1.2], p=[0.3, 0.3, 0.4])      # m/s -> static / slow / moving
        heading = rng.uniform(0, 2 * np.pi)
        for w in range(win_per_trk):
            v = speed * 0.4 * np.array([np.cos(heading), np.sin(heading)])
            past = np.cumsum(np.tile(v, (8, 1)), 0) + rng.normal(0, 0.01, (8, 2))
            turn = rng.normal(0, 0.6)                                 # future heading change -> CV helps/hurts
            v2 = speed * rng.uniform(0.3, 1.5) * 0.4 * np.array([np.cos(heading + turn), np.sin(heading + turn)])
            fut = past[-1] + np.cumsum(np.tile(v2, (12, 1)), 0)
            P.append(past); Y.append(fut)
            keys.append(f"{rec}|{t * 100 + w}|{t}"); tracks.append(f"{rec}:{t}"); recordings.append(rec)
    return np.array(P), np.array(Y), np.array(keys), np.array(tracks), np.array(recordings)


def main() -> None:
    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp(prefix="bzdiag_smoke_"))
    runs = tmp / "runs"
    tables = {}
    for fold in DG.FOLDS:
        P, Y, keys, tracks, recs = synth_fold(fold, rng)
        tables[fold] = {k: (P[i], Y[i]) for i, k in enumerate(keys)}
        f = DG.window_features(tables[fold], keys)
        sg, cvc = f["group_re"], f["cv_class"]
        base = 0.25 + 0.15 * np.minimum(f["e_cv"], 3.0)
        M = len(keys)
        for arm in DG.ARMS:
            mult = np.ones(M)
            if arm.startswith("C3") or arm in ("A0_last", "A0_phi6_N2"):
                mult = np.where(cvc == 1, 0.92, np.where(cvc == -1, 1.10, 1.0))
            if arm == "C1_inc":
                mult = np.where((fold == "univ") & (sg == 2), 1.05, 1.01)
            if arm == "C3phi_N2":
                mult = mult * np.where((fold == "univ") & np.isin(sg, (0, 1)), 1.06, 1.0)
            for seed in DG.SEEDS:
                e = base * mult * (1 + 0.005 * rng.standard_normal()) * (1 + 0.02 * rng.standard_normal(M))
                out = {"window_keys": keys, "tracks": tracks, "recordings": recs, "speed_group": sg,
                       "hard": rng.random(M) < 0.3, "fast": f["speed"] > 1.3, "crowded": rng.random(M) < 0.4,
                       "minFDE": e, "minADE": 0.5 * e, "early_ADE": 0.2 * e, "mid_ADE": 0.45 * e, "late_ADE": 0.8 * e,
                       "J_cov": (e < 0.4).astype(float), "endpoint_spread_m": np.full(M, 0.5), "jerk_p95": np.ones(M)}
                if arm in DG.GATE_ARMS:
                    out["gate_w"] = rng.dirichlet(np.ones(5), size=M).astype(np.float32)
                d = runs / f"{fold}_{arm}_s{seed}"
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / "METRICS.npz", **out)
                (d / "RESULT.json").write_text(json.dumps({"status": "PASS", "test_summary": {"minFDE": float(e.mean())}}))
    res = DG.run(runs, tmp, tmp / "out", tmp, None, reconstruct_fn=lambda fo: tables[fo])
    fl, mc = res["flags"], res["mc"]
    checks = {
        "MC2/MC3 pass": mc["MC2_pass"] and mc["MC3_pass"],
        "L1 univ true": fl["L1_noise_penalty_low_speed"]["univ"]["L1"],
        "B4 univ moving est+": fl["univ_moving_B4"]["B4_prior_bz_v"] == "est+",
        "P3 flip": fl["P3_flip"],
        "gate AUC ~0.5": all(abs(v["auc_gate_C3phi_N2"] - 0.5) < 0.1 for v in fl["D_selectability"].values()
                             if v["auc_gate_C3phi_N2"] == v["auc_gate_C3phi_N2"]),
        "fast concentrates compA": "fast" in fl["E_univ_compA"]["concentrated_in"],
    }
    for k, v in checks.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    print("ALL_PASS" if all(checks.values()) else "SOME_FAIL", tmp)


if __name__ == "__main__":
    main()

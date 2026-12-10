"""EXP-BZ-PHYS Stage 0 (zero-training): optimistic ceiling of physics hypothesis modes on Phase 55 runs.

For every test window w, seed s and base arm a:
    ceiling_FDE[a, S](s, w) = min( minFDE_a(s, w), FDE_p(w) for p in S )
    ceiling_ADE[a, S](s, w) = min( minADE_a(s, w), ADE_p(w) for p in S )
S in {zero}, {last}, P2 = {zero, last}, P3 = {zero, last, mean4}. Physics errors use the clean past/future
rebuilt with the training loader (diag_bzsel_groups.reconstruct_windows).

This is an UPPER bound for "replace 2 learned modes by physics modes": it adds the physics modes to all 20
learned modes (METRICS.npz has no per-mode outputs, so dropping 2 learned modes cannot be simulated).
It is a go/no-go gate for Stage T, not evidence that physics modes help.

    python o9pre_ceiling.py --runs <phase55 runs> --data <eth_ucy_raw_labels.zip | dir> --out <dir> \
        [--code48 <48_demo_fair_v22s/code>] [--code56 <56_exp_bzdiag_v22s/code>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
PRIMARY = ("hotel", "univ", "zara01", "zara02")
BASES = ("C1_inc", "A0", "A0_N2", "C3phi6_inc_N2", "C3phi6_N3")
DECISION_BASES = ("C1_inc", "A0")          # the bases of the Stage T physics arms
SETS = {"zero": ("zero",), "last": ("last",), "P2": ("zero", "last"), "P3": ("zero", "last", "mean4")}
GO_MACRO4_PCT = 2.0                        # GO: P2 ceiling macro4 gain >= 2.0 % for a decision base ...
GO_FOLD_PCT, GO_MIN_FOLDS = 0.5, 3         # ... and >= +0.5 % in >= 3 of the 4 primary folds
STOP_MACRO4_PCT = 1.0                      # STOP: P2 ceiling macro4 gain < 1.0 % for both decision bases
GROUPS = {"static": (0,), "slow": (1,), "moving": (2,), "low": (0, 1), "all": (0, 1, 2)}


def physics_errors(table: dict, keys: np.ndarray) -> dict:
    P = np.stack([table[k][0] for k in keys]).astype(np.float64)        # [M,8,2]
    Y = np.stack([table[k][1] for k in keys]).astype(np.float64)        # [M,12,2]
    t = np.arange(1, 13, dtype=np.float64)[None, :, None]
    vel = {"zero": np.zeros_like(P[:, -1]), "last": P[:, 7] - P[:, 6], "mean4": (P[:, 7] - P[:, 3]) / 4.0}
    out = {}
    for name, v in vel.items():
        traj = P[:, -1][:, None] + t * v[:, None]
        d = np.linalg.norm(traj - Y, axis=-1)
        out[name] = {"fde": d[:, -1], "ade": d.mean(1)}
    return out


def run(runs: Path, data_root: Path, out: Path, code48: Path, code56: Path, reconstruct_fn=None, load_fn=None) -> dict:
    sys.path.insert(0, str(code56))
    import diag_bzsel_groups as DG                                       # load_fold, reconstruct_windows, gain_stats
    reconstruct_fn = reconstruct_fn or (lambda f: DG.reconstruct_windows(data_root, f, code48))
    load_fn = load_fn or (lambda f: DG.load_fold(runs, f))
    out.mkdir(parents=True, exist_ok=True)
    res = {"per_fold": {}, "constants": {"GO_MACRO4_PCT": GO_MACRO4_PCT, "GO_FOLD_PCT": GO_FOLD_PCT,
                                         "GO_MIN_FOLDS": GO_MIN_FOLDS, "STOP_MACRO4_PCT": STOP_MACRO4_PCT}}
    rows = []
    for fold in FOLDS:
        fd = load_fn(fold)
        ph = physics_errors(reconstruct_fn(fold), fd["window_keys"])
        sg = fd["speed_group"]
        res["per_fold"][fold] = {}
        for a in BASES:
            Ef, Ea = fd["E"][a]["minFDE"], fd["E"][a]["minADE"]           # [S, M]
            base_f = float(Ef.mean())
            res["per_fold"][fold][a] = {"base_minFDE": base_f}
            for sname, names in SETS.items():
                pf = np.min(np.stack([ph[n]["fde"] for n in names]), 0)
                pa = np.min(np.stack([ph[n]["ade"] for n in names]), 0)
                cf, ca = np.minimum(Ef, pf[None]), np.minimum(Ea, pa[None])
                seed_gain = (Ef.mean(1) - cf.mean(1)) / Ef.mean(1) * 100           # per seed
                entry = {"ceil_minFDE": float(cf.mean()), "gain_pct": float((base_f - cf.mean()) / base_f * 100),
                         "gain_seed_sd": float(seed_gain.std(ddof=1)),
                         "ceil_minADE": float(ca.mean()), "gain_ade_pct": float((Ea.mean() - ca.mean()) / Ea.mean() * 100),
                         "phys_better_frac": float((pf[None] < Ef).mean())}
                res["per_fold"][fold][a][sname] = entry
                for gname, gids in GROUPS.items():
                    m = np.isin(sg, gids)
                    if not m.any():
                        continue
                    b = Ef[:, m].mean()
                    rows.append({"fold": fold, "base": a, "set": sname, "group": gname, "n_win": int(m.sum()),
                                 "base_minFDE": float(b), "ceil_minFDE": float(cf[:, m].mean()),
                                 "gain_pct": float((b - cf[:, m].mean()) / b * 100),
                                 "phys_better_frac": float((pf[None, m] < Ef[:, m]).mean())})
        print(f"[stage0] {fold} done", flush=True)

    macro = {}
    for a in BASES:
        macro[a] = {}
        for sname in SETS:
            g4 = [res["per_fold"][f][a][sname]["gain_pct"] for f in PRIMARY]
            b5 = np.mean([res["per_fold"][f][a]["base_minFDE"] for f in FOLDS])
            c5 = np.mean([res["per_fold"][f][a][sname]["ceil_minFDE"] for f in FOLDS])
            b4 = np.mean([res["per_fold"][f][a]["base_minFDE"] for f in PRIMARY])
            c4 = np.mean([res["per_fold"][f][a][sname]["ceil_minFDE"] for f in PRIMARY])
            macro[a][sname] = {"macro5_gain_pct": float((b5 - c5) / b5 * 100), "macro4_gain_pct": float((b4 - c4) / b4 * 100),
                               "folds_ge_go": int(sum(x >= GO_FOLD_PCT for x in g4)), "fold_gains_primary": g4}
    res["macro"] = macro
    go = any(macro[a]["P2"]["macro4_gain_pct"] >= GO_MACRO4_PCT and macro[a]["P2"]["folds_ge_go"] >= GO_MIN_FOLDS
             for a in DECISION_BASES)
    stop = all(macro[a]["P2"]["macro4_gain_pct"] < STOP_MACRO4_PCT for a in DECISION_BASES)
    res["decision"] = "GO" if go else ("STOP" if stop else "REDUCED")

    keys = list(rows[0].keys())
    with (out / "STAGE0_groups.csv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    (out / "STAGE0_SUMMARY.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("[stage0] P2 macro4 ceiling gains:", {a: round(macro[a]["P2"]["macro4_gain_pct"], 2) for a in BASES})
    print(f"STAGE0_DECISION={res['decision']}  written to {out}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    here = Path(__file__).resolve()
    ap.add_argument("--code48", default=str(here.parents[2] / "48_demo_fair_v22s" / "code"))
    ap.add_argument("--code56", default=str(here.parents[2] / "56_exp_bzdiag_v22s" / "code"))
    a = ap.parse_args()
    data = Path(a.data)
    if data.suffix == ".zip":
        with tempfile.TemporaryDirectory(prefix="o9pre_") as tmp:
            with zipfile.ZipFile(data) as zf:
                zf.extractall(tmp)
            run(Path(a.runs), Path(tmp), Path(a.out), Path(a.code48), Path(a.code56))
    else:
        run(Path(a.runs), data, Path(a.out), Path(a.code48), Path(a.code56))


if __name__ == "__main__":
    main()

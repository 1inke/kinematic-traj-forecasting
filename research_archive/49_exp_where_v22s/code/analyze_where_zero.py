"""Summarise EXP-WHERE zero-training outputs (E4, E5, E2a, MC0) into WHERE_ZERO_SUMMARY.json.

Usage: python -I analyze_where_zero.py <out_dir>
All CIs: 2000 cluster-bootstrap draws over tracks (recording|ped_id), seed 20261207, after averaging seeds per window.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from where_lib import auroc, spearman  # noqa: E402

SEEDS = (42, 43, 44)
B = 2000
RNG_SEED = 20261207
USEFUL_M, HARM_M = 0.01, -0.01


def cluster_boot_rel(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, recs: np.ndarray | None = None) -> dict:
    """Relative change of mean(a) vs mean(b): (mean a - mean b) / mean b * 100, cluster bootstrap CI,
    top-10-track share of |a-b| and leave-one-recording-out point estimates."""
    uc, inv = np.unique(clusters, return_inverse=True)
    sa, sb, cnt = np.bincount(inv, a), np.bincount(inv, b), np.bincount(inv)
    rng = np.random.default_rng(RNG_SEED)
    draws = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc))
        draws.append(((w * sa).sum() - (w * sb).sum()) / max((w * sb).sum(), 1e-12) * 100)
    pt = (a.sum() - b.sum()) / max(b.sum(), 1e-12) * 100
    lo, hi = np.percentile(draws, [2.5, 97.5])
    d_tr = np.abs(sa - sb)
    top10 = float(np.sort(d_tr)[::-1][:10].sum() / d_tr.sum()) if d_tr.sum() > 0 else None
    loro = {}
    if recs is not None:
        for r in np.unique(recs):
            k = recs != r
            if k.sum() >= 50:
                loro[str(r)] = float((a[k].sum() - b[k].sum()) / max(b[k].sum(), 1e-12) * 100)
    return {"rel_pct": float(pt), "ci": [float(lo), float(hi)], "abs_diff": float(a.mean() - b.mean()),
            "n_windows": int(len(a)), "n_tracks": int(len(uc)), "top10_track_share_abs": top10, "leave_one_recording_out": loro}


def summarize_e4(out: Path) -> dict:
    res, labels = {}, {}
    for arm in ("N2_0", "B0_A0"):
        for s in SEEDS:
            f = out / f"E4_{arm}_s{s}.npz"
            if not f.is_file():
                continue
            z = np.load(f)
            cf = {k[3:]: z[k] for k in z.files if k.startswith("cf_")}
            sg = {k[3:]: z[k] for k in z.files if k.startswith("sg_")}
            key_cf = {(int(a), int(b), int(c)): n for n, (a, b, c) in enumerate(zip(cf["scene"], cf["i"], cf["m"]))}
            idx = [(n, key_cf.get((int(a), int(b), int(c)))) for n, (a, b, c) in enumerate(zip(sg["scene"], sg["i"], sg["m"]))]
            idx = [(g, c) for g, c in idx if c is not None]
            gi = np.array([g for g, _ in idx]); ci = np.array([c for _, c in idx])
            G, P = sg["G"][gi], sg["P"][gi]
            dL, dF = cf["dL"][ci], cf["dminFDE"][ci]
            tgt = cf["scene"][ci] * 100000 + cf["i"][ci]
            rho_t = [spearman(-G[tgt == t], dL[tgt == t]) for t in np.unique(tgt) if (tgt == t).sum() >= 3]
            rho_t = np.array([r for r in rho_t if np.isfinite(r)])
            useful, harm = dF > USEFUL_M, dF < HARM_M
            # value concentration per target window
            conc, n_use, any_use, any_harm = [], [], [], []
            for t in np.unique(tgt):
                v = dF[tgt == t]
                pos = np.clip(v, 0, None)
                if pos.sum() > 0.005:
                    conc.append(pos.max() / pos.sum())
                n_use.append((v > USEFUL_M).sum()); any_use.append((v > USEFUL_M).any()); any_harm.append((v < HARM_M).any())
            mg, mp = float(np.median(np.abs(G))), float(np.median(np.abs(P)))
            nz = np.abs(dL) > 1e-6
            res[f"{arm}_s{s}"] = {
                "pairs": int(len(G)), "target_windows": int(len(np.unique(tgt))),
                "median_abs_G": mg, "median_abs_P_lam0.003": mp, "P_over_G": mp / max(mg, 1e-30),
                "lam_equal_magnitude": 0.003 * mg / max(mp, 1e-30),
                "rho_within_target_mean": float(rho_t.mean()) if len(rho_t) else None,
                "rho_within_target_frac_pos": float((rho_t > 0).mean()) if len(rho_t) else None,
                "rho_global": spearman(-G, dL),
                "auroc_useful": auroc(-G, useful), "auroc_harmful": auroc(G, harm),
                "sign_agree": float((np.sign(-G[nz]) == np.sign(dL[nz])).mean()) if nz.any() else None,
                "frac_pairs_useful": float(useful.mean()), "frac_pairs_harmful": float(harm.mean()),
                "frac_windows_any_useful": float(np.mean(any_use)), "frac_windows_any_harmful": float(np.mean(any_harm)),
                "mean_useful_per_window": float(np.mean(n_use)),
                "top1_share_median": float(np.median(conc)) if conc else None,
                "top1_share_ge_0p7": float(np.mean(np.array(conc) >= 0.7)) if conc else None,
            }
            labels[(arm, s)] = {(int(a), int(b), int(c)): float(v) for a, b, c, v in zip(cf["scene"], cf["i"], cf["j"], cf["dminFDE"])}
            res[f"{arm}_s{s}"]["frac_pairs_admitted"] = float(cf["adm_any"].mean())
    stab = {}
    for arm in ("N2_0", "B0_A0"):
        for s1, s2 in ((42, 43), (42, 44), (43, 44)):
            if (arm, s1) in labels and (arm, s2) in labels:
                common = sorted(set(labels[(arm, s1)]) & set(labels[(arm, s2)]))
                stab[f"{arm}_{s1}_vs_{s2}"] = {"n": len(common), "spearman": spearman(
                    np.array([labels[(arm, s1)][k] for k in common]), np.array([labels[(arm, s2)][k] for k in common]))}
    return {"per_run": res, "label_stability_dminFDE": stab}


def summarize_e5(out: Path) -> dict:
    f = out / "E5_WINDOWS.npz"
    if not f.is_file():
        return {}
    z = np.load(f, allow_pickle=False)
    keys = z["keys"]
    tracks = np.array([f"{k.split('|')[0]}|{k.split('|')[2]}" for k in keys])  # keys are rec|t0|ped (Phase 48 format)
    recs = np.array([k.split("|")[0] for k in keys])
    d_obs, threat, group, enc = z["strata_d_obs"], z["strata_threat"].astype(bool), z["strata_group"].astype(bool), z["strata_enc_gt"].astype(bool)
    strata = {"all": np.ones(len(keys), bool), "close_lt1m": d_obs < 1.0, "threat": threat, "group": group,
              "enc_gt": enc, "isolated_ge4m_nothreat": (d_obs >= 4.0) & ~threat}
    models = sorted({k.split("__")[0].rsplit("_s", 1)[0] for k in z.files if "__" in k})

    def seed_mean(model, metric):
        arr = [z[f"{model}_s{s}__{metric}"] for s in SEEDS if f"{model}_s{s}__{metric}" in z.files]
        return np.mean(arr, axis=0) if arr else None

    table = {}
    for name, msk in strata.items():
        row = {"share": float(msk.mean()), "n": int(msk.sum()),
               "gt_col02": float(z["strata_gt_col02"][msk].mean()), "gt_col05": float(z["strata_gt_col05"][msk].mean())}
        for mdl in models:
            for met in ("minFDE", "top1_FDE", "col02", "col05"):
                v = seed_mean(mdl, met)
                if v is not None:
                    row[f"{mdl}|{met}"] = float(v[msk].mean())
        table[name] = row
    contrasts = {}
    pairs = [("N2_star", "B1_full"), ("N2_star_I1", "N2_star"), ("B1_full_I1", "B1_full"), ("B0_A0", "B1_full"),
             ("S_D1", "R_ART"), ("S_D0", "R_ART")]
    for a, b in pairs:
        for met in ("minFDE", "top1_FDE", "col02", "col05"):
            va, vb = seed_mean(a, met), seed_mean(b, met)
            if va is None or vb is None:
                continue
            for name, msk in strata.items():
                if msk.sum() >= 50:
                    contrasts[f"{a}_vs_{b}|{met}|{name}"] = cluster_boot_rel(va[msk], vb[msk], tracks[msk], recs[msk])
    return {"strata_table": table, "contrasts_rel_pct_positive_means_first_is_worse": contrasts}


def summarize_e2a(out: Path) -> dict:
    f = out / "E2A_TOKEN_CAP.json"
    if not f.is_file():
        return {}
    d = json.loads(f.read_text())
    res = {}
    for arm in ("S_D0", "S_D1"):
        row = {}
        for suf, name in (("", "minFDE"), ("|top1", "top1_FDE"), ("|tok", "tokens")):
            base = [d[f"{arm}_s{s}|score|None|0{suf}"] for s in SEEDS if d.get(f"{arm}_s{s}|score|None|0{suf}") is not None]
            if not base:
                continue
            b0 = float(np.mean(base))
            row[f"{name}|uncapped"] = b0
            for cap in (12, 9, 6, 3, 0):
                v = [d[f"{arm}_s{s}|score|{cap}|0{suf}"] for s in SEEDS if d.get(f"{arm}_s{s}|score|{cap}|0{suf}") is not None]
                if v:
                    row[f"{name}|score_cap{cap}"] = float(np.mean(v))
                    if name != "tokens":
                        row[f"{name}|score_cap{cap}_rel_pct"] = (np.mean(v) - b0) / b0 * 100
            for cap in (6, 3):
                v = [d[k] for k in d if k.startswith(f"{arm}_s") and f"|random|{cap}|" in k and k.endswith(f"|{cap}|" + k.split("|")[3] + suf) and d[k] is not None]
                if v:
                    row[f"{name}|random_cap{cap}"] = float(np.mean(v))
                    if name != "tokens":
                        row[f"{name}|random_cap{cap}_rel_pct"] = (np.mean(v) - b0) / b0 * 100
        if row:
            res[arm] = row
    return res


def main() -> None:
    out = Path(sys.argv[1])
    log = json.loads((out / "WHERE_ZERO_LOG.json").read_text()) if (out / "WHERE_ZERO_LOG.json").is_file() else {}
    summ = {"MC0": log.get("MC0"), "E4": summarize_e4(out), "E5": summarize_e5(out), "E2a": summarize_e2a(out)}
    (out / "WHERE_ZERO_SUMMARY.json").write_text(json.dumps(summ, indent=2, default=float) + "\n")
    print(json.dumps(summ, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()

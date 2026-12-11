"""EXP-P5-DIAG (Phase 60) Stage A: zero-training endpoint diagnostics on Phase 58 F0 (25 runs)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
MAIN4 = ("hotel", "univ", "zara01", "zara02")
SEEDS = (47, 48, 49, 50, 51)
GROUPS = ((0, "static"), (1, "slow"), (2, "moving"))
N_LEARNED = 18
BOOT_B, BOOT_SEED = 2000, 20261211
REQ_KEYS = (
    "minADE", "minFDE", "winner_ade", "winner_fde", "minFDE_learned", "minFDE_phys",
    "speed_group", "endpoint_spread_m", "fde_err_long", "fde_err_lat",
    "early_ADE", "mid_ADE", "late_ADE", "J_cov", "tracks", "recordings",
)
P58_F0_REF = {"eth": 0.6110, "hotel": 0.1790, "univ": 0.4000, "zara01": 0.3268, "zara02": 0.2293}


def cluster_boot_mean(vals: np.ndarray, tracks: np.ndarray, rng: np.random.Generator, B: int = BOOT_B):
    if len(vals) == 0:
        return float("nan"), [float("nan"), float("nan")]
    _, inv = np.unique(tracks, return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    s = np.bincount(inv, weights=vals.astype(np.float64))
    idx = rng.integers(len(n), size=(B, len(n)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(vals.mean()), [float(lo), float(hi)]


def cluster_boot_ratio(num: np.ndarray, den: np.ndarray, tracks: np.ndarray, rng: np.random.Generator, B: int = BOOT_B):
    if len(num) == 0:
        return float("nan"), [float("nan"), float("nan")]
    _, inv = np.unique(tracks, return_inverse=True)
    sn = np.bincount(inv, weights=num.astype(np.float64))
    sd = np.bincount(inv, weights=den.astype(np.float64))
    idx = rng.integers(len(sn), size=(B, len(sn)))
    bs = sn[idx].sum(1) / np.maximum(sd[idx].sum(1), 1e-30)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(num.sum() / max(den.sum(), 1e-30)), [float(lo), float(hi)]


def compute_subset(z: dict[str, np.ndarray], mask: np.ndarray, rng: np.random.Generator) -> dict:
    if mask.sum() == 0:
        return {"windows": 0}
    tr = z["tracks"][mask]
    wa, wf = z["winner_ade"][mask], z["winner_fde"][mask]
    m_dis = (wa != wf).astype(np.float64)
    a1, a1_ci = cluster_boot_mean(m_dis, tr, rng)

    # Learning-mode-only A1 (both winners < 18)
    both_l = (wa < N_LEARNED) & (wf < N_LEARNED)
    a1_l = float((wa[both_l] != wf[both_l]).mean()) if both_l.any() else float("nan")

    a2_fde, a2_fde_ci = cluster_boot_mean((wf >= N_LEARNED).astype(np.float64), tr, rng)
    a2_ade, a2_ade_ci = cluster_boot_mean((wa >= N_LEARNED).astype(np.float64), tr, rng)

    sp = z["endpoint_spread_m"][mask].astype(np.float64)
    a3_mean, a3_ci = cluster_boot_mean(sp, tr, rng)

    el2 = z["fde_err_long"][mask].astype(np.float64) ** 2
    ea2 = z["fde_err_lat"][mask].astype(np.float64) ** 2
    a4, a4_ci = cluster_boot_ratio(el2, el2 + ea2, tr, rng)

    early = z["early_ADE"][mask].astype(np.float64)
    mid = z["mid_ADE"][mask].astype(np.float64)
    late = z["late_ADE"][mask].astype(np.float64)
    a5, a5_ci = cluster_boot_ratio(late, early + mid + late, tr, rng)

    diff_lp = z["minFDE_learned"][mask].astype(np.float64) - z["minFDE"][mask].astype(np.float64)
    a6, a6_ci = cluster_boot_mean(diff_lp, tr, rng)

    return {
        "windows": int(mask.sum()),
        "A1_winner_disagree": {"mean": a1, "ci": a1_ci, "learned_both_disagree": a1_l, "learned_both_frac": float(both_l.mean())},
        "A2_phys_win_fde": {"mean": a2_fde, "ci": a2_fde_ci},
        "A2_phys_win_ade": {"mean": a2_ade, "ci": a2_ade_ci},
        "A3_endpoint_spread_m": {"mean": a3_mean, "ci": a3_ci, "p10": float(np.percentile(sp, 10)), "median": float(np.median(sp))},
        "A4_long_sq_share": {"mean": a4, "ci": a4_ci},
        "A5_late_ade_share": {"mean": a5, "ci": a5_ci},
        "A6_phys_contrib_m": {"mean": a6, "ci": a6_ci},
        "minADE": float(z["minADE"][mask].mean()),
        "minFDE": float(z["minFDE"][mask].mean()),
        "J_cov": float(z["J_cov"][mask].mean()),
    }


def main() -> None:
    runs_dir = Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_BZWHT_20261211\outputs\runs")
    out_dir = Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_P5DIAG_20261211\outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOT_SEED)

    mc_a1_ok = True
    mc_a2_max = 0.0
    mc_a3 = {}
    folds_out = {}

    for f in FOLDS:
        seed_metrics = []
        fde_seeds = []
        # Pool per-window arrays across 5 seeds by averaging scalar quantities, and also keep per-seed means
        per_seed = []
        ref_tracks = ref_sg = ref_rec = None
        acc = {k: [] for k in ("minADE", "minFDE", "minFDE_learned", "endpoint_spread_m", "early_ADE", "mid_ADE", "late_ADE", "J_cov", "dis", "wf_p", "wa_p", "el2", "ea2", "both_l", "dis_l")}
        for s in SEEDS:
            d = runs_dir / f"{f}_F0_s{s}"
            rp, mp = d / "RESULT.json", d / "METRICS.npz"
            if not (rp.is_file() and mp.is_file()):
                mc_a1_ok = False
                continue
            r = json.loads(rp.read_text(encoding="utf-8"))
            with np.load(mp, allow_pickle=False) as zf:
                if any(k not in zf.files for k in REQ_KEYS):
                    mc_a1_ok = False
                z = {k: zf[k] for k in REQ_KEYS}
            diff_a2 = abs(float(z["minFDE"].mean()) - float(r["test_summary"]["minFDE"]))
            mc_a2_max = max(mc_a2_max, diff_a2)
            fde_seeds.append(float(z["minFDE"].mean()))
            if ref_tracks is None:
                ref_tracks, ref_sg, ref_rec = z["tracks"], z["speed_group"].astype(int), z["recordings"]
            wa, wf = z["winner_ade"], z["winner_fde"]
            acc["minADE"].append(z["minADE"].astype(np.float64))
            acc["minFDE"].append(z["minFDE"].astype(np.float64))
            acc["minFDE_learned"].append(z["minFDE_learned"].astype(np.float64))
            acc["endpoint_spread_m"].append(z["endpoint_spread_m"].astype(np.float64))
            acc["early_ADE"].append(z["early_ADE"].astype(np.float64))
            acc["mid_ADE"].append(z["mid_ADE"].astype(np.float64))
            acc["late_ADE"].append(z["late_ADE"].astype(np.float64))
            acc["J_cov"].append(z["J_cov"].astype(np.float64))
            acc["dis"].append((wa != wf).astype(np.float64))
            acc["wf_p"].append((wf >= N_LEARNED).astype(np.float64))
            acc["wa_p"].append((wa >= N_LEARNED).astype(np.float64))
            acc["el2"].append(z["fde_err_long"].astype(np.float64) ** 2)
            acc["ea2"].append(z["fde_err_lat"].astype(np.float64) ** 2)
            bl = (wa < N_LEARNED) & (wf < N_LEARNED)
            acc["both_l"].append(bl.astype(np.float64))
            acc["dis_l"].append((bl & (wa != wf)).astype(np.float64))
            per_seed.append({
                "seed": s,
                "minFDE": float(z["minFDE"].mean()),
                "A1": float((wa != wf).mean()),
                "A2_fde": float((wf >= N_LEARNED).mean()),
                "A3": float(z["endpoint_spread_m"].mean()),
                "A4": float((z["fde_err_long"].astype(np.float64) ** 2).sum() / max(((z["fde_err_long"].astype(np.float64) ** 2) + (z["fde_err_lat"].astype(np.float64) ** 2)).sum(), 1e-30)),
            })

        m_fde = float(np.mean(fde_seeds))
        mc_a3[f] = {"mean": m_fde, "ref": P58_F0_REF[f], "absdiff": abs(m_fde - P58_F0_REF[f]), "pass": abs(m_fde - P58_F0_REF[f]) <= 5e-5}

        # Seed-averaged per-window arrays for cluster bootstrap
        avg = {k: np.mean(v, 0) for k, v in acc.items()}

        def summarize_mask(mask: np.ndarray):
            if mask.sum() == 0:
                return {"windows": 0}
            tr = ref_tracks[mask]
            a1, a1_ci = cluster_boot_mean(avg["dis"][mask], tr, rng)
            a1_l, a1_l_ci = cluster_boot_ratio(avg["dis_l"][mask], avg["both_l"][mask], tr, rng)
            a2_f, a2_f_ci = cluster_boot_mean(avg["wf_p"][mask], tr, rng)
            a2_a, a2_a_ci = cluster_boot_mean(avg["wa_p"][mask], tr, rng)
            sp = avg["endpoint_spread_m"][mask]
            a3, a3_ci = cluster_boot_mean(sp, tr, rng)
            a4, a4_ci = cluster_boot_ratio(avg["el2"][mask], avg["el2"][mask] + avg["ea2"][mask], tr, rng)
            a5, a5_ci = cluster_boot_ratio(avg["late_ADE"][mask], avg["early_ADE"][mask] + avg["mid_ADE"][mask] + avg["late_ADE"][mask], tr, rng)
            a6, a6_ci = cluster_boot_mean(avg["minFDE_learned"][mask] - avg["minFDE"][mask], tr, rng)
            return {
                "windows": int(mask.sum()),
                "A1_disagree": {"mean": a1, "ci": a1_ci},
                "A1_disagree_learned_both": {"mean": a1_l, "ci": a1_l_ci},
                "A2_phys_fde": {"mean": a2_f, "ci": a2_f_ci},
                "A2_phys_ade": {"mean": a2_a, "ci": a2_a_ci},
                "A3_spread_m": {"mean": a3, "ci": a3_ci, "p10": float(np.percentile(sp, 10)), "median": float(np.median(sp))},
                "A4_long_share": {"mean": a4, "ci": a4_ci},
                "A5_late_share": {"mean": a5, "ci": a5_ci},
                "A6_phys_contrib_m": {"mean": a6, "ci": a6_ci},
                "minADE": float(avg["minADE"][mask].mean()),
                "minFDE": float(avg["minFDE"][mask].mean()),
            }

        _, tr_cnt = np.unique(ref_tracks, return_counts=True)
        dep = {"windows": int(len(ref_tracks)), "tracks": int(len(tr_cnt)), "top10_share": float(np.sort(tr_cnt)[::-1][:10].sum() / len(ref_tracks))}
        all_m = np.ones(len(ref_tracks), bool)
        by_grp = {gn: summarize_mask(ref_sg == gi) for gi, gn in GROUPS}
        by_rec = None
        if f == "univ":
            by_rec = {str(rc): summarize_mask(ref_rec == rc) for rc in np.unique(ref_rec)}
        folds_out[f] = {"dependence": dep, "overall": summarize_mask(all_m), "by_group": by_grp, "by_recording": by_rec, "per_seed": per_seed}
        ov = folds_out[f]["overall"]
        mv = by_grp["moving"]
        print(
            f"[Stage A {f:6s}] A1={ov['A1_disagree']['mean']*100:.1f}% (L={ov['A1_disagree_learned_both']['mean']*100:.1f}%) | "
            f"A2_fde={ov['A2_phys_fde']['mean']*100:.1f}% | A3_spread={ov['A3_spread_m']['mean']:.3f}m (p10={ov['A3_spread_m']['p10']:.3f}) | "
            f"A4_long={ov['A4_long_share']['mean']*100:.1f}% (mov={mv['A4_long_share']['mean']*100:.1f}%) | "
            f"A5_late={ov['A5_late_share']['mean']*100:.1f}% | A6_phys={ov['A6_phys_contrib_m']['mean']:.4f}m"
        )

    out_obj = {
        "study": "EXP-P5-DIAG-STAGE-A",
        "mc": {"MC-A1": mc_a1_ok, "MC-A2_maxdiff": mc_a2_max, "MC-A2_pass": mc_a2_max <= 1e-6, "MC-A3": mc_a3},
        "folds": folds_out,
    }
    (out_dir / "STAGE_A_SUMMARY.json").write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("MC-A1:", mc_a1_ok, "MC-A2_max:", f"{mc_a2_max:.2e}", "MC-A3_all_pass:", all(v["pass"] for v in mc_a3.values()))


if __name__ == "__main__":
    main()

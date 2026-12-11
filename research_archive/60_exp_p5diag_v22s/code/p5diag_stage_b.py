"""EXP-P5-DIAG (Phase 60) Stage B analysis: B1–B6, MC-B1..B6, O1–O4 decisions, sensitivity checks."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
MAIN4 = ("hotel", "univ", "zara01", "zara02")
GROUPS = ((0, "static"), (1, "slow"), (2, "moving"))
N_LEARNED = 18
BOOT_B, BOOT_SEED = 2000, 20261211


def bernstein_B(n: int = 5, T: int = 12) -> np.ndarray:
    t = np.arange(1, T + 1) / T
    i = np.arange(n + 1)
    comb = np.array([math.comb(n, k) for k in i], dtype=np.float64)
    return (comb[None] * (1 - t[:, None]) ** (n - i[None]) * t[:, None] ** i[None])[:, 1:]  # [12, 5]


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


def compute_b_metrics(Y: np.ndarray, gt: np.ndarray, tracks: np.ndarray, Bmat: np.ndarray, rng: np.random.Generator, mask: np.ndarray | None = None):
    if mask is not None:
        Y, gt, tracks = Y[mask], gt[mask], tracks[mask]
    M, K, T, _ = Y.shape
    if M == 0:
        return {"windows": 0}
    err = np.linalg.norm(Y - gt[:, None], axis=-1)  # [M, K, T]
    ade_all = err.mean(-1)                          # [M, K]
    fde_all = err[:, :, -1]                         # [M, K]
    kA = ade_all.argmin(1)
    kF = fde_all.argmin(1)
    r = np.arange(M)
    minADE = ade_all[r, kA]
    minFDE = fde_all[r, kF]

    # B1: same-path FDE gap
    b1_diff = fde_all[r, kA] - minFDE
    b1_mean, b1_ci = cluster_boot_mean(b1_diff, tracks, rng)
    b1_rel = float(b1_diff.mean() / max(minFDE.mean(), 1e-12))

    # Learned-only B1
    kA_l = ade_all[:, :N_LEARNED].argmin(1)
    kF_l = fde_all[:, :N_LEARNED].argmin(1)
    b1_l_diff = fde_all[r, kA_l] - fde_all[r, kF_l]
    b1_l_rel = float(b1_l_diff.mean() / max(fde_all[r, kF_l].mean(), 1e-12))

    # B2: ADE cost of FDE winner
    b2_diff = ade_all[r, kF] - minADE
    b2_mean, b2_ci = cluster_boot_mean(b2_diff, tracks, rng)
    b2_rel = float(b2_diff.mean() / max(minADE.mean(), 1e-12))

    # B3: P5 overlap (18 learned modes + all 20 modes)
    def overlap_stats(P5: np.ndarray):
        diff = P5[:, :, None, :] - P5[:, None, :, :]
        dist = np.linalg.norm(diff, axis=-1)  # [M, Ksub, Ksub]
        ksub = P5.shape[1]
        iu = np.triu_indices(ksub, k=1)
        pairs = dist[:, iu[0], iu[1]]         # [M, Ksub*(Ksub-1)/2]
        np.fill_diagonal(dist[0], np.inf)
        dist_nn = dist + np.eye(ksub)[None] * 1e9
        nn = dist_nn.min(-1)                  # [M, Ksub]
        return {
            "pair_lt_0.1": float((pairs < 0.1).mean()),
            "pair_lt_0.2": float((pairs < 0.2).mean()),
            "pair_lt_0.4": float((pairs < 0.4).mean()),
            "pair_mean_m": float(pairs.mean()),
            "nn_p10_m": float(np.percentile(nn, 10)),
            "nn_median_m": float(np.median(nn)),
            "nn_mean_m": float(nn.mean()),
        }

    b3_learned = overlap_stats(Y[:, :N_LEARNED, -1, :])
    b3_all = overlap_stats(Y[:, :, -1, :])

    # B4: completion headroom (fix P0=0, P5=pred endpoint, OLS for P1..P4)
    B14 = Bmat[:, :4]                         # [12, 4]
    b5 = Bmat[:, 4]                           # [12]
    pinv14 = np.linalg.pinv(B14)              # [4, 12]

    def headroom_for(k_idx: np.ndarray):
        Yk = Y[r, k_idx]                      # [M, 12, 2]
        P5k = Yk[:, -1, :]                    # [M, 2]
        resid = gt - b5[None, :, None] * P5k[:, None, :]
        P14 = np.einsum("ct,mtd->mcd", pinv14, resid)
        Yfit = np.einsum("tc,mcd->mtd", B14, P14) + b5[None, :, None] * P5k[:, None, :]
        ade_orig = np.linalg.norm(Yk - gt, axis=-1).mean(-1)
        ade_fit = np.linalg.norm(Yfit - gt, axis=-1).mean(-1)
        H = ade_orig - ade_fit
        rel = H / np.maximum(ade_orig, 1e-8)
        h_m, h_ci = cluster_boot_mean(H, tracks, rng)
        return {
            "ade_orig": float(ade_orig.mean()),
            "ade_fit": float(ade_fit.mean()),
            "H_mean_m": h_m,
            "H_ci": h_ci,
            "rel_mean": float(H.mean() / max(ade_orig.mean(), 1e-12)),
            "rel_median": float(np.median(rel)),
        }

    b4_kF = headroom_for(kF)
    b4_kA = headroom_for(kA)

    # B5: endpoint-correction ceiling on kF (shift P5 to GT endpoint, keep P1..P4 fixed)
    YkF = Y[r, kF]
    delta_end = gt[:, -1, :] - YkF[:, -1, :]
    Y_corr = YkF + b5[None, :, None] * delta_end[:, None, :]
    ade_corr = np.linalg.norm(Y_corr - gt, axis=-1).mean(-1)
    b5_delta_kF = ade_corr - ade_all[r, kF]
    minADE_after = np.minimum(minADE, ade_corr)
    b5_delta_minADE = minADE_after - minADE
    b5_m, b5_ci = cluster_boot_mean(b5_delta_minADE, tracks, rng)

    # B6: floor (P5 = GT endpoint, OLS P1..P4)
    resid_gt = gt - b5[None, :, None] * gt[:, -1:, :]
    P14_gt = np.einsum("ct,mtd->mcd", pinv14, resid_gt)
    Y_floor = np.einsum("tc,mcd->mtd", B14, P14_gt) + b5[None, :, None] * gt[:, -1:, :]
    b6_floor_ade = float(np.linalg.norm(Y_floor - gt, axis=-1).mean())

    return {
        "windows": int(M),
        "minADE": float(minADE.mean()),
        "minFDE": float(minFDE.mean()),
        "B1_same_path_fde_gap": {"mean_m": b1_mean, "ci": b1_ci, "rel_to_minFDE": b1_rel, "pos_frac": float((b1_diff > 0).mean()), "learned_only_rel": b1_l_rel},
        "B2_fde_winner_ade_cost": {"mean_m": b2_mean, "ci": b2_ci, "rel_to_minADE": b2_rel},
        "B3_p5_overlap": {"learned18": b3_learned, "all20": b3_all},
        "B4_headroom_kF": b4_kF,
        "B4_headroom_kA": b4_kA,
        "B5_endpoint_corr": {
            "delta_ade_kF_m": float(b5_delta_kF.mean()),
            "delta_minADE_m": b5_m,
            "delta_minADE_ci": b5_ci,
            "minADE_gain_pct": float(-100.0 * b5_delta_minADE.mean() / max(minADE.mean(), 1e-12)),
        },
        "B6_floor_ade_m": b6_floor_ade,
    }


def main() -> None:
    work = Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_P5DIAG_20261211")
    p58_runs = Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_BZWHT_20261211\outputs\runs")
    sb_runs = work / "outputs" / "stage_b_runs"
    Bmat = bernstein_B(5, 12)
    pinvB = np.linalg.pinv(Bmat)
    rng = np.random.default_rng(BOOT_SEED)

    mc_b = {}
    folds_out = {}
    floor_ades = []

    for f in FOLDS:
        rd = sb_runs / f"{f}_F0_s47"
        res_b = json.loads((rd / "RESULT.json").read_text(encoding="utf-8"))
        met_b = np.load(rd / "METRICS.npz", allow_pickle=False)
        mod = np.load(rd / "MODES.npz", allow_pickle=False)
        res_58 = json.loads((p58_runs / f"{f}_F0_s47" / "RESULT.json").read_text(encoding="utf-8"))
        met_58 = np.load(p58_runs / f"{f}_F0_s47" / "METRICS.npz", allow_pickle=False)

        Y = mod["Y_local"].astype(np.float64)
        gt = mod["gt_local"].astype(np.float64)
        R = mod["R"].astype(np.float64)
        p_ref = mod["p_ref"].astype(np.float64)
        tracks = mod["tracks"]
        sg = mod["speed_group"].astype(int)

        # MC-B1
        fde_b = float(res_b["test_summary"]["minFDE"])
        fde_58 = float(res_58["test_summary"]["minFDE"])
        rel_b1 = abs(fde_b - fde_58) / max(fde_58, 1e-12)
        wk_eq = bool(np.array_equal(mod["window_keys"], met_58["window_keys"]))

        # MC-B2 & MC-B6
        err = np.linalg.norm(Y - gt[:, None], axis=-1)
        minADE_r = err.mean(-1).min(-1)
        minFDE_r = err[:, :, -1].min(-1)
        mc_b2_ade = float(np.abs(minADE_r - met_b["minADE"]).max())
        mc_b2_fde = float(np.abs(minFDE_r - met_b["minFDE"]).max())
        wa_eq = float((err.mean(-1).argmin(-1) == met_b["winner_ade"]).mean())
        wf_eq = float((err[:, :, -1].argmin(-1) == met_b["winner_fde"]).mean())

        # MC-B3: world coords
        Yw = np.einsum("mij,mktj->mkti", R, Y) + p_ref[:, None, None, :]
        gtw = np.einsum("mij,mtj->mti", R, gt) + p_ref[:, None, :]
        fde_w = np.linalg.norm(Yw[:, :, -1] - gtw[:, None, -1], axis=-1).min(-1)
        mc_b3 = float(np.abs(fde_w - minFDE_r).max())

        # MC-B4: Bezier exactness
        P_rec = np.einsum("ct,mktd->mkcd", pinvB, Y)
        Y_rec = np.einsum("tc,mkcd->mktd", Bmat, P_rec)
        mc_b4 = float(np.abs(Y - Y_rec).max())

        ov = compute_b_metrics(Y, gt, tracks, Bmat, rng)
        floor_ades.append(ov["B6_floor_ade_m"] * 100.0)
        by_grp = {gn: compute_b_metrics(Y, gt, tracks, Bmat, rng, sg == gi) for gi, gn in GROUPS}

        # Drop top-1 track sensitivity for B3, B4
        u, inv = np.unique(tracks, return_inverse=True)
        top_t = u[np.argmax(np.bincount(inv))]
        drop1 = compute_b_metrics(Y, gt, tracks, Bmat, rng, tracks != top_t)

        mc_b[f] = {
            "MC-B1_rel_pct": rel_b1 * 100.0, "MC-B1_wk_eq": wk_eq, "MC-B1_pass": (rel_b1 <= 0.005 and wk_eq),
            "MC-B2_maxdiff": max(mc_b2_ade, mc_b2_fde), "MC-B2_pass": max(mc_b2_ade, mc_b2_fde) <= 1e-5,
            "MC-B3_maxdiff": mc_b3, "MC-B3_pass": mc_b3 <= 1e-5,
            "MC-B4_maxresid": mc_b4, "MC-B4_pass": mc_b4 <= 1e-4,
            "MC-B6_wa_eq": wa_eq, "MC-B6_wf_eq": wf_eq, "MC-B6_pass": (wa_eq >= 0.999 and wf_eq >= 0.999),
        }
        folds_out[f] = {"overall": ov, "by_group": by_grp, "drop_top1_track": {"B3_learned_lt04": drop1["B3_p5_overlap"]["learned18"]["pair_lt_0.4"], "B4_kA_rel_med": drop1["B4_headroom_kA"]["rel_median"], "B4_kF_rel_med": drop1["B4_headroom_kF"]["rel_median"]}}
        print(
            f"[Stage B {f:6s}] B1={ov['B1_same_path_fde_gap']['rel_to_minFDE']*100:.1f}% B2={ov['B2_fde_winner_ade_cost']['rel_to_minADE']*100:.1f}% | "
            f"B3(<0.4m)={ov['B3_p5_overlap']['learned18']['pair_lt_0.4']*100:.2f}% nn_p10={ov['B3_p5_overlap']['learned18']['nn_p10_m']:.3f}m | "
            f"B4_med(kF/kA)={ov['B4_headroom_kF']['rel_median']*100:.1f}%/{ov['B4_headroom_kA']['rel_median']*100:.1f}% | "
            f"B5_minADE_gain={ov['B5_endpoint_corr']['minADE_gain_pct']:+.1f}% | B6={ov['B6_floor_ade_m']*100:.2f}cm | MC-B1={rel_b1*100:.2f}%"
        )

    mc_b5_mean = float(np.mean(floor_ades))
    # Pre-registered decisions (§5) across MAIN4
    o1_close = sum(1 for f in MAIN4 if folds_out[f]["overall"]["B1_same_path_fde_gap"]["rel_to_minFDE"] < 0.10) >= 3
    o1_keep = sum(1 for f in MAIN4 if folds_out[f]["overall"]["B1_same_path_fde_gap"]["rel_to_minFDE"] >= 0.10 and folds_out[f]["overall"]["B2_fde_winner_ade_cost"]["rel_to_minADE"] <= 0.05) >= 3
    o3_close = sum(1 for f in MAIN4 if folds_out[f]["overall"]["B3_p5_overlap"]["learned18"]["pair_lt_0.4"] < 0.05 and folds_out[f]["overall"]["B3_p5_overlap"]["learned18"]["nn_p10_m"] >= 0.20) >= 3
    o4_kA_strong = sum(1 for f in MAIN4 if folds_out[f]["overall"]["B4_headroom_kA"]["rel_median"] >= 0.15) >= 3
    o4_kF_strong = sum(1 for f in MAIN4 if folds_out[f]["overall"]["B4_headroom_kF"]["rel_median"] >= 0.15) >= 3

    stage_a = json.loads((work / "outputs" / "STAGE_A_SUMMARY.json").read_text(encoding="utf-8"))
    summary = {
        "study": "EXP-P5-DIAG-V22S",
        "stage_a": stage_a,
        "stage_b": {"mc": mc_b, "MC-B5_floor_mean_cm": mc_b5_mean, "MC-B5_pass": abs(mc_b5_mean - 1.90) <= 0.20, "folds": folds_out},
        "decisions": {
            "D_O1_O2": "CLOSE" if o1_close else ("NOT_EXCLUDED" if o1_keep else "MIXED_CLOSE_OR_CONTROL"),
            "D_O3": "CLOSE" if o3_close else "WORTH_TRYING",
            "D_O4_ADE_kA": "MOTIVATED" if o4_kA_strong else "WEAK",
            "D_O4_ADE_kF": "MOTIVATED" if o4_kF_strong else "WEAK",
            "D_Q5": "MIXED_40_60",
        },
    }
    (work / "outputs" / "P5DIAG_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("\nDECISIONS:", json.dumps(summary["decisions"], indent=2))
    print(f"MC-B5 floor mean = {mc_b5_mean:.2f} cm (pass={summary['stage_b']['MC-B5_pass']})")


if __name__ == "__main__":
    main()

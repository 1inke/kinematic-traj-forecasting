"""Stage 0 zero-training diagnostic for EXP-BZ-OPT (§4 & §9.4).

Uses local Phase 52 METRICS.npz for A0_R_ART vs A1B_free_IB (seeds 42, 43, 44) across all 5 folds,
reconstructs per-window last_speed_mps, gt_mean_speed_mps, and last-step CV endpoint error from raw
test datasets, verifies cv_end_err_mean_m matches Phase 52 RESULT.json within <= 1e-4 m, and outputs
STAGE0_GROUPS.csv (fold x speed_group x accel_group).
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

if sys.platform == "win32":
    _lib_bin = Path(sys.executable).parent / "Library" / "bin"
    if _lib_bin.is_dir():
        os.add_dll_directory(str(_lib_bin))
        os.environ["PATH"] = str(_lib_bin) + os.pathsep + os.environ.get("PATH", "")

ROOT = Path(__file__).resolve().parents[3]
CODE48 = ROOT / "github_exports" / "kinematic-traj-forecasting_20261115" / "research_archive" / "48_demo_fair_v22s" / "code"
sys.path.insert(0, str(CODE48))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from eth_ucy_untruncated import SceneBatchSampler, UntruncatedETHUCYDataset, collate_scenes  # noqa: E402

FOLDS = ("eth", "hotel", "univ", "zara01", "zara02")
SEEDS = (42, 43, 44)
DT = 0.4


def extract_kinematics(data_dir: Path, fold: str) -> dict[str, np.ndarray]:
    ds = UntruncatedETHUCYDataset(data_dir, fold=fold, split="test")
    sampler = SceneBatchSampler(ds.scene_sizes, batch_size=32, seed=0, shuffle=False, bucket_jitter=0)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_scenes)
    wkeys, last_sp, gt_sp, cv_err = [], [], [], []
    for batch in loader:
        tmask = batch["target_mask"]
        if not tmask.any():
            continue
        past = batch["past"][tmask].numpy()    # [M, 8, 2]
        fut = batch["future"][tmask].numpy()   # [M, 12, 2]
        v_last = past[:, -1] - past[:, -2]     # m/frame
        sp_l = np.linalg.norm(v_last, axis=-1) / DT
        cv_end = past[:, -1] + 12.0 * v_last
        ce = np.linalg.norm(fut[:, -1] - cv_end, axis=-1)
        gt_steps = np.diff(np.concatenate([past[:, -1:, :], fut], axis=1), axis=1)
        sp_g = np.linalg.norm(gt_steps, axis=-1).mean(axis=-1) / DT
        last_sp.append(sp_l)
        gt_sp.append(sp_g)
        cv_err.append(ce)
        b_idx, n_idx = torch.where(tmask)
        peds = batch["ped_ids"][b_idx, n_idx].numpy()
        recs, t0s = batch["recording"], batch["frame_t0"]
        for bi, ped in zip(b_idx.tolist(), peds.tolist()):
            wkeys.append(f"{recs[bi]}|{t0s[bi]}|{ped}")
    wkeys_arr = np.array(wkeys)
    order = np.argsort(wkeys_arr)
    return {
        "window_keys": wkeys_arr[order],
        "last_speed": np.concatenate(last_sp)[order],
        "gt_speed": np.concatenate(gt_sp)[order],
        "cv_err": np.concatenate(cv_err)[order],
    }


def main() -> None:
    p52_runs = ROOT / "qoder_work" / "EXP_CPCB_20261209" / "outputs" / "runs"
    zpath = ROOT / "qoder_work" / "EXP_ENC_V21_ETHUCY_20261201" / "dataset" / "eth_ucy_raw_labels.zip"
    out_csv = ROOT / "qoder_work" / "EXP_BZOPT_20261209" / "outputs" / "STAGE0_GROUPS.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with tempfile.TemporaryDirectory(prefix="stage0_") as tmp:
        data_dir = Path(tmp) / "raw_labels"
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(data_dir)
        for fold in FOLDS:
            kin = extract_kinematics(data_dir, fold)
            # MC: rebuilt CV end error must match Phase 52 RESULT.json within <= 1e-4 m
            r_ref = json.loads((p52_runs / f"{fold}_A1B_free_IB_s42/RESULT.json").read_text(encoding="utf-8"))
            ref_cv = r_ref["mc_checks"]["cv_end_err_mean_m"]
            rec_cv = float(kin["cv_err"].mean())
            assert abs(rec_cv - ref_cv) <= 1e-4, f"Stage0 CV MC fail on {fold}: rec={rec_cv} vs ref={ref_cv}"

            def load_arm(arm: str):
                vals = []
                tracks = None
                for s in SEEDS:
                    z = np.load(p52_runs / f"{fold}_{arm}_s{s}/METRICS.npz", allow_pickle=False)
                    ord_ = np.argsort(z["window_keys"])
                    assert np.array_equal(z["window_keys"][ord_], kin["window_keys"])
                    vals.append(z["minFDE"][ord_])
                    tracks = z["tracks"][ord_]
                return np.mean(vals, axis=0), tracks

            a0, tracks = load_arm("A0_R_ART")
            a1b, _ = load_arm("A1B_free_IB")
            diff = a1b - a0  # positive = A1B worse than A0
            total_gap_sum = float(diff.sum())

            sp = kin["last_speed"]
            gsp = kin["gt_speed"]
            groups = [
                ("all", "all", np.ones_like(sp, dtype=bool)),
                ("static_<0.10", "all", sp < 0.10),
                ("slow_0.10_0.50", "all", (sp >= 0.10) & (sp < 0.50)),
                ("moving_>=0.50", "all", sp >= 0.50),
                ("moving_>=0.50", "decel_<0.7x", (sp >= 0.50) & (gsp < 0.7 * sp)),
                ("moving_>=0.50", "steady_0.7_1.3x", (sp >= 0.50) & (gsp >= 0.7 * sp) & (gsp <= 1.3 * sp)),
                ("moving_>=0.50", "accel_>1.3x", (sp >= 0.50) & (gsp > 1.3 * sp)),
            ]
            for sg, ag, m in groups:
                n_w = int(m.sum())
                n_t = int(len(np.unique(tracks[m]))) if n_w > 0 else 0
                m_a0 = float(a0[m].mean()) if n_w > 0 else float("nan")
                m_a1b = float(a1b[m].mean()) if n_w > 0 else float("nan")
                m_d = float(diff[m].mean()) if n_w > 0 else float("nan")
                share = float(diff[m].sum() / total_gap_sum) if abs(total_gap_sum) > 1e-12 else 0.0
                rows.append({
                    "fold": fold, "speed_group": sg, "accel_group": ag,
                    "n_windows": n_w, "n_tracks": n_t,
                    "A0_minFDE": round(m_a0, 5), "A1B_minFDE": round(m_a1b, 5),
                    "diff_A1B_minus_A0": round(m_d, 5), "share_of_fold_gap": round(share, 4),
                })

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"STAGE0_DONE rows={len(rows)} out={out_csv}")
    for r in rows:
        if r["fold"] in ("hotel", "eth") or r["speed_group"] == "all":
            print(f"  {r['fold']:6s} {r['speed_group']:15s} {r['accel_group']:15s} n={r['n_windows']:5d} A0={r['A0_minFDE']:.4f} A1B={r['A1B_minFDE']:.4f} diff={r['diff_A1B_minus_A0']:+.4f} share={r['share_of_fold_gap']:+.2f}")


if __name__ == "__main__":
    main()

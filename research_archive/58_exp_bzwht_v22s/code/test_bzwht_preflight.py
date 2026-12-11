"""Local RTX 5070 preflight smoke test for EXP-BZ-WHT (Phase 58)."""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
import numpy as np
import torch


def main() -> None:
    work = pathlib.Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_BZWHT_20261211")
    data = pathlib.Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_BZPHYS_20261210\local_data")
    code48 = r"c:\Users\linke\Documents\New project\github_exports\kinematic-traj-forecasting_20261115\research_archive\48_demo_fair_v22s\code"
    code57 = r"c:\Users\linke\Documents\New project\github_exports\kinematic-traj-forecasting_20261115\research_archive\57_exp_bzphys_v22s\code"
    sys.path[:0] = [str(work / "source"), code57, code48]

    from train_eval_bzwht import train_and_eval_bzwht
    import whiten_modes as W58

    smoke_dir = work / "preflight_smoke"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)

    results = {}
    summary = {"study": W58.STUDY, "gpu": torch.cuda.get_device_name(0), "arms": {}}
    for arm in W58.CORE:
        r = train_and_eval_bzwht(
            data, smoke_dir / f"eth_{arm}_s47", work / "stage0",
            fold="eth", arm=arm, seed=47, epochs=1, batch_size=32, device="cuda", backend="local_rtx5070",
        )
        results[arm] = r
        npz = np.load(smoke_dir / f"eth_{arm}_s47" / "METRICS.npz")
        for k in ("fde_err_long", "fde_err_lat", "ade_abs_long", "ade_abs_lat", "speed_group"):
            assert k in npz.files, f"Missing {k} in {arm}"
        rh = r["bz_checks"].get("realized_head", {}).get("cond")
        init_rms = r["bz_checks"].get("init_out_rms")
        summary["arms"][arm] = {
            "dec_params": r["dec_params"],
            "init_out_rms": init_rms,
            "realized_head_cond": rh,
            "minFDE_1ep": r["test_summary"]["minFDE"],
            "elapsed_sec": r["elapsed_sec"],
        }
        print(
            f"SMOKE {arm:8s}: dec_params={r['dec_params']} init_rms={init_rms} "
            f"cond={rh} minFDE={r['test_summary']['minFDE']:.4f} ({r['elapsed_sec']:.1f}s)",
            flush=True,
        )

    mc_checks = {}
    for arm, ctrl in [("C1_wht", "C1_inc"), ("F_wht", "F0")]:
        r_a = results[arm]["bz_checks"]["init_out_rms"]
        r_c = results[ctrl]["bz_checks"]["init_out_rms"]
        rel = abs(r_a - r_c) / max(r_c, 1e-12)
        assert rel <= 1e-4, f"MC-W1 FAIL {arm}: {rel}"
        assert results[arm]["dec_params"] == results[ctrl]["dec_params"], f"MC-W3 FAIL {arm}"
        mc_checks[f"MC-W1_W3_{arm}"] = {"rel_init_rms": rel, "dec_params": results[arm]["dec_params"], "pass": True}
        print(f"MC-W1/W3 PASS {arm} vs {ctrl}: rel_init_rms={rel:.2e} dec_params={results[arm]['dec_params']}")

    for arm in ["C1_wht", "C1_swht"]:
        cond = results[arm]["bz_checks"]["realized_head"]["cond"]
        assert cond <= 1.5, f"MC-W4 FAIL {arm}: cond={cond}"
        mc_checks[f"MC-W4_{arm}"] = {"cond": cond, "pass": True}
        print(f"MC-W4 PASS {arm}: cond={cond:.3f}")

    summary["mc_checks"] = mc_checks
    summary["gpu_peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    summary["status"] = "PASS"
    (work / "outputs" / "PREFLIGHT.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"PREFLIGHT ALL PASS! GPU peak mem MB: {summary['gpu_peak_mem_mb']}")


if __name__ == "__main__":
    main()

"""Detached local launcher for EXP-BZ-WHT Stage T1 (disables Windows EcoQoS)."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path


def disable_ecoqos() -> None:
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentProcess()
        # ProcessPowerThrottling = 4, PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 1
        class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_uint32), ("ControlMask", ctypes.c_uint32), ("StateMask", ctypes.c_uint32)]
        state = PROCESS_POWER_THROTTLING_STATE(1, 1, 0)
        kernel32.SetProcessInformation(handle, 4, ctypes.byref(state), ctypes.sizeof(state))
        # HIGH_PRIORITY_CLASS = 0x80, ABOVE_NORMAL_PRIORITY_CLASS = 0x8000
        kernel32.SetPriorityClass(handle, 0x00008000)
    except Exception:
        pass


def main() -> None:
    disable_ecoqos()
    work = Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_BZWHT_20261211")
    data = Path(r"c:\Users\linke\Documents\New project\qoder_work\EXP_BZPHYS_20261210\local_data")
    code48 = Path(r"c:\Users\linke\Documents\New project\github_exports\kinematic-traj-forecasting_20261115\research_archive\48_demo_fair_v22s\code")
    code57 = Path(r"c:\Users\linke\Documents\New project\github_exports\kinematic-traj-forecasting_20261115\research_archive\57_exp_bzphys_v22s\code")
    log_path = work / "local_rtx5070_t1.log"

    cmd = [
        sys.executable, "-u", str(work / "source" / "bzwht_batch.py"),
        "--data", str(data),
        "--whiten_dir", str(work / "stage0"),
        "--out", str(work / "outputs"),
        "--code48", str(code48),
        "--code57", str(code57),
        "--arms", "C1_inc,C1_wht,C1_swht,F0,F_wht,A0_N2",
        "--folds", "hotel,eth,zara01,zara02,univ",
        "--seeds", "47,48,49,50,51",
        "--gpus", "0",
        "--workers-per-gpu", "2",
        "--epochs", "40",
        "--batch-size", "32",
        "--backend", "local_rtx5070",
        "--manifest-name", "RUN_MANIFEST_T1.json",
    ]
    with log_path.open("a", encoding="utf-8", buffering=1) as lf:
        lf.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] LOCAL_RTX5070_T1_START pid={os.getpid()} cmd={' '.join(cmd)}\n")
        lf.flush()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        rc = p.wait()
        lf.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] LOCAL_RTX5070_T1_EXIT rc={rc}\n")


if __name__ == "__main__":
    main()

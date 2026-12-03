"""Decoder + Encoder efficiency scaling benchmark on synthetic N=8..256 scenes."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from arms_dec import ARM_SPECS_DEC
from encoder_v22s import EncoderV22Spec
from timeline_decoder import TrajectoryTimelineModel


def run_dec_eff_benchmark(
    out_path: str | Path,
    device: str = "cuda",
    n_values: tuple[int, ...] = (8, 16, 32, 64, 128, 256),
    batch_sizes: tuple[int, ...] = (16, 32),
    warmup: int = 2,
    cycles: int = 3,
    iterations: int = 5,
) -> dict:
    dev = torch.device(device)
    arm_names = (
        "ART_M1",
        "D0_query_M1",
        "D1_demo_pos_M1",
        "D2_timeline_pos_M1",
        "D3_timeline_vel_M1",
        "D3_s1c1_M1",
        "D3_timeline_vel_full",
    )

    rows = []
    for batch_size in batch_sizes:
        for n in n_values:
            side = math.ceil(math.sqrt(n))
            gx = (torch.arange(n, device=dev) % side).float() * 1.5
            gy = (torch.arange(n, device=dev) // side).float() * 1.5
            pos0 = torch.stack((gx, gy), dim=-1)
            t_grid = torch.arange(8, device=dev).float()[None, :, None] * 0.25
            P = (pos0[None, :, None, :] + t_grid * torch.tensor([0.5, 0.1], device=dev)).expand(batch_size, -1, -1, -1).contiguous()
            avail = torch.ones((batch_size, n, 8), dtype=torch.bool, device=dev)
            agent_mask = torch.ones((batch_size, n), dtype=torch.bool, device=dev)

            for name in arm_names:
                spec = ARM_SPECS_DEC[name]
                enc_cfg = replace(spec["enc_cfg"])
                dec_cfg = replace(spec["dec_cfg"])
                torch.manual_seed(42)
                enc = EncoderV22Spec(enc_cfg)
                enc.sparse_eval = enc_cfg.selection_mode != "full"
                model = TrajectoryTimelineModel(enc, dec_cfg).to(dev).eval()
                row = {"batch_size": batch_size, "n": n, "impl": name, "status": "OK"}
                try:
                    with torch.inference_mode():
                        for _ in range(warmup):
                            model(P, avail, agent_mask, p_cur=enc_cfg.p_target, target_mask=None)
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        times = []
                        for _ in range(cycles):
                            t0 = time.perf_counter()
                            for _ in range(iterations):
                                model(P, avail, agent_mask, p_cur=enc_cfg.p_target, target_mask=None)
                            if dev.type == "cuda":
                                torch.cuda.synchronize()
                            times.append(1000.0 * (time.perf_counter() - t0) / iterations)
                        row["median_ms"] = float(statistics.median(times))
                        row["p95_ms"] = float(np.quantile(times, 0.95))
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                            torch.cuda.reset_peak_memory_stats(dev)
                            b_alloc = torch.cuda.memory_allocated(dev)
                            b_res = torch.cuda.memory_reserved(dev)
                            model(P, avail, agent_mask, p_cur=enc_cfg.p_target, target_mask=None)
                            torch.cuda.synchronize()
                            row["peak_allocated_mb"] = float(max(0, torch.cuda.max_memory_allocated(dev) - b_alloc) / (1024 ** 2))
                            row["peak_reserved_mb"] = float(max(0, torch.cuda.max_memory_reserved(dev) - b_res) / (1024 ** 2))
                        else:
                            row["peak_allocated_mb"] = 0.0
                            row["peak_reserved_mb"] = 0.0
                except torch.cuda.OutOfMemoryError:
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    row["status"] = "OOM"
                    row["median_ms"] = None
                    row["p95_ms"] = None
                    row["peak_allocated_mb"] = None
                    row["peak_reserved_mb"] = None
                rows.append(row)
                del model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

    report = {
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "rows": rows,
    }
    Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run_dec_eff_benchmark(args.out, device=args.device)
    print("DEC_EFF_DONE", flush=True)


if __name__ == "__main__":
    main()

"""EXP-V2-EFF: Empirical latency and peak memory scaling on synthetic N=8..512 scenes for Encoder v2.2 Spec."""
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

from encoder_v22s import EncoderV22Spec, EncoderV22SpecConfig


def run_eff_benchmark(
    out_path: str | Path,
    device: str = "cuda",
    n_values: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512),
    batch_sizes: tuple[int, ...] = (16, 32),
    warmup: int = 2,
    cycles: int = 3,
    iterations: int = 5,
) -> dict:
    dev = torch.device(device)
    configs = [
        ("dense_tsa_L1_de16", EncoderV22SpecConfig(retriever_mode="all", selection_mode="full", num_layers=1, d_edge=16, use_causal_targ=False, temporal_mode="temporal_self_attn"), False),
        ("v22s_tsa_L1_de8_sparse", EncoderV22SpecConfig(retriever_mode="anchor", selection_mode="M1", num_layers=1, d_edge=8, use_causal_targ=False, temporal_mode="temporal_self_attn", p_target=0.90), True),
        ("v22s_tsa_L1_de16_sparse", EncoderV22SpecConfig(retriever_mode="anchor", selection_mode="M1", num_layers=1, d_edge=16, use_causal_targ=False, temporal_mode="temporal_self_attn", p_target=0.90), True),
        ("v22s_tpool_L1_de16_sparse", EncoderV22SpecConfig(retriever_mode="anchor", selection_mode="M1", num_layers=1, d_edge=16, use_causal_targ=False, temporal_mode="temporal_attn_pool", p_target=0.90), True),
        ("v22s_ctarg_L2_de16_sparse", EncoderV22SpecConfig(retriever_mode="anchor", selection_mode="M1", num_layers=2, d_edge=16, use_causal_targ=True, temporal_mode="temporal_self_attn", p_target=0.90), True),
    ]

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

            for name, cfg, sp_eval in configs:
                torch.manual_seed(42)
                enc = EncoderV22Spec(replace(cfg)).to(dev).eval()
                enc.sparse_eval = sp_eval
                row = {"batch_size": batch_size, "n": n, "impl": name, "status": "OK"}
                try:
                    with torch.inference_mode():
                        for _ in range(warmup):
                            enc(P, avail, agent_mask, p_cur=cfg.p_target)
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        times = []
                        for _ in range(cycles):
                            t0 = time.perf_counter()
                            for _ in range(iterations):
                                enc(P, avail, agent_mask, p_cur=cfg.p_target)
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
                            enc(P, avail, agent_mask, p_cur=cfg.p_target)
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
                del enc
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

    crossovers = {}
    for bs in batch_sizes:
        dense_map = {r["n"]: r for r in rows if r["batch_size"] == bs and r["impl"] == "dense_tsa_L1_de16"}
        for name, _, _ in configs[1:]:
            cross_n = None
            for n in n_values:
                sp_r = next(r for r in rows if r["batch_size"] == bs and r["n"] == n and r["impl"] == name)
                dn_r = dense_map[n]
                if sp_r["status"] == "OK" and (dn_r["status"] == "OOM" or sp_r["median_ms"] < dn_r["median_ms"]):
                    cross_n = n
                    break
            crossovers[f"bs{bs}_{name}"] = cross_n

    report = {
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "rows": rows,
        "crossovers": crossovers,
    }
    Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    rep = run_eff_benchmark(args.out, device=args.device)
    print("V22S_EFF_DONE", json.dumps(rep["crossovers"]), flush=True)


if __name__ == "__main__":
    main()

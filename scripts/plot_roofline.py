#!/usr/bin/env python3
"""Plot Roofline model and stall breakdown from JP-HPC v1.0 simulated CSV results."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    cfg_path = repo / "config" / "gpu_config.json"
    csv_path = repo / "results" / "benchmark_results.csv"

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    df = pd.read_csv(csv_path)

    n_sm = cfg["compute"]["num_compute_units"]
    fp32_lanes = cfg["compute"]["fp32_lanes_per_sm"]
    fp64_lanes = cfg["compute"]["fp64_lanes_per_sm"]
    core_ghz = cfg["clock"]["core_clock_mhz"] / 1000.0

    peak_fp32_fma = n_sm * fp32_lanes * core_ghz * 2.0  # GFLOP/s
    peak_fp64_fma = n_sm * fp64_lanes * core_ghz * 2.0  # GFLOP/s

    n_mc = cfg["global_memory"]["num_memory_controllers"]
    bus_bytes = cfg["global_memory"]["memory_bus_width_bits"] / 8.0
    mem_ghz = cfg["clock"]["memory_clock_mhz"] / 1000.0
    transfers = cfg["global_memory"]["transfers_per_clock"]
    peak_bw = n_mc * bus_bytes * mem_ghz * transfers  # GB/s

    # 1. Roofline Plot
    ai_grid = np.logspace(-2, 2.2, 400)
    roof_fp32 = np.minimum(peak_fp32_fma, peak_bw * ai_grid)
    roof_fp64 = np.minimum(peak_fp64_fma, peak_bw * ai_grid)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.loglog(ai_grid, roof_fp32, label=f"FP32 FMA Roof ({peak_fp32_fma:.0f} GFLOP/s)", linewidth=2.2)
    ax.loglog(ai_grid, roof_fp64, "--", label=f"FP64 FMA Roof ({peak_fp64_fma:.0f} GFLOP/s)", linewidth=2.0)

    for _, row in df.iterrows():
        if row["arithmetic_intensity"] > 0 and row["gflops"] > 0:
            label = f"{row['workload']} ({row['policy']})"
            marker = "o" if row["precision"] == "FP32" else "s"
            ax.scatter(row["arithmetic_intensity"], row["gflops"], s=70, marker=marker, zorder=5)
            ax.annotate(
                label,
                (row["arithmetic_intensity"], row["gflops"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=7.2,
            )

    ax.axvline(peak_fp64_fma / peak_bw, color="gray", linestyle=":", alpha=0.6)
    ax.axvline(peak_fp32_fma / peak_bw, color="gray", linestyle=":", alpha=0.6)
    ax.set_xlabel("Arithmetic Intensity (FLOP / DRAM byte)")
    ax.set_ylabel("Simulated Performance (GFLOP/s)")
    ax.set_title("JP-HPC v1.0 Roofline — Level 2 Cycle Simulator Results (Simulated)")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(repo / "results" / "roofline.png", dpi=150)
    plt.close(fig)

    # 2. Stall Breakdown Plot
    labels = [f"{r['workload']}\n({r['policy']})" for _, r in df.iterrows()]
    dep = df["stall_dep"].to_numpy()
    struct = df["stall_struct"].to_numpy()
    bar = df["stall_barrier"].to_numpy()

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x, dep, label="DATA_DEPENDENCY")
    ax.bar(x, struct, bottom=dep, label="PIPE_STRUCTURAL")
    ax.bar(x, bar, bottom=dep + struct, label="BARRIER")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Scheduler Stall Cycles (SM-Scheduler Events)")
    ax.set_title("JP-HPC v1.0 Simulated Stall Breakdown")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(repo / "results" / "stall_breakdown.png", dpi=150)
    plt.close(fig)

    print("Saved plots:", repo / "results" / "roofline.png", "and", repo / "results" / "stall_breakdown.png")


if __name__ == "__main__":
    main()

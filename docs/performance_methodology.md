# Performance Methodology

## JP-GPU Benchmarking and Evaluation

### 1. Metrics

#### Compute Metrics
- **IPC** (Instructions Per Cycle): Total instructions issued / total simulated cycles.
- **FP32 ops/cycle**: FP32 operations issued / total simulated cycles.
- **Simulated GFLOP/s**: FP32 ops/cycle × core clock frequency.
- **Compute utilization**: Active FP32 lanes / total available FP32 lanes per cycle.

#### Execution Metrics
- **Active warps**: Average number of schedulable warps per cycle.
- **Occupancy**: Active warps / max warps per SM.
- **Warp issue efficiency**: Cycles with successful warp issue / total cycles.
- **Branch divergence rate**: Divergent warp-instructions / total warp-instructions.
- **Dependency stall rate**: Stall cycles due to data dependencies / total cycles.

#### Memory Metrics
- **L1 hit rate**: L1 hits / (L1 hits + L1 misses).
- **L2 hit rate**: L2 hits / (L2 hits + L2 misses).
- **Memory bandwidth utilization**: Actual bytes transferred / peak bandwidth.
- **Shared memory bank conflicts**: Conflicted accesses / total shared memory accesses.

#### Overall Metrics
- **Total simulated cycles**: End-to-end cycle count for a workload.
- **Simulated execution time**: Total cycles / core clock frequency.
- **Speedup**: Baseline cycles / optimized cycles.
- **Scaling efficiency**: Speedup with N SMs / N.

### 2. Experimental Methodology

For every optimization experiment:

1. **Baseline**: Run the workload on the unmodified architecture. Record all metrics.
2. **Hypothesis**: State what bottleneck is targeted and why the change should help.
3. **Single variable**: Change exactly one architectural parameter.
4. **Controlled run**: Re-run the same workload with identical input.
5. **Comparison**: Report metrics side-by-side. Compute speedup.
6. **Analysis**: Explain the result. If performance did not improve, explain why.
7. **Trade-offs**: Note any resource cost (area proxy, power proxy, complexity).

### 3. Workload Coverage

| Priority | Workload | Compute Intensity | Memory Pattern |
|----------|----------|-------------------|----------------|
| 1 | Vector addition | Low | Streaming |
| 2 | Parallel reduction | Medium | Reduction tree |
| 3 | Matrix multiplication | High | Reuse-heavy |
| 4 | Tiled matrix multiply | High | Shared memory reuse |
| 5 | Stencil computation | Medium | Neighbor access |
| 6 | BFS | Low | Irregular |
| 7 | PageRank | Medium | Irregular |
| 8 | SSSP | Medium | Irregular |

### 4. Reporting Template

Every benchmark result includes:
- Architecture configuration used (or diff from baseline).
- Workload name, input size, and grid/block dimensions.
- All metrics from Section 1 that are relevant.
- Measurement source (simulator runtime vs. simulated GPU performance).
- Known limitations or caveats.

# Design Decisions Log

## JP-GPU Architecture

This document records architectural and implementation decisions with their rationale.

---

### DD-001: Configuration Mechanism

**Decision**: Use a single JSON configuration file with structured sections.

**Rationale**:
- JSON is human-readable and easily parseable with nlohmann/json.
- A single file prevents configuration fragmentation across source files.
- Structured sections (compute, memory, scheduler, etc.) map directly to subsystem interfaces.
- Every parameter has a sensible default — partial configs override only specified fields.

**Alternatives considered**:
- YAML: Slightly more readable but requires an additional dependency.
- Command-line flags: Too unwieldy for 40+ parameters.
- Hardcoded constants: Prevents experimentation without recompilation.

---

### DD-002: Warp Size as Configurable Parameter

**Decision**: Warp size defaults to 32 but is configurable (must be power of 2).

**Rationale**:
- 32 is the standard for NVIDIA architectures and is a sensible baseline.
- Configurability allows investigating how warp width affects divergence, occupancy, and scheduling.
- This is a research architecture — fixing warp width eliminates an axis of exploration.

---

### DD-003: Namespace and Library Organization

**Decision**: All code lives in the `jpgpu` namespace. The core architecture is built as a static library (`jpgpu_core`) linked by the main executable and test harnesses.

**Rationale**:
- Library separation enables unit testing without linking through main().
- Namespace prevents symbol collisions with any future integration (GPGPU-Sim, etc.).
- Subsystem source files are organized by directory matching the include structure.

---

### DD-004: Validation at Load Time

**Decision**: Configuration is validated immediately on load. Invalid configurations cause a hard error (exception) rather than silent fallback.

**Rationale**:
- Fail-fast prevents hours of simulation with nonsensical parameters.
- Clear error messages identify exactly which parameter is out of range.
- This is safer than silently clamping values, which would produce misleading results.

---

### DD-005: Bundled Single-Header JSON Fallback & Architectural Invariants

**Decision**: Support system-installed `nlohmann/json` when present, with a vendored single-header fallback in `third_party/nlohmann/json.hpp`. Enforce cross-parameter invariants (e.g., `max_threads_per_thread_block <= max_warps_per_sm * warp_size`, power-of-2 cache set counts, single source of truth for `clock.memory_clock_mhz`).

**Rationale**:
- Eliminates network/package-manager fragility during clean builds while keeping external dependencies minimal.
- Cross-parameter validation catches inconsistent configurations (such as a 1024-thread block on an SM that can only hold 512 resident threads) before simulation starts.

---

### DD-006: Pipeline Definition & Microarchitectural Timing Clarifications

**Decision**: Formally define the 6-stage pipeline (Fetch, Decode, Schedule/Scoreboard, OperandRead, Execute, Writeback), distinguishing reciprocal issue throughput (1 cycle for pipelined ALU) from execution latency (1 to 200+ cycles depending on functional unit and memory level). Explicitly model DRAM bandwidth under dual independent 128-bit controller interfaces at 1.0 GHz SDR (32 GB/s) and separate single-op FP32 (192 GFLOP/s) from FMA (384 GFLOP/s).

**Rationale**:
- Prevents confusing structural pipeline depth with instruction execution latency.
- Ensures cycle-level simulation accurately accounts for scoreboard stalls without stalling independent resident warps.
- Establishes precise theoretical boundaries for Roofline analysis ($I_{\text{ridge}} = 6\text{ FLOP/B}$ single-op, $12\text{ FLOP/B}$ FMA).

---

### DD-007: Software-Defined Virtual ISA (JP-ISA)

**Decision**: Define JP-ISA as an explicit software-modelled SIMT virtual ISA with structured C++ instruction representations (opcodes, operands, register indices, immediate values) rather than premature binary bit-encoding or direct C++ callback closures.

**Rationale**:
- Provides first-class control over instruction mix, register dependency tracking, scoreboard reservation, branch divergence masks, and memory access coalescing.
- Avoids the overhead and complexity of machine code binary decoding in early phases while maintaining authentic GPU microarchitecture semantics.

---

### DD-008: JP-HPC v1.0 Architecture Specification (Compute, Memory, Cache & Interconnect)

**Decision**: Lock the `JP-HPC v1.0` reference specification at `4 GPC × 2 TPC/GPC × 4 SM/TPC = 32 SMs` (with an `8`-SM `2 × 2 × 2` fast-sim preset using an identical SM), `4` warp schedulers/SM, `max_warps_per_sm = 32`, `64` FP32 / `32` FP64 / `32` INT32 lanes/SM (`1:2` FP64/FP32, $\text{II} = 1$ cycle/warp), `128 KB` `8`-way L1/SM, `8 MiB` `16`-way `8`-partition shared L2, `8` × `256`-bit @ `1.0 GHz` DDR memory controllers (`512 GB/s`), and a `512 B/cycle` (`768 GB/s` @ `1.5 GHz`) crossbar interconnect.

**Rationale**:
- **SM Execution Balance:** `64` FP32 (`2 × 32`-lane ports) and `32` FP64 (`1 × 32`-lane port) satisfy the `1:2` FP64/FP32 target without forcing $\text{II} > 1$ on FP64 warps, while `4` schedulers allow concurrent FP32, FP64, and INT32 dispatch.
- **Roofline Balance:** `512 GB/s` DDR sets the FMA Roofline ridge points at `6.0 FLOP/byte` (FP64) and `12.0 FLOP/byte` (FP32), avoiding severe memory starvation on HPC stencils, reductions, and graph workloads.
- **Partition & Interconnect Alignment:** `8` memory controllers / `8` L2 partitions map evenly to `32` SMs (`4` SMs per partition), and `512 B/cycle` crossbar (`768 GB/s`) provides `1.5×` DRAM bandwidth headroom.
- **CPU Simulation Practicality:** Retaining an `8`-SM fast-sim preset (`2 × 2 × 2`) keeps unit tests and debugging fast on CPU-only hosts without altering per-SM microarchitecture.

**Alternatives considered**:
- `32` FP32 / `16` FP64 SM (`II = 2` on FP64): Simpler per-SM compute, but forces a `2`-cycle dispatch interval on every FP64 warp.
- `256 GB/s` (`12 FLOP/B` FP64 ridge) or `384 GB/s` (`8 FLOP/B` FP64 ridge): Lower pin/controller count, but leaves memory-bound HPC stencils at `33.3%–50%` of peak FP64 vs. `66.7%` at `512 GB/s`.
- `64 KB` L1 / `4 MiB` L2: Half the working-set capacity per SM (`128 KB/SM` L2 vs. `256 KB/SM` L2).

---

### DD-009: JP-HPC v2.0 Stage 1 — Realistic Memory Pipeline & Async Data Movement

**Decision**: Keep `config/gpu_config.json` (`JP-HPC v1.0`) frozen as the baseline and add `config/gpu_config_v2.json` (`JP-HPC v2.0`, Stage 1) with **identical compute** (`32` SMs @ `1.5 GHz`, `64` FP32 / `32` FP64 / `32` INT32 lanes/SM) for pure memory-subsystem A/B comparison, upgrading the memory pipeline with:
1. **Finite non-blocking MSHRs:** `32` L1 MSHR entries/SM and `64` L2 MSHR entries/partition (`512` GPU-wide) with secondary-miss merging and `stall_mshr_full` backpressure.
2. **HBM-class DRAM & open-page row-buffer controller:** `8 × 512`-bit (`64 B`/transfer) @ `1.0 GHz` DDR = **`1,024 GB/s`** (`32 GB/s/SM`, FMA ridge **`6.0 FLOP/B` FP32** / **`3.0 FLOP/B` FP64**), `16` banks/MC, `2 KiB` row size, `tRP=22`, `tRCD=22`, `tCAS=22`, `rw_turnaround=6`, `dram_base_latency=156` core cycles (row hit `178`, cold empty `200` matching `v1.0`, conflict `222`), and `1,024 B/cycle` crossbar (`1,536 GB/s` @ `1.5 GHz`, preserving `1.5×` DRAM headroom).
3. **Cache policy hints (`CacheHint`):** `CA` (default, L1+L2), `CG` (bypass L1 allocation, allocate L2), `CS` (bypass L1 allocation, L2 evict-first streaming).
4. **Async global→shared copy (`cp.async`):** Additive `JP-ISA` opcodes `CP_ASYNC_F32`, `CP_ASYNC_COMMIT`, and `CP_ASYNC_WAIT(keep_n)` bypassing registers for double-buffered tiled kernels.
5. **Nsight Compute (`ncu`)-style attribution:** Split `stall_data_dependency` into `stall_long_scoreboard` and `stall_short_scoreboard`, add `stall_mshr_full` and `stall_not_selected`, and split L2 demand vs. write-back hit/miss counters.

**Rationale**:
- **Backward Compatibility:** All new config fields default to disabled/`CacheHint::CA`, preserving `v1.0` unit tests and baseline benchmark reproducibility.
- **Pure A/B Isolation:** Retaining `32` SMs and identical execution pipelines ensures cycle deltas between `v1.0` and `v2.0` Stage 1 are attributable solely to memory architecture and async overlap.
- **Hardware Realism:** Eliminates unbounded in-flight miss queuing, flat constant DRAM latency, and register-staged tile copies, exposing realistic memory-bound and double-buffered behavior.

---

### DD-010: JP-HPC v2.0 Stage 2 — Unified L1/SMEM, RegFile Bank Conflicts, Warp Shuffle, Atomics & Graph Analytics

**Decision**: Extend `config/gpu_config_v2.json` (`JP-HPC v2.0`, Stage 2) while keeping `config/gpu_config.json` (`v1.0`) frozen:
1. **Unified configurable L1/Shared Memory SRAM (`256 KiB`/SM):** Enforce `l1_cache.size_kb + shared_memory.size_kb == l1_cache.unified_sram_size_kb` when enabled. Default `v2.0` carveout is **`128 KiB` L1 (`8`-way) + `128 KiB` Shared Memory (`32` banks × `4 B`)**, doubling SMEM capacity for tiled/async kernels while preserving `v1.0` L1 size.
2. **Register-file operand collector & bank conflicts:** Activate `register_file.num_banks = 4` (`bank_conflicts_enabled = true` in `v2.0`). Deduplicate repeated reads of the same register (broadcast), count distinct source registers per `reg % num_banks`, and charge `(max_per_bank - 1) * bank_access_latency_cycles` extra cycles.
3. **Warp-level Shuffle & Global Atomics (`JP-ISA`):**
   - `SHFL_DOWN_F32`, `SHFL_XOR_F32` (register-only lane exchange, snapshotted pre-write to prevent intra-warp clobbering, `INT32` pipe).
   - `ATOM_ADD_U32`, `ATOM_ADD_F32`, `ATOM_MIN_U32`, `ATOM_CAS_U32` (L1-bypassing L2 RMW atomics with per-address contention serialization and coherent L1 `probe_hit`).
4. **Graph Analytics & Shuffle Reduction workloads:** `workloads/graph_analytics/graph_workloads.hpp` (CSR `BFS`, `PageRank`, `SSSP`) and `build_reduction_shfl_f32_program()` in `workloads/reduction/reduction.hpp`.

**Rationale**:
- **Backward Compatibility:** All new config knobs default to `false`, preserving `v1.0` regression behavior.
- **Architectural Fidelity:** Matches Ampere/Hopper unified SRAM carveouts, register-bank contention, warp-shuffle reductions without shared-memory `BARRIER` overhead, and L2-serialized irregular atomic traffic.

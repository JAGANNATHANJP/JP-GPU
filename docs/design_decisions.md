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



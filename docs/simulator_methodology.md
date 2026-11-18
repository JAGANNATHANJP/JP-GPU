# Simulator Methodology

## JP-GPU Simulation Framework

### 1. Simulation Levels

JP-GPU implements two distinct simulation levels:

#### Level 1: Functional Simulation

Purpose: Verify correctness of workload execution.

What it models:
- Thread and warp creation from kernel launch parameters.
- Instruction semantics (arithmetic, memory, control flow).
- Memory operations (loads, stores, atomics).
- Branch divergence and reconvergence.
- Barrier synchronization within thread blocks.

What it does NOT model:
- Clock cycles or timing.
- Pipeline stages or latency.
- Resource contention.
- Cache behavior.

Measurement: Output correctness only (comparison against reference results).

#### Level 2: Cycle-Level Performance Simulation

Purpose: Model execution timing and identify performance bottlenecks.

What it models:
- Clock cycle progression.
- Instruction issue and execution latency.
- Pipeline occupancy and hazards (via scoreboard).
- Warp scheduling decisions (policy-dependent).
- Cache hit/miss with realistic latency.
- Memory request queuing and contention.
- Shared memory bank conflicts.
- Register bank conflicts.

What it does NOT model:
- Sub-cycle timing (we use cycle granularity).
- Detailed DRAM timing (tRAS, tCAS, etc.) — we use a flat latency model initially.
- Power consumption.
- Thermal effects.

### 2. Measurement Categories

Every benchmark report must clearly identify measurement source:

| Category | Description | Example |
|----------|-------------|---------|
| **Simulator runtime** | Wall-clock time to run the simulation on the host CPU | "Simulation completed in 3.2 seconds" |
| **Simulated GPU performance** | Performance of the modelled GPU architecture | "Simulated 45,000 cycles at 1500 MHz = 30 µs" |
| **Real hardware performance** | Actual measurement on physical GPU hardware | "Measured 28 µs on RTX 4090 via Nsight Compute" |

These three are **never** conflated.

### 3. Assumptions and Limitations

All modelling assumptions are documented per component. The simulator does not claim cycle accuracy — it aims for reasonable performance trends that capture the effects of architectural changes on workload behavior.

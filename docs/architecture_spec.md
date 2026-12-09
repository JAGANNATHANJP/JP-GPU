# JP-HPC (JP-GPU) Architecture Specification

## Version 1.0 — Locked Baseline HPC GPU Architecture

> *Supersedes the provisional Phase 1 `v0.1` placeholder (`4` SMs, `32` FP32 lanes, `32 GB/s` SDR).*

### 1. Overview

JP-HPC is a custom, configurable datacenter-class GPU architecture designed for HPC workload research (HPC-first, AI-extendable).
The architecture is defined entirely through software models — it is not targeting
semiconductor fabrication, VLSI physical design, or RTL implementation.

### 2. Architecture Block Diagram

```text
Host CPU
    │
    ▼
┌──────────────────────────────────────────┐
│          GPU Command Interface           │
└───────────────────┬──────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────┐
│   Global Work Distributor (4 GPCs)       │
│   4 GPC × 2 TPC/GPC × 4 SM/TPC = 32 SMs  │
└──────┬────────────┬────────────┬─────────┘
       │            │            │
       ▼            ▼            ▼
┌──────────────────────────────────────────┐
│ SM 0 .. SM 31 (identical per-SM layout)  │
│  • 4 Warp Schedulers (1 issue/cycle ea.) │
│  • 64 FP32 (2×32) | 32 FP64 | 32 INT32   │
│  • 65,536 × 32-bit Register File (256KB) │
│  • 64 KB Shared Mem | 128 KB L1 (8-way)  │
└───────────────────┬──────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────┐
│          On-chip Crossbar Interconnect   │  ← 512 B/cycle (768 GB/s @ 1.5 GHz), 5-cycle lat.
└───────────────────┬──────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────┐
│    Shared L2 Cache (8 MiB, 8 Partitions) │  ← 16-way, 128 B lines, 1 MiB/partition
└──────┬──────┬──────┬──────┬──────┬───────┘
       │      │      │      │      │
       ▼      ▼      ▼      ▼      ▼
    ┌────┐ ┌────┐ ┌────┐       ┌────┐
    │MC 0│ │MC 1│ │MC 2│  ...  │MC 7│       ← 8 Memory Controllers (256-bit @ 1.0 GHz DDR)
    └──┬─┘ └──┬─┘ └──┬─┘       └──┬─┘
       │      │      │            │
       ▼      ▼      ▼            ▼
┌──────────────────────────────────────────┐
│     Global Memory (DRAM — 512 GB/s)      │
└──────────────────────────────────────────┘
```

### 3. Locked Configuration (v1.0)

| Parameter                        | Reference (`32` SMs) | Fast-Sim Preset (`8` SMs) |
|----------------------------------|----------------------|---------------------------|
| Hierarchy (`GPC × TPC × SM`)     | `4 × 2 × 4` (`32` SMs) | `2 × 2 × 2` (`8` SMs)   |
| Warp size                        | `32` threads         | `32` threads              |
| Warp schedulers per SM           | `4` (`1` issue/cycle ea.) | `4` (`1` issue/cycle ea.) |
| Max resident warps per SM        | `32` (`1,024` threads) | `32` (`1,024` threads)  |
| FP32 execution lanes per SM      | `64` (`2 × 32`-lane ports, $\text{II}=1$) | `64` |
| FP64 execution lanes per SM      | `32` (`1 × 32`-lane port, $\text{II}=1$)  | `32` (`1:2` FP64/FP32) |
| INT32 execution lanes per SM     | `32` (`1 × 32`-lane port, $\text{II}=1$)  | `32` |
| Pipeline depth                   | `6` stages           | `6` stages                |
| Registers per SM                 | `65,536 × 32-bit` (`256 KiB`) | `65,536 × 32-bit` |
| Shared memory per SM             | `64 KB` (`32` banks × `4 B`) | `64 KB`           |
| L1 cache per SM                  | `128 KB`, `8`-way (`128` sets) | `128 KB`, `8`-way |
| Shared L2 cache                  | `8,192 KB` (`8 MiB`), `16`-way, `8` parts | `8,192 KB` (`8 MiB`) |
| Memory controllers               | `8` (`256`-bit DDR)  | `8` (`256`-bit DDR)       |
| DRAM latency                     | `200` cycles         | `200` cycles              |
| Core clock                       | `1500 MHz` (`1.5 GHz`) | `1500 MHz` (`1.5 GHz`)  |
| Memory clock                     | `1000 MHz` (`1.0 GHz`, DDR `2×`) | `1000 MHz` (DDR `2×`) |
| Crossbar interconnect            | `512 B/cycle` (`768 GB/s`), `5`-cy lat. | `512 B/cycle`, `5`-cy lat. |

All parameters are configurable through `config/gpu_config.json` (and `config/gpu_config_fast_sim.json`).

### 4. Subsystem Specifications

#### 4.1 Compute Unit (SM)

Each SM contains:
- `4` warp schedulers, each issuing `1` ready warp instruction per cycle (`4` warps/cycle SM issue)
- `64` FP32 execution lanes (`2 × 32`-lane ports, $\text{II} = 1\text{ cycle/warp}$)
- `32` FP64 execution lanes (`1 × 32`-lane port, $\text{II} = 1\text{ cycle/warp}$, achieving `1:2` FP64/FP32 throughput)
- `32` INT32 execution lanes (`1 × 32`-lane port, $\text{II} = 1\text{ cycle/warp}$)
- A `6`-stage execution pipeline
- A `65,536`-entry × `32`-bit register file (`256 KiB/SM`, `8 MiB/GPU`; max `64` registers/thread at `100%` occupancy of `32` warps)
- `64 KB` shared memory with `32` banks (`2 MiB/GPU`)
- `128 KB` L1 cache (`8`-way, `128 B` lines, `128` sets; `4 MiB/GPU`)

Occupancy is limited by: hardware block slots, warp slots (`32`), register pressure, and shared memory usage.

#### 4.2 Thread Execution Model

- Threads are grouped into warps of 32 (configurable).
- Warps are grouped into thread blocks.
- Thread blocks are assigned to SMs by the global work distributor.
- SIMT execution: all threads in a warp execute the same instruction.
- Branch divergence serializes divergent paths using active masks.

#### 4.3 Warp Scheduling

Supported policies (selectable via configuration):
- **Round-robin**: Cycle through warps in fixed order.
- **Greedy (GTO)**: Favor the most recently issued warp until it stalls.
- **Two-level**: Partition warps into active and pending groups.

#### 4.4 Memory Hierarchy

- **Shared Memory**: Per-SM, `64 KB`, banked (`32` banks × `4 B`), `1`-cycle latency.
- **L1 Cache**: Per-SM, `128 KB`, `8`-way, `128 B` lines (`128` sets), LRU, `1`-cycle hit.
- **L2 Cache**: Shared, `8 MiB` (`8,192 KB`), `16`-way, `128 B` lines (`4,096` sets), `8` partitions (`1 MiB/partition`, `256 KB/SM`), LRU, `10`-cycle hit.
- **Global Memory**: DRAM model, `200`-cycle latency, `8` memory controllers (`256`-bit @ `1.0 GHz` DDR = `512 GB/s`).

#### 4.5 Interconnect

Crossbar interconnect between SMs and L2 partitions.
- Bandwidth: `512 bytes/cycle` (`768 GB/s` at `1.5 GHz`, `1.5×` DRAM headroom)
- Latency: `5` cycles

### 5. Architectural Clarifications & Microarchitectural Invariants

#### 5.1 Memory Bandwidth Calculation
The `v1.0` peak DRAM bandwidth of **512 GB/s** is derived from:
$$\text{Peak Bandwidth} = N_{\text{controllers}} \times \left(\frac{\text{Bus Width in bits}}{8}\right) \times f_{\text{mem}} \times \text{transfers\_per\_clock}$$
With $N_{\text{controllers}} = 8$, $\text{Bus Width} = 256\text{ bits}$ (`32 bytes` per controller), $f_{\text{mem}} = 1000\text{ MHz} = 1.0\text{ GHz}$, and Double Data Rate ($\text{transfers\_per\_clock} = 2$):
$$\text{Peak Bandwidth} = 8 \times 32\text{ B} \times 1.0\text{ GHz} \times 2 = \mathbf{512.0\text{ GB/s}}$$

#### 5.2 FP32 & FP64 Throughput vs. FMA FLOP Throughput (`32` SMs @ `1.5 GHz`)
- **FP32 Single-Operation Peak (ADD / MUL):**
  $$\text{Throughput}_{\text{FP32}} = 32 \times 64 \times 1.5\text{ GHz} \times 1 = 3,072\text{ GFLOP/s}\ (\mathbf{3.072\text{ TFLOP/s}})$$
- **FP32 Fused Multiply-Add Peak (FMA, `2` ops/lane/cycle):**
  $$\text{Throughput}_{\text{FP32, FMA}} = 32 \times 64 \times 1.5\text{ GHz} \times 2 = 6,144\text{ GFLOP/s}\ (\mathbf{6.144\text{ TFLOP/s}})$$
- **FP64 Single-Operation Peak & FMA Peak (`1:2` Ratio):**
  $$\text{Throughput}_{\text{FP64}} = 32 \times 32 \times 1.5\text{ GHz} \times 1 = 1,536\text{ GFLOP/s}\ (\mathbf{1.536\text{ TFLOP/s}})$$
  $$\text{Throughput}_{\text{FP64, FMA}} = 32 \times 32 \times 1.5\text{ GHz} \times 2 = 3,072\text{ GFLOP/s}\ (\mathbf{3.072\text{ TFLOP/s}})$$
- **Roofline Ridge Points ($I_{\text{ridge}}$ at `512 GB/s`):**
  - FP32 FMA ridge point: $I_{\text{ridge, FP32 FMA}} = \dfrac{6,144\text{ GFLOP/s}}{512\text{ GB/s}} = \mathbf{12.0\text{ FLOP/byte}}$.
  - FP64 FMA ridge point: $I_{\text{ridge, FP64 FMA}} = \dfrac{3,072\text{ GFLOP/s}}{512\text{ GB/s}} = \mathbf{6.0\text{ FLOP/byte}}$.

#### 5.3 The 6-Stage Pipeline Specification
The baseline pipeline depth of 6 stages is defined as:
1. **F (Fetch):** Fetch the next JP-ISA instruction for the selected warp from the kernel instruction store.
2. **D (Decode):** Decode opcode, identify source/destination register indices, determine instruction class (ALU, Memory, Control).
3. **S (Schedule / Scoreboard):** Check data dependencies and resource availability. Stalls here if source registers are pending writeback from earlier instructions or execution units are busy.
4. **R (Operand Read):** Read source register operands from the Register File into execution lane input latches.
5. **X (Execute):** SIMT execution across active lanes (ALU execution, address generation, or branch target calculation).
6. **W (Writeback):** Write destination register results back to the Register File and clear the scoreboard lock.

#### 5.4 Instruction Latency vs. Issue Throughput
- **Issue Throughput (Reciprocal Throughput):** The number of cycles between consecutive instruction issues to the same functional unit. For fully pipelined FP32/INT32 execution units, throughput is **1 cycle** (one warp instruction issued per cycle per scheduler when lanes are free).
- **Execution Latency:** The number of elapsed cycles from instruction issue to result availability in writeback:
  - Single-cycle ALU / INT instructions: Latency = 1 to 2 cycles.
  - Pipelined FP32 / FMA: Latency = 4 to 6 cycles.
  - Shared Memory access: 1 cycle hit (plus bank conflict penalties).
  - L1 Cache hit: 1 cycle.
  - L2 Cache hit: 10 cycles.
  - DRAM Global Memory access: $\ge 200$ cycles.
A 6-stage pipeline structure models the structural propagation delay, but instructions with long execution latencies (such as memory loads) spend additional cycles in wait states tracked by the scoreboard without stalling independent warps.

### 6. Design Assumptions and Limitations

- This is a software model, not a hardware design.
- Cycle-level timing is approximate; we do not claim cycle accuracy.
- Pipeline hazard handling is simplified (scoreboard-based).
- Memory controller contention uses a queuing model, not a detailed DRAM timing model.
- All modelling assumptions will be documented per component.

### 6. Development Phases

1. Architecture specification and environment setup ← **current**
2. Configurable GPU architecture representation
3. Functional execution model
4. Threads, warps and compute units
5. Instruction execution and pipelines
6. Warp scheduler and dependency management
7. Register file and shared memory
8. L1/L2 cache and DRAM model
9. Cycle-level simulator
10. HPC workloads and correctness testing
11. Performance profiling and optimization
12. Multi-compute-unit scaling and interconnect
13. Advanced experimentation (AI compute, matrix engines)
14. Comparative evaluation and research-quality benchmarking

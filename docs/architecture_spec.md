# JP-GPU Architecture Specification

## Version 0.1 — Baseline HPC GPU Architecture

### 1. Overview

JP-GPU is a custom, configurable GPU architecture designed for HPC workload research.
The architecture is defined entirely through software models — it is not targeting
semiconductor fabrication, VLSI physical design, or RTL implementation.

### 2. Architecture Block Diagram

```
Host CPU
    │
    ▼
┌──────────────────────────────────┐
│     GPU Command Interface        │
└──────────┬───────────────────────┘
           │
           ▼
┌──────────────────────────────────┐
│     Global Work Distributor      │
└──┬───────┬───────┬───────┬───────┘
   │       │       │       │
   ▼       ▼       ▼       ▼
┌──────┐┌──────┐┌──────┐┌──────┐
│ SM 0 ││ SM 1 ││ SM 2 ││ SM 3 │    ← Compute Units
│      ││      ││      ││      │
│ Warp ││ Warp ││ Warp ││ Warp │    ← Warp Schedulers
│ Sched││ Sched││ Sched││ Sched│
│      ││      ││      ││      │
│ Exec ││ Exec ││ Exec ││ Exec │    ← Execution Pipelines
│ Pipes││ Pipes││ Pipes││ Pipes│
│      ││      ││      ││      │
│ RegF ││ RegF ││ RegF ││ RegF │    ← Register Files
│      ││      ││      ││      │
│ SMem ││ SMem ││ SMem ││ SMem │    ← Shared Memory
│  L1  ││  L1  ││  L1  ││  L1  │    ← L1 Cache
└──┬───┘└──┬───┘└──┬───┘└──┬───┘
   │       │       │       │
   ▼       ▼       ▼       ▼
┌──────────────────────────────────┐
│       On-chip Interconnect       │   ← Crossbar / NoC
└──────────┬───────────────────────┘
           │
           ▼
┌──────────────────────────────────┐
│          Shared L2 Cache         │
└──────────┬───────┬───────────────┘
           │       │
           ▼       ▼
       ┌──────┐┌──────┐
       │ MC 0 ││ MC 1 │               ← Memory Controllers
       └──┬───┘└──┬───┘
          │       │
          ▼       ▼
┌──────────────────────────────────┐
│        Global Memory (DRAM)      │
└──────────────────────────────────┘
```

### 3. Baseline Configuration (v0.1)

| Parameter                        | Value       |
|----------------------------------|-------------|
| Compute units (SMs)              | 4           |
| Warp size                        | 32 threads  |
| Warp schedulers per SM           | 2           |
| Max resident warps per SM        | 16          |
| FP32 execution lanes per SM      | 32          |
| INT32 execution lanes per SM     | 32          |
| Pipeline depth                   | 6 stages    |
| Registers per SM                 | 65,536 × 32-bit |
| Shared memory per SM             | 64 KB       |
| L1 cache per SM                  | 32 KB, 4-way |
| Shared L2 cache                  | 512 KB, 8-way |
| Memory controllers               | 2           |
| DRAM latency                     | 200 cycles  |
| Core clock                       | 1500 MHz    |
| Memory clock                     | 1000 MHz    |

All parameters are configurable through `config/gpu_config.json`.

### 4. Subsystem Specifications

#### 4.1 Compute Unit (SM)

Each SM contains:
- 2 warp schedulers, each selecting one ready warp per cycle
- 32 FP32 execution lanes (1 warp-width of FP32 throughput per cycle)
- 32 INT32 execution lanes
- A 6-stage execution pipeline
- A 65,536-entry × 32-bit register file
- 64 KB shared memory with 32 banks
- 32 KB L1 cache

Occupancy is limited by: register pressure, shared memory usage, and max warps.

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

- **Shared Memory**: Per-SM, banked (32 banks × 4B), 1-cycle latency.
- **L1 Cache**: Per-SM, 32KB, 4-way, 128B lines, LRU, 1-cycle hit.
- **L2 Cache**: Shared, 512KB, 8-way, 128B lines, LRU, 10-cycle hit.
- **Global Memory**: DRAM model, 200-cycle latency, 2 memory controllers.

#### 4.5 Interconnect

Crossbar interconnect between SMs and L2 partitions.
- Bandwidth: 64 bytes/cycle
- Latency: 5 cycles

### 5. Design Assumptions and Limitations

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

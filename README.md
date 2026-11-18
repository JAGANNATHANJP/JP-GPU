# JP-GPU

**Custom HPC GPU Architecture Design, Microarchitecture Simulation and Performance Optimization**

## Overview

JP-GPU is a research project to design, implement, simulate, benchmark and optimize a custom GPU architecture at the system and microarchitecture levels.

The project produces:

1. A custom GPU architectural specification with configurable parameters.
2. A working architecture simulator (functional and cycle-level).
3. HPC workload implementations with correctness verification.
4. Reproducible performance benchmarks.
5. Architectural optimization experiments with controlled methodology.

## Architecture

JP-GPU models a complete GPU pipeline:

- **Compute Units (SMs)** — Configurable SIMT execution units with warp schedulers, execution pipelines, and register files.
- **Memory Hierarchy** — Shared memory, L1 cache, shared L2 cache, memory controllers, and global DRAM model.
- **Thread Execution** — Warps, thread blocks, active masks, branch divergence, and synchronization.
- **Warp Scheduling** — Round-robin, greedy, and two-level scheduling with dependency tracking.
- **On-chip Interconnect** — Configurable communication model between compute units and shared resources.

## Building

```bash
cd JP-GPU
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

## Running

```bash
./build/jp-gpu --config config/gpu_config.json
```

## Testing

```bash
cd build && ctest --output-on-failure
```

## Project Status

- [x] Phase 1: Architecture specification and environment setup
- [ ] Phase 2: Configurable GPU architecture representation
- [ ] Phase 3: Functional execution model
- [ ] Phase 4–14: See docs/architecture_spec.md

## Technology

- C++20, CMake, GCC 13+
- Python 3 (NumPy, Pandas, Matplotlib) for analysis
- WSL2 / Ubuntu

## License

Research project — not for redistribution.

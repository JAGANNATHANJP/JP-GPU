# JP-GPU — Agent Instructions

## Project Identity

JP-GPU: Custom HPC GPU Architecture Design, Microarchitecture Simulation and Performance Optimization.

## Development Environment

- **Language**: C++20, compiled with GCC 13+ on WSL2/Ubuntu
- **Build system**: CMake 3.20+
- **Testing**: Google Test
- **Analysis**: Python 3 with NumPy, Pandas, Matplotlib
- **Configuration**: nlohmann/json

## Project Structure

- `config/` — Architecture configuration JSON
- `include/` — Public headers organized by subsystem
- `src/` — Implementation organized by subsystem
- `tests/` — Unit and integration tests
- `workloads/` — HPC benchmark implementations
- `benchmarks/` — Benchmark runners
- `docs/` — Architecture spec, methodology, design decisions
- `scripts/` — Analysis and automation scripts
- `results/` — Benchmark output data

## Engineering Rules

1. All architecture parameters come from `config/gpu_config.json` — never hardcode.
2. Validate configuration at load time — fail fast on invalid parameters.
3. Every subsystem must be unit-testable in isolation.
4. Never present simulated performance as hardware benchmarks.
5. Document all modelling assumptions and limitations.
6. One major variable per optimization experiment.
7. Keep the project buildable after every change.

## Build Instructions

```bash
cd /home/jpjag/JP-GPU
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)
ctest --output-on-failure
```

#pragma once
/// @file execution_pipeline.hpp
/// @brief SM execution pipeline ports, initiation intervals (II), and instruction latencies.

#include "architecture/gpu_config.hpp"
#include "compute/instruction.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace jpgpu {

/// Configurable per-pipeline execution latencies (cycles).
struct PipelineLatencies {
    uint32_t int32_cycles      = 2;
    uint32_t fp32_cycles       = 6;
    uint32_t fp64_cycles       = 8;
    uint32_t shared_mem_cycles = 1;
    uint32_t global_mem_cycles = 200;
    uint32_t control_cycles    = 1;

    [[nodiscard]] static PipelineLatencies from_config(const GPUConfig& config) noexcept;
};

/// Single type-segregated pipeline resource pool (with 1+ warp dispatch ports and II).
class PipelinePortPool {
public:
    PipelinePortPool(uint32_t num_ports, uint32_t initiation_interval);

    [[nodiscard]] uint32_t num_ports() const noexcept {
        return static_cast<uint32_t>(port_free_cycle_.size());
    }
    [[nodiscard]] uint32_t initiation_interval() const noexcept { return ii_; }
    [[nodiscard]] uint64_t accepted_count() const noexcept { return accepted_count_; }
    [[nodiscard]] uint64_t busy_port_cycles() const noexcept { return busy_port_cycles_; }

    /// Non-mutating check whether at least one port is free at `cycle`.
    [[nodiscard]] bool can_accept(uint64_t cycle) const noexcept;

    /// Attempt to admit one warp instruction at `cycle`.
    /// Returns true and marks the selected port busy for `ii_` cycles if free.
    [[nodiscard]] bool try_accept(uint64_t cycle);

    void reset() noexcept;

private:
    uint32_t ii_ = 1;
    std::vector<uint64_t> port_free_cycle_;
    uint64_t accepted_count_ = 0;
    uint64_t busy_port_cycles_ = 0;
};

/// Aggregates all 5 SM execution pipeline pools derived from GPUConfig.
class SMExecutionPipelines {
public:
    explicit SMExecutionPipelines(const GPUConfig& config,
                                  std::optional<PipelineLatencies> latencies_override = std::nullopt);

    [[nodiscard]] bool can_accept(ExecPipeline pipe, uint64_t cycle) const noexcept;
    [[nodiscard]] bool try_accept(ExecPipeline pipe, uint64_t cycle);
    [[nodiscard]] uint32_t latency_for(const Instruction& inst) const noexcept;
    [[nodiscard]] bool is_long_latency(const Instruction& inst) const noexcept;

    [[nodiscard]] const PipelinePortPool& pool(ExecPipeline pipe) const noexcept;
    void reset() noexcept;

private:
    PipelineLatencies latencies_;
    std::array<PipelinePortPool, 5> pools_;
};

} // namespace jpgpu

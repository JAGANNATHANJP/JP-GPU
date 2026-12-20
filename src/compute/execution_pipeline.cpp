/// @file execution_pipeline.cpp
/// @brief Implementation of SM pipeline port acceptance, II modeling, and latencies.

#include "compute/execution_pipeline.hpp"

#include <algorithm>

namespace jpgpu {

namespace {

size_t pipe_index(ExecPipeline pipe) noexcept {
    switch (pipe) {
        case ExecPipeline::INT32:   return 0;
        case ExecPipeline::FP32:    return 1;
        case ExecPipeline::FP64:    return 2;
        case ExecPipeline::MEM:     return 3;
        case ExecPipeline::CONTROL: return 4;
    }
    return 4;
}

PipelinePortPool make_pool_from_lanes(uint32_t lanes, uint32_t warp_size) {
    if (lanes >= warp_size) {
        const uint32_t ports = std::max(1u, lanes / warp_size);
        return PipelinePortPool(ports, 1u);
    }
    // Narrow pipeline: II = ceil(warp_size / lanes), 1 shared port.
    const uint32_t ii = (warp_size + lanes - 1u) / lanes;
    return PipelinePortPool(1u, ii);
}

} // namespace

PipelineLatencies PipelineLatencies::from_config(const GPUConfig& config) noexcept {
    PipelineLatencies lat;
    lat.int32_cycles = 2u;
    lat.fp32_cycles = std::max(1u, config.compute.pipeline_depth);
    lat.fp64_cycles = lat.fp32_cycles + 2u;
    lat.shared_mem_cycles = std::max(1u, config.shared_memory.access_latency_cycles);
    lat.global_mem_cycles = std::max(1u, config.global_memory.dram_latency_cycles);
    lat.control_cycles = 1u;
    return lat;
}

PipelinePortPool::PipelinePortPool(uint32_t num_ports, uint32_t initiation_interval)
    : ii_(std::max(1u, initiation_interval))
    , port_free_cycle_(std::max(1u, num_ports), 0ULL)
{
}

bool PipelinePortPool::can_accept(uint64_t cycle) const noexcept {
    for (uint64_t free_at : port_free_cycle_) {
        if (free_at <= cycle) {
            return true;
        }
    }
    return false;
}

bool PipelinePortPool::try_accept(uint64_t cycle) {
    for (uint64_t& free_at : port_free_cycle_) {
        if (free_at <= cycle) {
            free_at = cycle + ii_;
            ++accepted_count_;
            busy_port_cycles_ += ii_;
            return true;
        }
    }
    return false;
}

void PipelinePortPool::reset() noexcept {
    std::fill(port_free_cycle_.begin(), port_free_cycle_.end(), 0ULL);
    accepted_count_ = 0;
    busy_port_cycles_ = 0;
}

SMExecutionPipelines::SMExecutionPipelines(const GPUConfig& config,
                                           std::optional<PipelineLatencies> latencies_override)
    : latencies_(latencies_override.value_or(PipelineLatencies::from_config(config)))
    , pools_{
          make_pool_from_lanes(config.compute.int32_lanes_per_sm, config.compute.warp_size),
          make_pool_from_lanes(config.compute.fp32_lanes_per_sm, config.compute.warp_size),
          make_pool_from_lanes(config.compute.fp64_lanes_per_sm, config.compute.warp_size),
          PipelinePortPool(1u, 1u),
          PipelinePortPool(std::max(1u, config.compute.warp_schedulers_per_sm), 1u)
      }
{
}

bool SMExecutionPipelines::can_accept(ExecPipeline pipe, uint64_t cycle) const noexcept {
    return pools_[pipe_index(pipe)].can_accept(cycle);
}

bool SMExecutionPipelines::try_accept(ExecPipeline pipe, uint64_t cycle) {
    return pools_[pipe_index(pipe)].try_accept(cycle);
}

uint32_t SMExecutionPipelines::latency_for(const Instruction& inst) const noexcept {
    switch (inst.opcode) {
        case Opcode::LD_GLOBAL_I32:
        case Opcode::LD_GLOBAL_F32:
        case Opcode::LD_GLOBAL_F64:
        case Opcode::ST_GLOBAL_I32:
        case Opcode::ST_GLOBAL_F32:
        case Opcode::ST_GLOBAL_F64:
            return latencies_.global_mem_cycles;

        case Opcode::LD_SHARED_F32:
        case Opcode::ST_SHARED_F32:
        case Opcode::LD_SHARED_F64:
        case Opcode::ST_SHARED_F64:
            return latencies_.shared_mem_cycles;

        default:
            break;
    }

    switch (inst.pipeline()) {
        case ExecPipeline::INT32:   return latencies_.int32_cycles;
        case ExecPipeline::FP32:    return latencies_.fp32_cycles;
        case ExecPipeline::FP64:    return latencies_.fp64_cycles;
        case ExecPipeline::MEM:     return latencies_.global_mem_cycles;
        case ExecPipeline::CONTROL: return latencies_.control_cycles;
    }
    return 1u;
}

bool SMExecutionPipelines::is_long_latency(const Instruction& inst) const noexcept {
    switch (inst.opcode) {
        case Opcode::LD_GLOBAL_I32:
        case Opcode::LD_GLOBAL_F32:
        case Opcode::LD_GLOBAL_F64:
        case Opcode::CP_ASYNC_WAIT:
        case Opcode::ATOM_ADD_U32:
        case Opcode::ATOM_ADD_F32:
        case Opcode::ATOM_MIN_U32:
        case Opcode::ATOM_CAS_U32:
            return true;
        default:
            return false;
    }
}

const PipelinePortPool& SMExecutionPipelines::pool(ExecPipeline pipe) const noexcept {
    return pools_[pipe_index(pipe)];
}

void SMExecutionPipelines::reset() noexcept {
    for (auto& p : pools_) {
        p.reset();
    }
}

} // namespace jpgpu

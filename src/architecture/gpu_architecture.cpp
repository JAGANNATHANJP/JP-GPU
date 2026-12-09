/// @file gpu_architecture.cpp
/// @brief Implementation of the top-level GPU architecture container.

#include "architecture/gpu_architecture.hpp"

#include <iostream>
#include <sstream>

namespace jpgpu {

GPUArchitecture::GPUArchitecture(const std::filesystem::path& config_path)
    : config_(GPUConfig::load_from_file(config_path))
{
}

GPUArchitecture::GPUArchitecture(GPUConfig config)
    : config_(std::move(config))
{
    config_.validate();
}

void GPUArchitecture::print_summary() const {
    config_.print_summary();

    // Derived architectural properties.
    const auto& c = config_.compute;
    const auto& r = config_.register_file;

    uint32_t total_threads = c.num_compute_units * c.max_warps_per_sm * c.warp_size;
    uint32_t total_fp32_lanes = c.num_compute_units * c.fp32_lanes_per_sm;
    uint32_t total_fp64_lanes = c.num_compute_units * c.fp64_lanes_per_sm;
    uint32_t total_registers = c.num_compute_units * r.registers_per_sm;

    // Max occupancy-limited registers per thread.
    uint32_t regs_per_thread_at_full_occupancy =
        r.registers_per_sm / (c.max_warps_per_sm * c.warp_size);

    std::cout << "\n--- Derived Properties ----------------------------------------\n";
    std::cout << "  Total max concurrent threads:    " << total_threads << "\n";
    std::cout << "  Total FP32 lanes:                " << total_fp32_lanes << "\n";
    std::cout << "  Total FP64 lanes:                " << total_fp64_lanes << "\n";
    std::cout << "  Total registers:                 " << total_registers << "\n";
    std::cout << "  Regs/thread at full occupancy:   " << regs_per_thread_at_full_occupancy << "\n";

    // Peak theoretical throughput at core clock (1 FLOP/lane/cycle for ADD/MUL; 2x for FMA).
    double peak_fp32_non_fma = static_cast<double>(total_fp32_lanes) *
                                 config_.clock.core_clock_mhz * 1e6 / 1e9;
    double peak_fp32_fma     = 2.0 * peak_fp32_non_fma;
    double peak_fp64_non_fma = static_cast<double>(total_fp64_lanes) *
                                 config_.clock.core_clock_mhz * 1e6 / 1e9;
    double peak_fp64_fma     = 2.0 * peak_fp64_non_fma;
    std::cout << "  Peak FP32 (1 op/lane/cy, GFLOP/s): " << peak_fp32_non_fma << "\n";
    std::cout << "  Peak FP32 (FMA 2 ops/cy, GFLOP/s): " << peak_fp32_fma << "\n";
    std::cout << "  Peak FP64 (1 op/lane/cy, GFLOP/s): " << peak_fp64_non_fma << "\n";
    std::cout << "  Peak FP64 (FMA 2 ops/cy, GFLOP/s): " << peak_fp64_fma << "\n";

    // Peak memory bandwidth (transfers_per_clock * bus_width_bytes * memory_clock * controllers).
    double peak_bw_gbs = static_cast<double>(config_.global_memory.num_memory_controllers) *
                         (static_cast<double>(config_.global_memory.memory_bus_width_bits) / 8.0) *
                         config_.clock.memory_clock_mhz * 1e6 / 1e9 *
                         static_cast<double>(config_.global_memory.transfers_per_clock);
    std::cout << "  Peak memory bandwidth (GB/s):      " << peak_bw_gbs << "\n";

    // Arithmetic intensity at roofline ridge points (FMA peak / memory bandwidth).
    if (peak_bw_gbs > 0) {
        double ridge_fp32 = peak_fp32_fma / peak_bw_gbs;
        double ridge_fp64 = peak_fp64_fma / peak_bw_gbs;
        std::cout << "  Roofline ridge FP32 (FMA, FLOP/B): " << ridge_fp32 << "\n";
        std::cout << "  Roofline ridge FP64 (FMA, FLOP/B): " << ridge_fp64 << "\n";
    }

    std::cout << "================================================================\n";
}

std::string GPUArchitecture::id_string() const {
    std::ostringstream oss;
    oss << config_.name << " v" << config_.version
        << " [" << config_.compute.num_compute_units << " SMs ("
        << config_.compute.num_gpcs << "x" << config_.compute.tpcs_per_gpc << "x"
        << config_.compute.sms_per_tpc << "), "
        << config_.compute.fp32_lanes_per_sm << " FP32 / "
        << config_.compute.fp64_lanes_per_sm << " FP64/SM, "
        << config_.clock.core_clock_mhz << " MHz]";
    return oss.str();
}

} // namespace jpgpu

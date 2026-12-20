#pragma once
/// @file gpu_config.hpp
/// @brief Centralized GPU architecture configuration.
///
/// All architectural parameters are loaded from a single JSON file.
/// No component should hardcode architecture parameters.

#include <cstdint>
#include <string>
#include <filesystem>

namespace jpgpu {

/// Compute-unit / SM configuration.
struct ComputeConfig {
    uint32_t num_gpcs                  = 4;
    uint32_t tpcs_per_gpc              = 2;
    uint32_t sms_per_tpc               = 4;
    uint32_t num_compute_units         = 32;
    uint32_t warp_size                 = 32;
    uint32_t max_warps_per_sm          = 32;
    uint32_t max_thread_blocks_per_sm  = 8;
    uint32_t max_threads_per_thread_block = 512;
    uint32_t warp_schedulers_per_sm    = 4;
    uint32_t fp32_lanes_per_sm         = 64;
    uint32_t fp64_lanes_per_sm         = 32;
    uint32_t int32_lanes_per_sm        = 32;
    uint32_t pipeline_depth            = 6;
    uint32_t instruction_issue_width   = 1;
};

/// Register-file configuration.
struct RegisterFileConfig {
    uint32_t registers_per_sm          = 65536;
    uint32_t register_width_bits       = 32;
    uint32_t max_registers_per_thread  = 255;
    uint32_t num_banks                 = 4;
    uint32_t bank_access_latency_cycles = 1;
    bool     bank_conflicts_enabled     = false;
};

/// Shared-memory configuration.
struct SharedMemoryConfig {
    uint32_t size_kb                   = 64;
    uint32_t num_banks                 = 32;
    uint32_t bank_width_bytes          = 4;
    uint32_t access_latency_cycles     = 1;
    uint32_t bank_conflict_penalty_cycles = 1;
};

/// L1-cache configuration.
struct L1CacheConfig {
    uint32_t    size_kb                = 128;
    uint32_t    line_size_bytes        = 128;
    uint32_t    associativity          = 8;
    uint32_t    hit_latency_cycles     = 1;
    uint32_t    miss_penalty_cycles    = 10;
    std::string replacement_policy     = "LRU";
    std::string write_policy           = "write_back";
    bool        mshr_enabled           = false;
    uint32_t    mshr_entries           = 32;
    bool        unified_l1_shared_enabled = false;
    uint32_t    unified_sram_size_kb      = 256;
};

/// L2-cache configuration.
struct L2CacheConfig {
    uint32_t    size_kb                = 8192;
    uint32_t    line_size_bytes        = 128;
    uint32_t    associativity          = 16;
    uint32_t    hit_latency_cycles     = 10;
    uint32_t    miss_penalty_cycles    = 100;
    std::string replacement_policy     = "LRU";
    std::string write_policy           = "write_back";
    uint32_t    num_partitions         = 8;
    bool        mshr_enabled           = false;
    uint32_t    mshr_entries_per_partition = 64;
};

/// Global-memory / DRAM configuration.
struct GlobalMemoryConfig {
    uint32_t size_mb                   = 4096;
    uint32_t num_memory_controllers    = 8;
    uint32_t dram_latency_cycles       = 200;
    uint32_t memory_bus_width_bits     = 256;
    uint32_t transfers_per_clock       = 2;
    uint32_t max_outstanding_requests_per_mc = 32;
    uint32_t transaction_size_bytes    = 32;
    bool     coalescing_enabled        = true;
    bool     row_buffer_enabled        = false;
    uint32_t banks_per_mc              = 16;
    uint32_t row_size_bytes            = 2048;
    uint32_t dram_base_latency_cycles  = 156;
    uint32_t t_cas_cycles              = 22;
    uint32_t t_rcd_cycles              = 22;
    uint32_t t_rp_cycles               = 22;
    uint32_t rw_turnaround_cycles      = 6;
};

/// On-chip interconnect configuration.
struct InterconnectConfig {
    std::string type                   = "crossbar";
    uint32_t    bandwidth_bytes_per_cycle = 512;
    uint32_t    latency_cycles         = 5;
};

/// Clock configuration.
struct ClockConfig {
    uint32_t core_clock_mhz            = 1500;
    uint32_t memory_clock_mhz          = 1000;
};

/// Warp-scheduler configuration.
struct SchedulerConfig {
    std::string policy                 = "round_robin";
    uint32_t    issue_rate             = 1;
    bool        scoreboard_enabled     = true;
};

/// Simulation-control parameters.
struct SimulationConfig {
    std::string mode                   = "functional";   // "functional" | "cycle"
    uint64_t    max_cycles             = 1000000;
    bool        trace_enabled          = false;
    std::string stats_output_path      = "results/";
};

/// Top-level GPU configuration — aggregates every subsystem.
struct GPUConfig {
    std::string          name          = "JP-HPC";
    std::string          version       = "1.0";
    std::string          description;

    ComputeConfig        compute;
    RegisterFileConfig   register_file;
    SharedMemoryConfig   shared_memory;
    L1CacheConfig        l1_cache;
    L2CacheConfig        l2_cache;
    GlobalMemoryConfig   global_memory;
    InterconnectConfig   interconnect;
    ClockConfig          clock;
    SchedulerConfig      scheduler;
    SimulationConfig     simulation;

    /// Load configuration from a JSON file.
    /// Throws std::runtime_error on parse or validation failure.
    static GPUConfig load_from_file(const std::filesystem::path& path);

    /// Validate that all parameter values are within sensible bounds.
    /// Throws std::runtime_error describing the first violation found.
    void validate() const;

    /// Print a human-readable summary to stdout.
    void print_summary() const;
};

} // namespace jpgpu

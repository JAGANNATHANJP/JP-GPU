/// @file gpu_config.cpp
/// @brief Implementation of GPU configuration loading, validation, and display.

#include "architecture/gpu_config.hpp"

#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <sstream>

using json = nlohmann::json;

namespace jpgpu {

// ---------------------------------------------------------------------------
// Helper: read a JSON value with a default fallback
// ---------------------------------------------------------------------------
template <typename T>
static T get_or(const json& j, const std::string& key, const T& default_val) {
    if (j.contains(key)) {
        return j.at(key).get<T>();
    }
    return default_val;
}

// ---------------------------------------------------------------------------
// GPUConfig::load_from_file
// ---------------------------------------------------------------------------
GPUConfig GPUConfig::load_from_file(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("Configuration file not found: " + path.string());
    }

    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open configuration file: " + path.string());
    }

    json root;
    try {
        ifs >> root;
    } catch (const json::parse_error& e) {
        throw std::runtime_error("JSON parse error in " + path.string() + ": " + e.what());
    }

    GPUConfig cfg;

    // --- Architecture identity ---
    if (root.contains("architecture")) {
        const auto& a = root["architecture"];
        cfg.name        = get_or<std::string>(a, "name",        cfg.name);
        cfg.version     = get_or<std::string>(a, "version",     cfg.version);
        cfg.description = get_or<std::string>(a, "description", cfg.description);
    }

    // --- Compute ---
    if (root.contains("compute")) {
        const auto& c = root["compute"];
        cfg.compute.num_gpcs                 = get_or(c, "num_gpcs",                 cfg.compute.num_gpcs);
        cfg.compute.tpcs_per_gpc             = get_or(c, "tpcs_per_gpc",             cfg.compute.tpcs_per_gpc);
        cfg.compute.sms_per_tpc              = get_or(c, "sms_per_tpc",              cfg.compute.sms_per_tpc);
        cfg.compute.num_compute_units        = get_or(c, "num_compute_units",        cfg.compute.num_compute_units);
        cfg.compute.warp_size                = get_or(c, "warp_size",                cfg.compute.warp_size);
        cfg.compute.max_warps_per_sm         = get_or(c, "max_warps_per_sm",         cfg.compute.max_warps_per_sm);
        cfg.compute.max_thread_blocks_per_sm = get_or(c, "max_thread_blocks_per_sm", cfg.compute.max_thread_blocks_per_sm);
        cfg.compute.max_threads_per_thread_block = get_or(c, "max_threads_per_thread_block", cfg.compute.max_threads_per_thread_block);
        cfg.compute.warp_schedulers_per_sm   = get_or(c, "warp_schedulers_per_sm",   cfg.compute.warp_schedulers_per_sm);
        cfg.compute.fp32_lanes_per_sm        = get_or(c, "fp32_lanes_per_sm",        cfg.compute.fp32_lanes_per_sm);
        cfg.compute.fp64_lanes_per_sm        = get_or(c, "fp64_lanes_per_sm",        cfg.compute.fp64_lanes_per_sm);
        cfg.compute.int32_lanes_per_sm       = get_or(c, "int32_lanes_per_sm",       cfg.compute.int32_lanes_per_sm);
        cfg.compute.pipeline_depth           = get_or(c, "pipeline_depth",           cfg.compute.pipeline_depth);
        cfg.compute.instruction_issue_width  = get_or(c, "instruction_issue_width",  cfg.compute.instruction_issue_width);
    }

    // --- Register file ---
    if (root.contains("register_file")) {
        const auto& r = root["register_file"];
        cfg.register_file.registers_per_sm          = get_or(r, "registers_per_sm",          cfg.register_file.registers_per_sm);
        cfg.register_file.register_width_bits       = get_or(r, "register_width_bits",       cfg.register_file.register_width_bits);
        cfg.register_file.max_registers_per_thread  = get_or(r, "max_registers_per_thread",  cfg.register_file.max_registers_per_thread);
        cfg.register_file.num_banks                 = get_or(r, "num_banks",                 cfg.register_file.num_banks);
        cfg.register_file.bank_access_latency_cycles = get_or(r, "bank_access_latency_cycles", cfg.register_file.bank_access_latency_cycles);
        cfg.register_file.bank_conflicts_enabled     = get_or(r, "bank_conflicts_enabled",     cfg.register_file.bank_conflicts_enabled);
    }

    // --- Shared memory ---
    if (root.contains("shared_memory")) {
        const auto& s = root["shared_memory"];
        cfg.shared_memory.size_kb                   = get_or(s, "size_kb",                   cfg.shared_memory.size_kb);
        cfg.shared_memory.num_banks                 = get_or(s, "num_banks",                 cfg.shared_memory.num_banks);
        cfg.shared_memory.bank_width_bytes          = get_or(s, "bank_width_bytes",          cfg.shared_memory.bank_width_bytes);
        cfg.shared_memory.access_latency_cycles     = get_or(s, "access_latency_cycles",     cfg.shared_memory.access_latency_cycles);
        cfg.shared_memory.bank_conflict_penalty_cycles = get_or(s, "bank_conflict_penalty_cycles", cfg.shared_memory.bank_conflict_penalty_cycles);
    }

    // --- L1 cache ---
    if (root.contains("l1_cache")) {
        const auto& l1 = root["l1_cache"];
        cfg.l1_cache.size_kb            = get_or(l1, "size_kb",            cfg.l1_cache.size_kb);
        cfg.l1_cache.line_size_bytes    = get_or(l1, "line_size_bytes",    cfg.l1_cache.line_size_bytes);
        cfg.l1_cache.associativity      = get_or(l1, "associativity",      cfg.l1_cache.associativity);
        cfg.l1_cache.hit_latency_cycles = get_or(l1, "hit_latency_cycles", cfg.l1_cache.hit_latency_cycles);
        cfg.l1_cache.miss_penalty_cycles = get_or(l1, "miss_penalty_cycles", cfg.l1_cache.miss_penalty_cycles);
        cfg.l1_cache.replacement_policy = get_or<std::string>(l1, "replacement_policy", cfg.l1_cache.replacement_policy);
        cfg.l1_cache.write_policy       = get_or<std::string>(l1, "write_policy",       cfg.l1_cache.write_policy);
        cfg.l1_cache.mshr_enabled       = get_or(l1, "mshr_enabled",       cfg.l1_cache.mshr_enabled);
        cfg.l1_cache.mshr_entries       = get_or(l1, "mshr_entries",       cfg.l1_cache.mshr_entries);
        cfg.l1_cache.unified_l1_shared_enabled = get_or(l1, "unified_l1_shared_enabled", cfg.l1_cache.unified_l1_shared_enabled);
        cfg.l1_cache.unified_sram_size_kb      = get_or(l1, "unified_sram_size_kb",      cfg.l1_cache.unified_sram_size_kb);
    }

    // --- L2 cache ---
    if (root.contains("l2_cache")) {
        const auto& l2 = root["l2_cache"];
        cfg.l2_cache.size_kb            = get_or(l2, "size_kb",            cfg.l2_cache.size_kb);
        cfg.l2_cache.line_size_bytes    = get_or(l2, "line_size_bytes",    cfg.l2_cache.line_size_bytes);
        cfg.l2_cache.associativity      = get_or(l2, "associativity",      cfg.l2_cache.associativity);
        cfg.l2_cache.hit_latency_cycles = get_or(l2, "hit_latency_cycles", cfg.l2_cache.hit_latency_cycles);
        cfg.l2_cache.miss_penalty_cycles = get_or(l2, "miss_penalty_cycles", cfg.l2_cache.miss_penalty_cycles);
        cfg.l2_cache.replacement_policy = get_or<std::string>(l2, "replacement_policy", cfg.l2_cache.replacement_policy);
        cfg.l2_cache.write_policy       = get_or<std::string>(l2, "write_policy",       cfg.l2_cache.write_policy);
        cfg.l2_cache.num_partitions     = get_or(l2, "num_partitions",     cfg.l2_cache.num_partitions);
        cfg.l2_cache.mshr_enabled       = get_or(l2, "mshr_enabled",       cfg.l2_cache.mshr_enabled);
        cfg.l2_cache.mshr_entries_per_partition = get_or(l2, "mshr_entries_per_partition", cfg.l2_cache.mshr_entries_per_partition);
    }

    // --- Global memory ---
    if (root.contains("global_memory")) {
        const auto& gm = root["global_memory"];
        cfg.global_memory.size_mb                      = get_or(gm, "size_mb",                      cfg.global_memory.size_mb);
        cfg.global_memory.num_memory_controllers       = get_or(gm, "num_memory_controllers",       cfg.global_memory.num_memory_controllers);
        cfg.global_memory.dram_latency_cycles          = get_or(gm, "dram_latency_cycles",          cfg.global_memory.dram_latency_cycles);
        cfg.global_memory.memory_bus_width_bits        = get_or(gm, "memory_bus_width_bits",        cfg.global_memory.memory_bus_width_bits);
        cfg.global_memory.transfers_per_clock          = get_or(gm, "transfers_per_clock",          cfg.global_memory.transfers_per_clock);
        cfg.global_memory.max_outstanding_requests_per_mc = get_or(gm, "max_outstanding_requests_per_mc", cfg.global_memory.max_outstanding_requests_per_mc);
        cfg.global_memory.transaction_size_bytes        = get_or(gm, "transaction_size_bytes",        cfg.global_memory.transaction_size_bytes);
        cfg.global_memory.coalescing_enabled            = get_or(gm, "coalescing_enabled",            cfg.global_memory.coalescing_enabled);
        cfg.global_memory.row_buffer_enabled            = get_or(gm, "row_buffer_enabled",            cfg.global_memory.row_buffer_enabled);
        cfg.global_memory.banks_per_mc                  = get_or(gm, "banks_per_mc",                  cfg.global_memory.banks_per_mc);
        cfg.global_memory.row_size_bytes                = get_or(gm, "row_size_bytes",                cfg.global_memory.row_size_bytes);
        cfg.global_memory.dram_base_latency_cycles      = get_or(gm, "dram_base_latency_cycles",      cfg.global_memory.dram_base_latency_cycles);
        cfg.global_memory.t_cas_cycles                  = get_or(gm, "t_cas_cycles",                  cfg.global_memory.t_cas_cycles);
        cfg.global_memory.t_rcd_cycles                  = get_or(gm, "t_rcd_cycles",                  cfg.global_memory.t_rcd_cycles);
        cfg.global_memory.t_rp_cycles                   = get_or(gm, "t_rp_cycles",                   cfg.global_memory.t_rp_cycles);
        cfg.global_memory.rw_turnaround_cycles          = get_or(gm, "rw_turnaround_cycles",          cfg.global_memory.rw_turnaround_cycles);
    }

    // --- Interconnect ---
    if (root.contains("interconnect")) {
        const auto& ic = root["interconnect"];
        cfg.interconnect.type                    = get_or<std::string>(ic, "type",                    cfg.interconnect.type);
        cfg.interconnect.bandwidth_bytes_per_cycle = get_or(ic, "bandwidth_bytes_per_cycle", cfg.interconnect.bandwidth_bytes_per_cycle);
        cfg.interconnect.latency_cycles          = get_or(ic, "latency_cycles",          cfg.interconnect.latency_cycles);
    }

    // --- Clock ---
    if (root.contains("clock")) {
        const auto& ck = root["clock"];
        cfg.clock.core_clock_mhz   = get_or(ck, "core_clock_mhz",   cfg.clock.core_clock_mhz);
        cfg.clock.memory_clock_mhz = get_or(ck, "memory_clock_mhz", cfg.clock.memory_clock_mhz);
    }

    // --- Scheduler ---
    if (root.contains("scheduler")) {
        const auto& sc = root["scheduler"];
        cfg.scheduler.policy             = get_or<std::string>(sc, "policy",             cfg.scheduler.policy);
        cfg.scheduler.issue_rate         = get_or(sc, "issue_rate",         cfg.scheduler.issue_rate);
        cfg.scheduler.scoreboard_enabled = get_or(sc, "scoreboard_enabled", cfg.scheduler.scoreboard_enabled);
    }

    // --- Simulation ---
    if (root.contains("simulation")) {
        const auto& si = root["simulation"];
        cfg.simulation.mode              = get_or<std::string>(si, "mode",              cfg.simulation.mode);
        cfg.simulation.max_cycles        = get_or(si, "max_cycles",        cfg.simulation.max_cycles);
        cfg.simulation.trace_enabled     = get_or(si, "trace_enabled",     cfg.simulation.trace_enabled);
        cfg.simulation.stats_output_path = get_or<std::string>(si, "stats_output_path", cfg.simulation.stats_output_path);
    }

    cfg.validate();
    return cfg;
}

// ---------------------------------------------------------------------------
// GPUConfig::validate
// ---------------------------------------------------------------------------
void GPUConfig::validate() const {
    auto check = [](bool condition, const std::string& msg) {
        if (!condition) {
            throw std::runtime_error("Configuration validation error: " + msg);
        }
    };

    auto is_pow2 = [](uint32_t v) { return v > 0 && (v & (v - 1)) == 0; };

    // Compute
    check(compute.num_gpcs >= 1, "num_gpcs must be >= 1");
    check(compute.tpcs_per_gpc >= 1, "tpcs_per_gpc must be >= 1");
    check(compute.sms_per_tpc >= 1, "sms_per_tpc must be >= 1");
    check(compute.num_compute_units >= 1 && compute.num_compute_units <= 256,
          "num_compute_units must be in [1, 256], got " + std::to_string(compute.num_compute_units));
    check(compute.num_gpcs * compute.tpcs_per_gpc * compute.sms_per_tpc == compute.num_compute_units,
          "hierarchy mismatch: num_gpcs * tpcs_per_gpc * sms_per_tpc (" +
          std::to_string(compute.num_gpcs * compute.tpcs_per_gpc * compute.sms_per_tpc) +
          ") != num_compute_units (" + std::to_string(compute.num_compute_units) + ")");
    check(is_pow2(compute.warp_size),
          "warp_size must be a power of 2, got " + std::to_string(compute.warp_size));
    check(compute.max_warps_per_sm >= 1,
          "max_warps_per_sm must be >= 1");
    check(compute.warp_schedulers_per_sm >= 1,
          "warp_schedulers_per_sm must be >= 1");
    check(compute.fp32_lanes_per_sm >= 1,
          "fp32_lanes_per_sm must be >= 1");
    check(compute.fp64_lanes_per_sm >= 1,
          "fp64_lanes_per_sm must be >= 1");
    check(compute.pipeline_depth >= 1,
          "pipeline_depth must be >= 1");
    check(compute.instruction_issue_width >= 1,
          "instruction_issue_width must be >= 1");
    check(compute.max_threads_per_thread_block >= compute.warp_size,
          "max_threads_per_thread_block must be >= warp_size");
    check(compute.max_threads_per_thread_block <= compute.max_warps_per_sm * compute.warp_size,
          "max_threads_per_thread_block (" + std::to_string(compute.max_threads_per_thread_block) +
          ") exceeds max resident threads per SM (" +
          std::to_string(compute.max_warps_per_sm * compute.warp_size) + ")");

    // Register file
    check(register_file.registers_per_sm >= 1024,
          "registers_per_sm seems too small (< 1024)");
    check(register_file.register_width_bits == 32 || register_file.register_width_bits == 64,
          "register_width_bits must be 32 or 64");
    check(register_file.max_registers_per_thread >= 1,
          "max_registers_per_thread must be >= 1");

    // Shared memory
    check(shared_memory.size_kb >= 1,
          "shared_memory size_kb must be >= 1");
    check(is_pow2(shared_memory.num_banks),
          "shared_memory num_banks must be a power of 2");
    check(shared_memory.bank_width_bytes >= 1 && is_pow2(shared_memory.bank_width_bytes),
          "shared_memory bank_width_bytes must be a power of 2");

    // Caches
    auto check_cache = [&](const std::string& label, uint32_t size_kb, uint32_t line_bytes, uint32_t assoc) {
        check(size_kb >= 1, label + " size_kb must be >= 1");
        check(line_bytes >= 32 && is_pow2(line_bytes), label + " line_size_bytes must be a power of 2 >= 32");
        check(assoc >= 1, label + " associativity must be >= 1");
        uint32_t total_bytes = size_kb * 1024u;
        uint32_t set_bytes = line_bytes * assoc;
        check(total_bytes >= set_bytes && (total_bytes % set_bytes) == 0,
              label + " geometry invalid: size_bytes must be divisible by line_size * associativity");
        uint32_t num_sets = total_bytes / set_bytes;
        check(is_pow2(num_sets), label + " number of sets (" + std::to_string(num_sets) + ") must be a power of 2");
    };

    check_cache("l1_cache", l1_cache.size_kb, l1_cache.line_size_bytes, l1_cache.associativity);
    check_cache("l2_cache", l2_cache.size_kb, l2_cache.line_size_bytes, l2_cache.associativity);
    check(l2_cache.num_partitions >= 1, "l2_cache num_partitions must be >= 1");
    if (register_file.bank_conflicts_enabled) {
        check(register_file.num_banks >= 1,
              "register_file num_banks must be >= 1 when bank_conflicts_enabled");
    }
    if (l1_cache.mshr_enabled) {
        check(l1_cache.mshr_entries >= 1, "l1_cache mshr_entries must be >= 1 when mshr_enabled");
    }
    if (l1_cache.unified_l1_shared_enabled) {
        check(l1_cache.size_kb + shared_memory.size_kb == l1_cache.unified_sram_size_kb,
              "unified L1/SMEM invariant violated: l1_cache.size_kb (" +
              std::to_string(l1_cache.size_kb) + ") + shared_memory.size_kb (" +
              std::to_string(shared_memory.size_kb) + ") != unified_sram_size_kb (" +
              std::to_string(l1_cache.unified_sram_size_kb) + ")");
    }
    if (l2_cache.mshr_enabled) {
        check(l2_cache.mshr_entries_per_partition >= 1,
              "l2_cache mshr_entries_per_partition must be >= 1 when mshr_enabled");
    }

    // Global memory
    check(global_memory.size_mb >= 1,     "global_memory size_mb must be >= 1");
    check(global_memory.num_memory_controllers >= 1,
          "num_memory_controllers must be >= 1");
    check(global_memory.dram_latency_cycles >= 1,
          "dram_latency_cycles must be >= 1");
    check(global_memory.memory_bus_width_bits >= 8 && (global_memory.memory_bus_width_bits % 8) == 0,
          "memory_bus_width_bits must be a positive multiple of 8");
    check(global_memory.transfers_per_clock >= 1,
          "transfers_per_clock must be >= 1");
    if (global_memory.row_buffer_enabled) {
        check(is_pow2(global_memory.banks_per_mc),
              "global_memory banks_per_mc must be a power of 2");
        check(is_pow2(global_memory.row_size_bytes),
              "global_memory row_size_bytes must be a power of 2");
        check(global_memory.row_size_bytes >= l2_cache.line_size_bytes,
              "global_memory row_size_bytes must be >= l2_cache.line_size_bytes");
    }

    // Clock
    check(clock.core_clock_mhz >= 1,   "core_clock_mhz must be >= 1");
    check(clock.memory_clock_mhz >= 1,  "memory_clock_mhz must be >= 1");

    // Scheduler policy
    check(scheduler.policy == "round_robin" ||
          scheduler.policy == "greedy" ||
          scheduler.policy == "two_level",
          "scheduler policy must be round_robin, greedy, or two_level, got: " + scheduler.policy);

    // Simulation mode
    check(simulation.mode == "functional" || simulation.mode == "cycle",
          "simulation mode must be 'functional' or 'cycle', got: " + simulation.mode);
}

// ---------------------------------------------------------------------------
// GPUConfig::print_summary
// ---------------------------------------------------------------------------
void GPUConfig::print_summary() const {
    const int W = 42;  // label column width

    std::cout << "================================================================\n";
    std::cout << "  " << name << " v" << version << " — Architecture Configuration\n";
    if (!description.empty()) {
        std::cout << "  " << description << "\n";
    }
    std::cout << "================================================================\n\n";

    auto row = [&](const std::string& label, auto value) {
        std::cout << "  " << std::left << std::setw(W) << label << value << "\n";
    };

    std::cout << "--- Compute --------------------------------------------------\n";
    row("GPCs",                          compute.num_gpcs);
    row("TPCs per GPC",                  compute.tpcs_per_gpc);
    row("SMs per TPC",                   compute.sms_per_tpc);
    row("Compute units (SMs)",           compute.num_compute_units);
    row("Warp size",                     compute.warp_size);
    row("Max warps per SM",              compute.max_warps_per_sm);
    row("Max thread blocks per SM",      compute.max_thread_blocks_per_sm);
    row("Max threads per thread block",  compute.max_threads_per_thread_block);
    row("Warp schedulers per SM",        compute.warp_schedulers_per_sm);
    row("FP32 lanes per SM",             compute.fp32_lanes_per_sm);
    row("FP64 lanes per SM",             compute.fp64_lanes_per_sm);
    row("INT32 lanes per SM",            compute.int32_lanes_per_sm);
    row("Pipeline depth",                compute.pipeline_depth);
    row("Issue width",                   compute.instruction_issue_width);

    std::cout << "\n--- Register File ---------------------------------------------\n";
    row("Registers per SM",              register_file.registers_per_sm);
    row("Register width (bits)",         register_file.register_width_bits);
    row("Max registers per thread",      register_file.max_registers_per_thread);
    row("Register banks",                register_file.num_banks);

    std::cout << "\n--- Shared Memory ---------------------------------------------\n";
    row("Capacity (KB)",                 shared_memory.size_kb);
    row("Banks",                         shared_memory.num_banks);
    row("Bank width (bytes)",            shared_memory.bank_width_bytes);
    row("Access latency (cycles)",       shared_memory.access_latency_cycles);

    std::cout << "\n--- L1 Cache --------------------------------------------------\n";
    row("Capacity (KB)",                 l1_cache.size_kb);
    row("Line size (bytes)",             l1_cache.line_size_bytes);
    row("Associativity",                 l1_cache.associativity);
    row("Hit latency (cycles)",          l1_cache.hit_latency_cycles);
    row("Miss penalty (cycles)",         l1_cache.miss_penalty_cycles);
    row("Replacement policy",            l1_cache.replacement_policy);

    std::cout << "\n--- L2 Cache --------------------------------------------------\n";
    row("Capacity (KB)",                 l2_cache.size_kb);
    row("Line size (bytes)",             l2_cache.line_size_bytes);
    row("Associativity",                 l2_cache.associativity);
    row("Hit latency (cycles)",          l2_cache.hit_latency_cycles);
    row("Miss penalty (cycles)",         l2_cache.miss_penalty_cycles);
    row("Partitions",                    l2_cache.num_partitions);

    std::cout << "\n--- Global Memory (DRAM) --------------------------------------\n";
    row("Capacity (MB)",                 global_memory.size_mb);
    row("Memory controllers",            global_memory.num_memory_controllers);
    row("DRAM latency (cycles)",         global_memory.dram_latency_cycles);
    row("Bus width (bits)",              global_memory.memory_bus_width_bits);
    row("Transfers per clock",           global_memory.transfers_per_clock);
    row("Max outstanding reqs per MC",   global_memory.max_outstanding_requests_per_mc);
    row("L1 MSHRs",                      l1_cache.mshr_enabled ? std::to_string(l1_cache.mshr_entries) : std::string("disabled (unbounded)"));
    row("L2 MSHRs/partition",            l2_cache.mshr_enabled ? std::to_string(l2_cache.mshr_entries_per_partition) : std::string("disabled (unbounded)"));
    row("DRAM row-buffer model",         global_memory.row_buffer_enabled ? std::string("open-page HBM") : std::string("flat latency"));
    row("Unified L1/SMEM SRAM",          l1_cache.unified_l1_shared_enabled ? (std::to_string(l1_cache.unified_sram_size_kb) + " KB (" + std::to_string(l1_cache.size_kb) + "/" + std::to_string(shared_memory.size_kb) + ")") : std::string("separate pools"));
    row("RegFile bank conflicts",        register_file.bank_conflicts_enabled ? std::string("enabled") : std::string("disabled"));
    row("Transaction size (bytes)",      global_memory.transaction_size_bytes);
    row("Coalescing enabled",            global_memory.coalescing_enabled ? "yes" : "no");

    std::cout << "\n--- Interconnect ----------------------------------------------\n";
    row("Type",                          interconnect.type);
    row("Bandwidth (bytes/cycle)",       interconnect.bandwidth_bytes_per_cycle);
    row("Latency (cycles)",              interconnect.latency_cycles);

    std::cout << "\n--- Clock -----------------------------------------------------\n";
    row("Core clock (MHz)",              clock.core_clock_mhz);
    row("Memory clock (MHz)",            clock.memory_clock_mhz);

    std::cout << "\n--- Scheduler -------------------------------------------------\n";
    row("Policy",                        scheduler.policy);
    row("Issue rate",                    scheduler.issue_rate);
    row("Scoreboard enabled",           scheduler.scoreboard_enabled ? "yes" : "no");

    std::cout << "\n--- Simulation ------------------------------------------------\n";
    row("Mode",                          simulation.mode);
    row("Max cycles",                    simulation.max_cycles);
    row("Trace enabled",                 simulation.trace_enabled ? "yes" : "no");
    row("Stats output",                  simulation.stats_output_path);

    std::cout << "\n================================================================\n";
}

} // namespace jpgpu

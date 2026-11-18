#pragma once
/// @file gpu_architecture.hpp
/// @brief Top-level GPU architecture container.
///
/// GPUArchitecture owns the configured architecture and will eventually
/// own all subsystem instances (compute units, caches, memory controllers,
/// interconnect).  In Phase 1 it simply loads, validates, and reports
/// the configuration.

#include "gpu_config.hpp"
#include <memory>
#include <string>

namespace jpgpu {

/// Forward declarations for future subsystem components.
class ComputeUnit;
class L2Cache;
class MemoryController;
class Interconnect;

/// Top-level GPU architecture representation.
///
/// Responsibilities:
///   - Owns the architecture configuration.
///   - Will instantiate and wire subsystem components.
///   - Provides the entry point for simulation.
///
/// Phase 1 scope: configuration loading, validation, and summary.
class GPUArchitecture {
public:
    /// Construct from a configuration file path.
    explicit GPUArchitecture(const std::filesystem::path& config_path);

    /// Construct from an already-loaded GPUConfig.
    explicit GPUArchitecture(GPUConfig config);

    // Non-copyable, movable.
    GPUArchitecture(const GPUArchitecture&) = delete;
    GPUArchitecture& operator=(const GPUArchitecture&) = delete;
    GPUArchitecture(GPUArchitecture&&) noexcept = default;
    GPUArchitecture& operator=(GPUArchitecture&&) noexcept = default;
    ~GPUArchitecture() = default;

    /// Access the architecture configuration (read-only).
    [[nodiscard]] const GPUConfig& config() const noexcept { return config_; }

    /// Print a summary of the architecture.
    void print_summary() const;

    /// Return a one-line identification string.
    [[nodiscard]] std::string id_string() const;

    // ----------------------------------------------------------------
    // Future Phase 2+ interface (not yet implemented)
    // ----------------------------------------------------------------
    // void initialize();           // Instantiate subsystems.
    // void reset();                // Reset all state to initial conditions.
    // SimulationResult run(const Workload& w);  // Execute a workload.

private:
    GPUConfig config_;

    // Future: vectors/arrays of owned subsystem components.
    // std::vector<std::unique_ptr<ComputeUnit>> compute_units_;
    // std::unique_ptr<L2Cache>                  l2_cache_;
    // std::vector<std::unique_ptr<MemoryController>> mem_controllers_;
    // std::unique_ptr<Interconnect>             interconnect_;
};

} // namespace jpgpu

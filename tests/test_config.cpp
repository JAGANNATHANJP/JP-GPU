/// @file test_config.cpp
/// @brief Unit tests for GPU configuration loading and validation.

#include "architecture/gpu_config.hpp"
#include "architecture/gpu_architecture.hpp"

#include <gtest/gtest.h>
#include <fstream>
#include <filesystem>
#include <nlohmann/json.hpp>

using namespace jpgpu;
namespace fs = std::filesystem;

/// Helper: write a JSON config to a temp file and return the path.
static fs::path write_temp_config(const nlohmann::json& j, const std::string& name) {
    fs::path dir = fs::temp_directory_path() / "jpgpu_test";
    fs::create_directories(dir);
    fs::path p = dir / name;
    std::ofstream ofs(p);
    ofs << j.dump(2);
    ofs.close();
    return p;
}

// ===================================================================
// Test: Load the default project config file
// ===================================================================
TEST(GPUConfigTest, LoadDefaultConfig) {
    // This test assumes it runs from the project root directory.
    fs::path config_path = "config/gpu_config.json";
    if (!fs::exists(config_path)) {
        // Try relative to parent (build dir).
        config_path = "../config/gpu_config.json";
    }
    ASSERT_TRUE(fs::exists(config_path))
        << "Cannot find gpu_config.json at expected paths";

    GPUConfig cfg = GPUConfig::load_from_file(config_path);

    EXPECT_EQ(cfg.name, "JP-HPC");
    EXPECT_EQ(cfg.version, "1.0");
    EXPECT_EQ(cfg.compute.num_gpcs, 4u);
    EXPECT_EQ(cfg.compute.tpcs_per_gpc, 2u);
    EXPECT_EQ(cfg.compute.sms_per_tpc, 4u);
    EXPECT_EQ(cfg.compute.num_compute_units, 32u);
    EXPECT_EQ(cfg.compute.warp_size, 32u);
    EXPECT_EQ(cfg.compute.max_warps_per_sm, 32u);
    EXPECT_EQ(cfg.compute.warp_schedulers_per_sm, 4u);
    EXPECT_EQ(cfg.compute.fp32_lanes_per_sm, 64u);
    EXPECT_EQ(cfg.compute.fp64_lanes_per_sm, 32u);
    EXPECT_EQ(cfg.register_file.registers_per_sm, 65536u);
    EXPECT_EQ(cfg.shared_memory.size_kb, 64u);
    EXPECT_EQ(cfg.l1_cache.size_kb, 128u);
    EXPECT_EQ(cfg.l2_cache.size_kb, 8192u);
    EXPECT_EQ(cfg.global_memory.num_memory_controllers, 8u);
    EXPECT_EQ(cfg.global_memory.transfers_per_clock, 2u);
    EXPECT_EQ(cfg.interconnect.bandwidth_bytes_per_cycle, 512u);
    EXPECT_EQ(cfg.scheduler.policy, "round_robin");
    EXPECT_EQ(cfg.simulation.mode, "functional");
}

// ===================================================================
// Test: Validation rejects zero compute units
// ===================================================================
TEST(GPUConfigTest, RejectsZeroComputeUnits) {
    nlohmann::json j;
    j["compute"]["num_compute_units"] = 0;
    auto path = write_temp_config(j, "bad_cu.json");

    EXPECT_THROW(GPUConfig::load_from_file(path), std::runtime_error);
}

// ===================================================================
// Test: Validation rejects non-power-of-2 warp size
// ===================================================================
TEST(GPUConfigTest, RejectsNonPow2WarpSize) {
    nlohmann::json j;
    j["compute"]["warp_size"] = 24;
    auto path = write_temp_config(j, "bad_warp.json");

    EXPECT_THROW(GPUConfig::load_from_file(path), std::runtime_error);
}

// ===================================================================
// Test: Validation rejects invalid scheduler policy
// ===================================================================
TEST(GPUConfigTest, RejectsInvalidSchedulerPolicy) {
    nlohmann::json j;
    j["scheduler"]["policy"] = "invalid_policy";
    auto path = write_temp_config(j, "bad_sched.json");

    EXPECT_THROW(GPUConfig::load_from_file(path), std::runtime_error);
}

// ===================================================================
// Test: Missing file throws
// ===================================================================
TEST(GPUConfigTest, MissingFileThrows) {
    EXPECT_THROW(GPUConfig::load_from_file("/nonexistent/path.json"),
                 std::runtime_error);
}

// ===================================================================
// Test: Defaults are valid (no config sections present)
// ===================================================================
TEST(GPUConfigTest, EmptyJsonUsesDefaults) {
    nlohmann::json j = nlohmann::json::object();
    auto path = write_temp_config(j, "empty.json");

    GPUConfig cfg = GPUConfig::load_from_file(path);
    EXPECT_EQ(cfg.compute.num_compute_units, 32u);
    EXPECT_EQ(cfg.compute.warp_size, 32u);
}

// ===================================================================
// Test: GPUArchitecture construction and id_string
// ===================================================================
TEST(GPUArchitectureTest, ConstructionAndIdString) {
    GPUConfig cfg;  // defaults
    GPUArchitecture gpu(std::move(cfg));

    std::string id = gpu.id_string();
    EXPECT_TRUE(id.find("JP-HPC") != std::string::npos);
    EXPECT_TRUE(id.find("32 SMs") != std::string::npos);
}

// ===================================================================
// Test: Partial config overrides only specified fields
// ===================================================================
TEST(GPUConfigTest, PartialOverride) {
    nlohmann::json j;
    j["compute"]["num_gpcs"] = 2;
    j["compute"]["tpcs_per_gpc"] = 2;
    j["compute"]["sms_per_tpc"] = 2;
    j["compute"]["num_compute_units"] = 8;
    j["l2_cache"]["size_kb"] = 1024;
    auto path = write_temp_config(j, "partial.json");

    GPUConfig cfg = GPUConfig::load_from_file(path);
    EXPECT_EQ(cfg.compute.num_compute_units, 8u);     // overridden
    EXPECT_EQ(cfg.compute.warp_size, 32u);             // default
    EXPECT_EQ(cfg.l2_cache.size_kb, 1024u);            // overridden
    EXPECT_EQ(cfg.l1_cache.size_kb, 128u);             // default
}

// ===================================================================
// Test: Rejects thread block exceeding max resident threads per SM
// ===================================================================
TEST(GPUConfigTest, RejectsOversizedThreadBlock) {
    nlohmann::json j;
    j["compute"]["max_warps_per_sm"] = 16;
    j["compute"]["warp_size"] = 32;
    j["compute"]["max_threads_per_thread_block"] = 1024;
    auto path = write_temp_config(j, "bad_tb_size.json");

    EXPECT_THROW(GPUConfig::load_from_file(path), std::runtime_error);
}

// ===================================================================
// Test: Rejects invalid cache geometry (non-power-of-2 set count)
// ===================================================================
TEST(GPUConfigTest, RejectsInvalidCacheGeometry) {
    nlohmann::json j;
    j["l1_cache"]["size_kb"] = 48;          // 48KB / (128 * 4) = 96 sets (not pow2)
    j["l1_cache"]["line_size_bytes"] = 128;
    j["l1_cache"]["associativity"] = 4;
    auto path = write_temp_config(j, "bad_cache_geom.json");

    EXPECT_THROW(GPUConfig::load_from_file(path), std::runtime_error);
}

// ===================================================================
// Test: Rejects hierarchy product mismatch
// ===================================================================
TEST(GPUConfigTest, RejectsHierarchyMismatch) {
    nlohmann::json j;
    j["compute"]["num_gpcs"] = 2;
    j["compute"]["tpcs_per_gpc"] = 2;
    j["compute"]["sms_per_tpc"] = 2;
    j["compute"]["num_compute_units"] = 32;
    auto path = write_temp_config(j, "bad_hierarchy.json");

    EXPECT_THROW(GPUConfig::load_from_file(path), std::runtime_error);
}

// ===================================================================
// Test: Rejects zero transfers_per_clock
// ===================================================================
TEST(GPUConfigTest, RejectsZeroTransfersPerClock) {
    nlohmann::json j;
    j["global_memory"]["transfers_per_clock"] = 0;
    auto path = write_temp_config(j, "bad_transfers.json");

    EXPECT_THROW(GPUConfig::load_from_file(path), std::runtime_error);
}

// ===================================================================
// Test: Load the fast-sim 8-SM preset config file
// ===================================================================
TEST(GPUConfigTest, LoadFastSimConfig) {
    fs::path config_path = "config/gpu_config_fast_sim.json";
    if (!fs::exists(config_path)) {
        config_path = "../config/gpu_config_fast_sim.json";
    }
    ASSERT_TRUE(fs::exists(config_path))
        << "Cannot find gpu_config_fast_sim.json at expected paths";

    GPUConfig cfg = GPUConfig::load_from_file(config_path);
    EXPECT_EQ(cfg.compute.num_gpcs, 2u);
    EXPECT_EQ(cfg.compute.tpcs_per_gpc, 2u);
    EXPECT_EQ(cfg.compute.sms_per_tpc, 2u);
    EXPECT_EQ(cfg.compute.num_compute_units, 8u);
    EXPECT_EQ(cfg.compute.fp32_lanes_per_sm, 64u);
    EXPECT_EQ(cfg.compute.fp64_lanes_per_sm, 32u);
}

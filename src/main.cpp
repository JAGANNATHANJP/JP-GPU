/// @file main.cpp
/// @brief JP-GPU simulator entry point.
///
/// Phase 1: Loads configuration, validates it, and prints architecture summary.

#include "architecture/gpu_architecture.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " [--config <path>]\n"
              << "\n"
              << "Options:\n"
              << "  --config <path>   Path to GPU configuration JSON file.\n"
              << "                    Default: config/gpu_config.json\n"
              << "  --help            Show this message.\n";
}

int main(int argc, char* argv[]) {
    std::filesystem::path config_path = "config/gpu_config.json";

    // Simple argument parsing.
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return EXIT_SUCCESS;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    try {
        std::cout << "JP-GPU Simulator — Phase 1\n";
        std::cout << "Loading configuration: " << config_path << "\n\n";

        jpgpu::GPUArchitecture gpu(config_path);
        gpu.print_summary();

        std::cout << "\nArchitecture ID: " << gpu.id_string() << "\n";
        std::cout << "Configuration loaded and validated successfully.\n";

        return EXIT_SUCCESS;

    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}

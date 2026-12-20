cmake_minimum_required(VERSION 3.20)
project(JP-GPU
    VERSION 0.1.0
    DESCRIPTION "Custom HPC GPU Architecture Simulator"
    LANGUAGES CXX
)

# ---- C++ Standard ----
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---- Compiler warnings ----
add_compile_options(
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
    -Wnon-virtual-dtor -Wold-style-cast -Woverloaded-virtual
)

# ---- Build type default ----
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Build type" FORCE)
endif()

# ---- Optional sanitizers ----
option(JPGPU_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(JPGPU_ENABLE_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

# ---- Dependencies ----
# Prefer system nlohmann_json; fall back to bundled single-header in third_party/
find_package(nlohmann_json 3.0 QUIET)
if(NOT nlohmann_json_FOUND)
    message(STATUS "Using bundled nlohmann/json single header from third_party/")
    add_library(nlohmann_json INTERFACE)
    add_library(nlohmann_json::nlohmann_json ALIAS nlohmann_json)
    target_include_directories(nlohmann_json SYSTEM INTERFACE ${CMAKE_SOURCE_DIR}/third_party)
endif()

# ---- Core architecture library ----
add_library(jpgpu_core
    src/architecture/gpu_config.cpp
    src/architecture/gpu_architecture.cpp
    src/compute/instruction.cpp
    src/compute/warp.cpp
    src/compute/thread_block.cpp
    src/compute/execution_pipeline.cpp
    src/compute/sm_core.cpp
    src/memory/memory_space.cpp
    src/memory/memory_analysis.cpp
    src/memory/cache.cpp
    src/memory/memory_subsystem.cpp
    src/scheduler/scoreboard.cpp
    src/scheduler/warp_scheduler.cpp
    src/simulator/functional_simulator.cpp
    src/simulator/cycle_simulator.cpp
)

target_include_directories(jpgpu_core
    PUBLIC
        ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(jpgpu_core
    PUBLIC
        nlohmann_json::nlohmann_json
)

# ---- Main executable ----
add_executable(jp-gpu
    src/main.cpp
)

target_link_libraries(jp-gpu
    PRIVATE
        jpgpu_core
)

# ---- Testing ----
enable_testing()

find_package(GTest REQUIRED)

add_executable(test_config
    tests/test_config.cpp
)

target_link_libraries(test_config
    PRIVATE
        jpgpu_core
        GTest::gtest
        GTest::gtest_main
)

add_test(NAME ConfigTests COMMAND test_config)

add_executable(test_instruction
    tests/test_instruction.cpp
)

target_link_libraries(test_instruction
    PRIVATE
        jpgpu_core
        GTest::gtest
        GTest::gtest_main
)

add_test(NAME InstructionTests COMMAND test_instruction)

add_executable(test_execution_state
    tests/test_execution_state.cpp
)

target_link_libraries(test_execution_state
    PRIVATE
        jpgpu_core
        GTest::gtest
        GTest::gtest_main
)

add_test(NAME ExecutionStateTests COMMAND test_execution_state)

add_executable(test_vector_add
    tests/test_vector_add.cpp
)

target_include_directories(test_vector_add
    PRIVATE
        ${CMAKE_SOURCE_DIR}
)

target_link_libraries(test_vector_add
    PRIVATE
        jpgpu_core
        GTest::gtest
        GTest::gtest_main
)

add_test(NAME VectorAddTests COMMAND test_vector_add)

add_executable(test_scheduler
    tests/test_scheduler.cpp
)

target_link_libraries(test_scheduler
    PRIVATE
        jpgpu_core
        GTest::gtest
        GTest::gtest_main
)

add_test(NAME SchedulerTests COMMAND test_scheduler)

add_executable(test_cycle_simulator
    tests/test_cycle_simulator.cpp
)

target_include_directories(test_cycle_simulator
    PRIVATE
        ${CMAKE_SOURCE_DIR}
)

target_link_libraries(test_cycle_simulator
    PRIVATE
        jpgpu_core
        GTest::gtest
        GTest::gtest_main
)

add_test(NAME CycleSimulatorTests COMMAND test_cycle_simulator)

add_executable(test_memory_timing
    tests/test_memory_timing.cpp
)

target_include_directories(test_memory_timing
    PRIVATE
        ${CMAKE_SOURCE_DIR}
)

target_link_libraries(test_memory_timing
    PRIVATE
        jpgpu_core
        GTest::gtest
        GTest::gtest_main
)

add_test(NAME MemoryTimingTests COMMAND test_memory_timing)

add_executable(test_workloads
    tests/test_workloads.cpp
)

target_include_directories(test_workloads
    PRIVATE
        ${CMAKE_SOURCE_DIR}
)

target_link_libraries(test_workloads
    PRIVATE
        jpgpu_core
        GTest::gtest
        GTest::gtest_main
)

add_test(NAME WorkloadTests COMMAND test_workloads)

add_executable(test_stage1_memory
    tests/test_stage1_memory.cpp
)

target_include_directories(test_stage1_memory
    PRIVATE
        ${CMAKE_SOURCE_DIR}
)

target_link_libraries(test_stage1_memory
    PRIVATE
        jpgpu_core
        GTest::gtest
        GTest::gtest_main
)

add_test(NAME Stage1MemoryTests COMMAND test_stage1_memory)

add_executable(test_stage2_sm_graph
    tests/test_stage2_sm_graph.cpp
)

target_include_directories(test_stage2_sm_graph
    PRIVATE
        ${CMAKE_SOURCE_DIR}
)

target_link_libraries(test_stage2_sm_graph
    PRIVATE
        jpgpu_core
        GTest::gtest
        GTest::gtest_main
)

add_test(NAME Stage2Tests COMMAND test_stage2_sm_graph)

add_executable(jp-gpu-bench
    benchmarks/bench_runner.cpp
)

target_include_directories(jp-gpu-bench
    PRIVATE
        ${CMAKE_SOURCE_DIR}
)

target_link_libraries(jp-gpu-bench
    PRIVATE
        jpgpu_core
)

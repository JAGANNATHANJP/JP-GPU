/// @file test_execution_state.cpp
/// @brief Unit tests for MemorySpace, Warp 64-bit register pairs, SIMT divergence, and BARRIER.

#include "compute/thread_block.hpp"
#include "compute/warp.hpp"
#include "memory/memory_space.hpp"

#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using namespace jpgpu;

TEST(MemorySpaceTest, AlignedAllocAndTypedIO) {
    MemorySpace mem(4096);
    uint64_t p1 = mem.allocate(12, 128);
    uint64_t p2 = mem.allocate(64, 128);
    EXPECT_EQ(p1, 0u);
    EXPECT_EQ(p2, 128u);

    std::vector<float> host_in = {1.5f, -2.25f, 3.75f};
    mem.copy_to_device(p1, host_in.data(), host_in.size() * sizeof(float));

    std::vector<float> host_out(3, 0.0f);
    mem.copy_from_device(host_out.data(), p1, host_out.size() * sizeof(float));
    EXPECT_EQ(host_out, host_in);

    mem.write_f64(p2, 3.141592653589793);
    EXPECT_DOUBLE_EQ(mem.read_f64(p2), 3.141592653589793);

    EXPECT_THROW((void)mem.read_u32(4094), std::runtime_error);
    EXPECT_THROW((void)mem.allocate(8192), std::runtime_error);
}

TEST(WarpTest, Paired64BitRegistersUseTwo32BitSlots) {
    std::vector<Dim3> coords(32);
    for (uint32_t i = 0; i < 32; ++i) {
        coords[i] = Dim3{i, 0, 0};
    }
    Warp warp(0, 32, 64, Dim3{0, 0, 0}, Dim3{32, 1, 1}, Dim3{1, 1, 1}, coords, 0xFFFFFFFFULL);

    const uint64_t addr_val = 0x123456789ABCDEF0ULL;
    warp.write_u64(5, 4, addr_val);
    EXPECT_EQ(warp.read_u64(5, 4), addr_val);
    EXPECT_EQ(warp.read_u32(5, 4), 0x9ABCDEF0u);
    EXPECT_EQ(warp.read_u32(5, 5), 0x12345678u);

    warp.write_f64(7, 8, -42.625);
    EXPECT_DOUBLE_EQ(warp.read_f64(7, 8), -42.625);

    EXPECT_THROW((void)warp.read_u64(0, 3), std::runtime_error);
}

TEST(ThreadBlockTest, SimtDivergenceAndReconvergence) {
    // Kernel:
    //   if (tid < 16) x = 10.0f; else x = 20.0f;
    //   x = x + 1.0f;   // reconverged!
    //   out[tid] = x;
    std::vector<Instruction> prog = {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::ThreadIdxX),
        /* 1 */ Instruction::make_mov_imm_u32(1, 16),
        /* 2 */ Instruction::make_alu3(Opcode::SET_LT_I32, 2, 0, 1),   // R2 = (tid < 16)
        /* 3 */ Instruction::make_bra(6, 2, 8),                       // taken -> 6, fallthrough -> 4, reconv -> 8
        /* 4 */ Instruction::make_mov_imm_f32(3, 20.0f),              // else path
        /* 5 */ Instruction::make_bra(8, kInvalidReg, 8),             // jump to reconverge
        /* 6 */ Instruction::make_mov_imm_f32(3, 10.0f),              // if path
        /* 7 */ Instruction::make_bra(8, kInvalidReg, 8),             // jump to reconverge
        /* 8 */ Instruction::make_mov_imm_f32(4, 1.0f),               // reconverged!
        /* 9 */ Instruction::make_alu3(Opcode::FADD, 3, 3, 4),
        /*10 */ Instruction::make_ld_param_u64(6, 0),                  // R6:R7 = out ptr
        /*11 */ Instruction::make_addr_add_u32(8, 6, 0, 4),
        /*12 */ Instruction::make_store(Opcode::ST_GLOBAL_F32, 8, 3),
        /*13 */ Instruction::make_exit()
    };

    MemorySpace global_mem(4096);
    uint64_t out_addr = global_mem.allocate(32 * sizeof(float));

    ThreadBlock block(0, Dim3{0, 0, 0}, Dim3{32, 1, 1}, Dim3{1, 1, 1}, 32, 64, 64);
    block.execute_to_completion(prog, {out_addr}, global_mem);
    EXPECT_TRUE(block.finished());

    std::vector<float> out(32, 0.0f);
    global_mem.copy_from_device(out.data(), out_addr, 32 * sizeof(float));
    for (uint32_t i = 0; i < 16; ++i) {
        EXPECT_FLOAT_EQ(out[i], 11.0f);
    }
    for (uint32_t i = 16; i < 32; ++i) {
        EXPECT_FLOAT_EQ(out[i], 21.0f);
    }
}

TEST(ThreadBlockTest, BarrierSynchronizesAcrossMultipleWarps) {
    // 64 threads (2 warps):
    //   shared[tid] = float(tid)
    //   BARRIER
    //   partner = (tid + 32) % 64  (implemented via tid < 32 ? tid+32 : tid-32)
    //   out[tid] = shared[partner]
    std::vector<Instruction> prog = {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::ThreadIdxX),  // R0 = tid
        /* 1 */ Instruction::make_mov_imm_u32(1, 4),
        /* 2 */ Instruction::make_alu3(Opcode::IMUL, 2, 0, 1),         // R2 = tid * 4 (shared byte offset)
        /* 3 */ Instruction::make_mov_imm_u32(5, 32),
        /* 4 */ Instruction::make_alu3(Opcode::SET_LT_I32, 6, 0, 5),   // R6 = (tid < 32)
        /* 5 */ Instruction::make_bra(8, 6, 10),
        /* 6 */ Instruction::make_mov_imm_f32(7, 9.0f),               // warp 1 writes 9.0f
        /* 7 */ Instruction::make_bra(10, kInvalidReg, 10),
        /* 8 */ Instruction::make_mov_imm_f32(7, 2.0f),               // warp 0 writes 2.0f
        /* 9 */ Instruction::make_bra(10, kInvalidReg, 10),
        /*10 */ Instruction::make_store(Opcode::ST_SHARED_F32, 2, 7),
        /*11 */ Instruction::make_barrier(),
        // Warp 0 reads from tid+32 (warp 1's slot = 9.0f), warp 1 reads from tid-32 (warp 0's slot = 2.0f)
        /*12 */ Instruction::make_bra(15, 6, 17),
        /*13 */ Instruction::make_iadd_imm(8, 0, -32),                // warp 1 partner = tid - 32
        /*14 */ Instruction::make_bra(17, kInvalidReg, 17),
        /*15 */ Instruction::make_iadd_imm(8, 0, 32),                 // warp 0 partner = tid + 32
        /*16 */ Instruction::make_bra(17, kInvalidReg, 17),
        /*17 */ Instruction::make_alu3(Opcode::IMUL, 9, 8, 1),         // partner byte offset
        /*18 */ Instruction::make_load(Opcode::LD_SHARED_F32, 10, 9),
        /*19 */ Instruction::make_ld_param_u64(12, 0),
        /*20 */ Instruction::make_addr_add_u32(14, 12, 0, 4),
        /*21 */ Instruction::make_store(Opcode::ST_GLOBAL_F32, 14, 10),
        /*22 */ Instruction::make_exit()
    };

    MemorySpace global_mem(4096);
    uint64_t out_addr = global_mem.allocate(64 * sizeof(float));

    ThreadBlock block(0, Dim3{0, 0, 0}, Dim3{64, 1, 1}, Dim3{1, 1, 1}, 32, 64, 64);
    EXPECT_EQ(block.num_warps(), 2u);
    block.execute_to_completion(prog, {out_addr}, global_mem);
    EXPECT_TRUE(block.finished());

    std::vector<float> out(64, 0.0f);
    global_mem.copy_from_device(out.data(), out_addr, 64 * sizeof(float));
    for (uint32_t i = 0; i < 32; ++i) {
        EXPECT_FLOAT_EQ(out[i], 9.0f);
    }
    for (uint32_t i = 32; i < 64; ++i) {
        EXPECT_FLOAT_EQ(out[i], 2.0f);
    }
}

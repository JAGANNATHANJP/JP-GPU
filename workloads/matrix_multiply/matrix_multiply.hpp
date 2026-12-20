#pragma once
/// @file matrix_multiply.hpp
/// @brief JP-ISA naive and shared-memory tiled FP32 matrix multiplication (C = A * B, N x N).

#include "compute/instruction.hpp"

#include <cstdint>
#include <vector>

namespace jpgpu::workloads {

/// Build naive global-memory FP32 GEMM kernel for square N x N row-major matrices.
/// Launch with blockDim = (tile, tile, 1), gridDim = (N / tile, N / tile, 1).
/// Kernel params: [0]=A (u64), [1]=B (u64), [2]=C (u64), [3]=N (u32).
[[nodiscard]] inline std::vector<Instruction> build_gemm_naive_f32_program() {
    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),          // col = bx*bdimx + tx
        /* 4 */ Instruction::make_mov_sr(4, SpecialReg::BlockIdxY),
        /* 5 */ Instruction::make_mov_sr(5, SpecialReg::BlockDimY),
        /* 6 */ Instruction::make_mov_sr(6, SpecialReg::ThreadIdxY),
        /* 7 */ Instruction::make_alu4(Opcode::IMAD, 7, 4, 5, 6),          // row = by*bdimy + ty
        /* 8 */ Instruction::make_ld_param_u32(8, 3),                       // N
        /* 9 */ Instruction::make_ld_param_u64(10, 0),                      // R10:R11 = A
        /*10 */ Instruction::make_ld_param_u64(12, 1),                      // R12:R13 = B
        /*11 */ Instruction::make_ld_param_u64(14, 2),                      // R14:R15 = C
        /*12 */ Instruction::make_mov_imm_f32(9, 0.0f),                     // acc = 0.0f
        /*13 */ Instruction::make_mov_imm_u32(16, 0),                       // k = 0
        // Loop header (PC 14)
        /*14 */ Instruction::make_alu3(Opcode::SET_GE_I32, 17, 16, 8),      // k >= N
        /*15 */ Instruction::make_bra(25, 17, 25),
        /*16 */ Instruction::make_alu4(Opcode::IMAD, 18, 7, 8, 16),         // row * N + k
        /*17 */ Instruction::make_addr_add_u32(20, 10, 18, 4),              // &A[row, k]
        /*18 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 19, 20),
        /*19 */ Instruction::make_alu4(Opcode::IMAD, 18, 16, 8, 3),         // k * N + col
        /*20 */ Instruction::make_addr_add_u32(20, 12, 18, 4),              // &B[k, col]
        /*21 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 22, 20),
        /*22 */ Instruction::make_alu4(Opcode::FFMA, 9, 19, 22, 9),         // acc += a * b
        /*23 */ Instruction::make_iadd_imm(16, 16, 1),                      // k++
        /*24 */ Instruction::make_bra(14, kInvalidReg, 14),
        // Store C[row, col]
        /*25 */ Instruction::make_alu4(Opcode::IMAD, 18, 7, 8, 3),
        /*26 */ Instruction::make_addr_add_u32(20, 14, 18, 4),
        /*27 */ Instruction::make_store(Opcode::ST_GLOBAL_F32, 20, 9),
        /*28 */ Instruction::make_exit()
    };
}

/// Build shared-memory tiled FP32 GEMM kernel for N x N row-major matrices (N % tile == 0).
/// Set `pad_columns = true` to allocate As[tile][tile + 1] and Bs[tile][tile + 1].
/// Required shared_mem_bytes = 2 * tile * (tile + (pad_columns ? 1 : 0)) * sizeof(float).
/// Kernel params: [0]=A (u64), [1]=B (u64), [2]=C (u64), [3]=N (u32).
[[nodiscard]] inline std::vector<Instruction> build_gemm_tiled_f32_program(
    uint32_t tile,
    bool pad_columns = true) {
    const uint32_t stride_elems = tile + (pad_columns ? 1u : 0u);
    const uint32_t stride_bytes = stride_elems * 4u;
    const uint32_t bs_base_bytes = tile * stride_bytes;

    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),         // tile
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),        // tx
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),           // col = bx*tile + tx
        /* 4 */ Instruction::make_mov_sr(4, SpecialReg::BlockIdxY),
        /* 5 */ Instruction::make_mov_sr(5, SpecialReg::BlockDimY),
        /* 6 */ Instruction::make_mov_sr(6, SpecialReg::ThreadIdxY),        // ty
        /* 7 */ Instruction::make_alu4(Opcode::IMAD, 7, 4, 5, 6),           // row = by*tile + ty
        /* 8 */ Instruction::make_ld_param_u32(8, 3),                       // N
        /* 9 */ Instruction::make_ld_param_u64(10, 0),                      // R10:R11 = A
        /*10 */ Instruction::make_ld_param_u64(12, 1),                      // R12:R13 = B
        /*11 */ Instruction::make_ld_param_u64(14, 2),                      // R14:R15 = C
        /*12 */ Instruction::make_mov_imm_f32(9, 0.0f),                     // acc = 0.0f
        /*13 */ Instruction::make_mov_imm_u32(16, 0),                       // t_col = 0
        /*14 */ Instruction::make_mov_imm_u32(23, stride_bytes),
        /*15 */ Instruction::make_mov_imm_u32(24, bs_base_bytes),
        /*16 */ Instruction::make_alu3(Opcode::IMUL, 25, 6, 23),            // ty * stride_bytes
        /*17 */ Instruction::make_shift_imm(Opcode::ISHL_IMM, 26, 2, 2),    // tx * 4
        /*18 */ Instruction::make_alu3(Opcode::IADD, 27, 25, 26),           // As[ty][tx] off
        /*19 */ Instruction::make_alu3(Opcode::IADD, 28, 27, 24),           // Bs[ty][tx] off
        // Outer tile loop header (PC 20)
        /*20 */ Instruction::make_alu3(Opcode::SET_GE_I32, 17, 16, 8),      // t_col >= N
        /*21 */ Instruction::make_bra(48, 17, 48),
        /*22 */ Instruction::make_alu3(Opcode::IADD, 18, 16, 2),            // t_col + tx
        /*23 */ Instruction::make_alu4(Opcode::IMAD, 18, 7, 8, 18),         // row * N + t_col + tx
        /*24 */ Instruction::make_addr_add_u32(20, 10, 18, 4),
        /*25 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 19, 20),
        /*26 */ Instruction::make_store(Opcode::ST_SHARED_F32, 27, 19),     // As[ty][tx]
        /*27 */ Instruction::make_alu3(Opcode::IADD, 18, 16, 6),            // t_col + ty
        /*28 */ Instruction::make_alu4(Opcode::IMAD, 18, 18, 8, 3),         // (t_col + ty)*N + col
        /*29 */ Instruction::make_addr_add_u32(20, 12, 18, 4),
        /*30 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 22, 20),
        /*31 */ Instruction::make_store(Opcode::ST_SHARED_F32, 28, 22),     // Bs[ty][tx]
        /*32 */ Instruction::make_barrier(),
        /*33 */ Instruction::make_mov_imm_u32(29, 0),                       // k = 0
        // Inner tile dot-product loop header (PC 34)
        /*34 */ Instruction::make_alu3(Opcode::SET_GE_I32, 17, 29, 1),      // k >= tile
        /*35 */ Instruction::make_bra(45, 17, 45),
        /*36 */ Instruction::make_shift_imm(Opcode::ISHL_IMM, 30, 29, 2),   // k * 4
        /*37 */ Instruction::make_alu3(Opcode::IADD, 30, 25, 30),           // As[ty][k] off
        /*38 */ Instruction::make_load(Opcode::LD_SHARED_F32, 19, 30),
        /*39 */ Instruction::make_alu4(Opcode::IMAD, 31, 29, 23, 26),       // k * stride_bytes + tx*4
        /*40 */ Instruction::make_alu3(Opcode::IADD, 31, 31, 24),           // Bs[k][tx] off
        /*41 */ Instruction::make_load(Opcode::LD_SHARED_F32, 22, 31),
        /*42 */ Instruction::make_alu4(Opcode::FFMA, 9, 19, 22, 9),         // acc += As[ty][k]*Bs[k][tx]
        /*43 */ Instruction::make_iadd_imm(29, 29, 1),                      // k++
        /*44 */ Instruction::make_bra(34, kInvalidReg, 34),
        /*45 */ Instruction::make_barrier(),
        /*46 */ Instruction::make_alu3(Opcode::IADD, 16, 16, 1),            // t_col += tile
        /*47 */ Instruction::make_bra(20, kInvalidReg, 20),
        // Store C[row, col]
        /*48 */ Instruction::make_alu4(Opcode::IMAD, 18, 7, 8, 3),
        /*49 */ Instruction::make_addr_add_u32(20, 14, 18, 4),
        /*50 */ Instruction::make_store(Opcode::ST_GLOBAL_F32, 20, 9),
        /*51 */ Instruction::make_exit()
    };
}

/// Build double-buffered cp.async tiled FP32 GEMM kernel (bypasses registers on global->shared fill).
/// Required shared_mem_bytes = 4 * tile * (tile + (pad_columns ? 1 : 0)) * sizeof(float).
/// Requires regs_per_thread >= 40.
/// Kernel params: [0]=A (u64), [1]=B (u64), [2]=C (u64), [3]=N (u32).
[[nodiscard]] inline std::vector<Instruction> build_gemm_async_tiled_f32_program(
    uint32_t tile,
    bool pad_columns = false,
    CacheHint hint = CacheHint::CG) {
    const uint32_t stride_elems = tile + (pad_columns ? 1u : 0u);
    const uint32_t stride_bytes = stride_elems * 4u;
    const uint32_t bs_base_bytes = tile * stride_bytes;

    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),         // tile
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),        // tx
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),           // col
        /* 4 */ Instruction::make_mov_sr(4, SpecialReg::BlockIdxY),
        /* 5 */ Instruction::make_mov_sr(5, SpecialReg::BlockDimY),
        /* 6 */ Instruction::make_mov_sr(6, SpecialReg::ThreadIdxY),        // ty
        /* 7 */ Instruction::make_alu4(Opcode::IMAD, 7, 4, 5, 6),           // row
        /* 8 */ Instruction::make_ld_param_u32(8, 3),                       // N
        /* 9 */ Instruction::make_ld_param_u64(10, 0),                      // R10:R11 = A
        /*10 */ Instruction::make_ld_param_u64(12, 1),                      // R12:R13 = B
        /*11 */ Instruction::make_ld_param_u64(14, 2),                      // R14:R15 = C
        /*12 */ Instruction::make_mov_imm_f32(9, 0.0f),                     // acc = 0.0f
        /*13 */ Instruction::make_mov_imm_u32(16, 0),                       // t_col = 0
        /*14 */ Instruction::make_mov_imm_u32(23, stride_bytes),
        /*15 */ Instruction::make_mov_imm_u32(24, bs_base_bytes),
        /*16 */ Instruction::make_alu3(Opcode::IMUL, 25, 6, 23),            // ty * stride_bytes
        /*17 */ Instruction::make_shift_imm(Opcode::ISHL_IMM, 26, 2, 2),    // tx * 4
        /*18 */ Instruction::make_alu3(Opcode::IADD, 27, 25, 26),           // base As[ty][tx] off
        /*19 */ Instruction::make_alu3(Opcode::IADD, 28, 27, 24),           // base Bs[ty][tx] off
        /*20 */ Instruction::make_alu3(Opcode::IADD, 32, 24, 24),           // buf_stride_bytes = 2*bs_base
        /*21 */ Instruction::make_mov_imm_u32(33, 0),                       // cur_buf_off = 0
        // Prolog: prefetch tile 0 into buffer 0
        /*22 */ Instruction::make_alu3(Opcode::IADD, 18, 16, 2),
        /*23 */ Instruction::make_alu4(Opcode::IMAD, 18, 7, 8, 18),
        /*24 */ Instruction::make_addr_add_u32(20, 10, 18, 4),
        /*25 */ Instruction::make_cp_async_f32(20, 27, 0, hint),
        /*26 */ Instruction::make_alu3(Opcode::IADD, 18, 16, 6),
        /*27 */ Instruction::make_alu4(Opcode::IMAD, 18, 18, 8, 3),
        /*28 */ Instruction::make_addr_add_u32(20, 12, 18, 4),
        /*29 */ Instruction::make_cp_async_f32(20, 28, 0, hint),
        /*30 */ Instruction::make_cp_async_commit(),
        // Outer double-buffered tile loop (PC 31)
        /*31 */ Instruction::make_alu3(Opcode::SET_GE_I32, 17, 16, 8),      // t_col >= N
        /*32 */ Instruction::make_bra(70, 17, 70),
        /*33 */ Instruction::make_alu3(Opcode::IADD, 35, 16, 1),            // next_t_col = t_col + tile
        /*34 */ Instruction::make_alu3(Opcode::SET_GE_I32, 17, 35, 8),      // next_t_col >= N (last tile)
        /*35 */ Instruction::make_bra(50, 17, 51),
        // Non-last tile: prefetch next tile into alternate buffer, commit, wait_group(1)
        /*36 */ Instruction::make_alu3(Opcode::ISUB, 34, 32, 33),           // next_buf_off
        /*37 */ Instruction::make_alu3(Opcode::IADD, 18, 35, 2),
        /*38 */ Instruction::make_alu4(Opcode::IMAD, 18, 7, 8, 18),
        /*39 */ Instruction::make_addr_add_u32(20, 10, 18, 4),
        /*40 */ Instruction::make_alu3(Opcode::IADD, 36, 27, 34),
        /*41 */ Instruction::make_cp_async_f32(20, 36, 0, hint),
        /*42 */ Instruction::make_alu3(Opcode::IADD, 18, 35, 6),
        /*43 */ Instruction::make_alu4(Opcode::IMAD, 18, 18, 8, 3),
        /*44 */ Instruction::make_addr_add_u32(20, 12, 18, 4),
        /*45 */ Instruction::make_alu3(Opcode::IADD, 36, 28, 34),
        /*46 */ Instruction::make_cp_async_f32(20, 36, 0, hint),
        /*47 */ Instruction::make_cp_async_commit(),
        /*48 */ Instruction::make_cp_async_wait(1),
        /*49 */ Instruction::make_bra(51, kInvalidReg, 51),
        // Last tile: wait for all pending groups
        /*50 */ Instruction::make_cp_async_wait(0),
        // Reconverge (PC 51)
        /*51 */ Instruction::make_barrier(),
        /*52 */ Instruction::make_alu3(Opcode::IADD, 37, 25, 33),           // As_cur_row_base
        /*53 */ Instruction::make_alu3(Opcode::IADD, 38, 24, 33),           // Bs_cur_base
        /*54 */ Instruction::make_mov_imm_u32(29, 0),                       // k = 0
        // Inner tile dot-product loop (PC 55)
        /*55 */ Instruction::make_alu3(Opcode::SET_GE_I32, 17, 29, 1),
        /*56 */ Instruction::make_bra(66, 17, 66),
        /*57 */ Instruction::make_shift_imm(Opcode::ISHL_IMM, 30, 29, 2),
        /*58 */ Instruction::make_alu3(Opcode::IADD, 30, 37, 30),
        /*59 */ Instruction::make_load(Opcode::LD_SHARED_F32, 19, 30),
        /*60 */ Instruction::make_alu4(Opcode::IMAD, 31, 29, 23, 26),
        /*61 */ Instruction::make_alu3(Opcode::IADD, 31, 31, 38),
        /*62 */ Instruction::make_load(Opcode::LD_SHARED_F32, 22, 31),
        /*63 */ Instruction::make_alu4(Opcode::FFMA, 9, 19, 22, 9),
        /*64 */ Instruction::make_iadd_imm(29, 29, 1),
        /*65 */ Instruction::make_bra(55, kInvalidReg, 55),
        /*66 */ Instruction::make_barrier(),
        /*67 */ Instruction::make_alu3(Opcode::IADD, 16, 16, 1),
        /*68 */ Instruction::make_alu3(Opcode::ISUB, 33, 32, 33),           // flip buffer
        /*69 */ Instruction::make_bra(31, kInvalidReg, 31),
        // Store C[row, col] (PC 70)
        /*70 */ Instruction::make_alu4(Opcode::IMAD, 18, 7, 8, 3),
        /*71 */ Instruction::make_addr_add_u32(20, 14, 18, 4),
        /*72 */ Instruction::make_store(Opcode::ST_GLOBAL_F32, 20, 9),
        /*73 */ Instruction::make_exit()
    };
}

} // namespace jpgpu::workloads

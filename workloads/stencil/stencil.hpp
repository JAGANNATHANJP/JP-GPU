#pragma once
/// @file stencil.hpp
/// @brief JP-ISA 1D 3-point stencil kernels (FP32 and FP64):
///        out[i] = 0.25*in[i-1] + 0.5*in[i] + 0.25*in[i+1]  for 1 <= i < N-1.

#include "compute/instruction.hpp"

#include <vector>

namespace jpgpu::workloads {

/// Build FP32 1D 3-point stencil kernel.
/// Kernel params: [0]=in_ptr (u64), [1]=out_ptr (u64), [2]=N (u32).
[[nodiscard]] inline std::vector<Instruction> build_stencil1d_f32_program() {
    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),           // idx
        /* 4 */ Instruction::make_ld_param_u32(4, 2),                       // N
        /* 5 */ Instruction::make_iadd_imm(5, 4, -1),                       // N - 1
        /* 6 */ Instruction::make_mov_imm_u32(6, 1),
        /* 7 */ Instruction::make_alu3(Opcode::SET_LT_I32, 7, 3, 6),        // idx < 1
        /* 8 */ Instruction::make_bra(24, 7, 24),
        /* 9 */ Instruction::make_alu3(Opcode::SET_GE_I32, 7, 3, 5),        // idx >= N - 1
        /*10 */ Instruction::make_bra(24, 7, 24),
        /*11 */ Instruction::make_ld_param_u64(8, 0),                       // R8:R9 = in
        /*12 */ Instruction::make_ld_param_u64(10, 1),                      // R10:R11 = out
        /*13 */ Instruction::make_addr_add_u32(12, 8, 3, 4),                // &in[idx]
        /*14 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 14, 12, -4),  // in[idx - 1]
        /*15 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 15, 12, 0),   // in[idx]
        /*16 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 16, 12, 4),   // in[idx + 1]
        /*17 */ Instruction::make_mov_imm_f32(17, 0.25f),
        /*18 */ Instruction::make_mov_imm_f32(18, 0.5f),
        /*19 */ Instruction::make_alu3(Opcode::FMUL, 19, 15, 18),           // 0.5 * center
        /*20 */ Instruction::make_alu4(Opcode::FFMA, 19, 14, 17, 19),       // + 0.25 * left
        /*21 */ Instruction::make_alu4(Opcode::FFMA, 19, 16, 17, 19),       // + 0.25 * right
        /*22 */ Instruction::make_addr_add_u32(12, 10, 3, 4),               // &out[idx]
        /*23 */ Instruction::make_store(Opcode::ST_GLOBAL_F32, 12, 19),     // out[idx]
        /*24 */ Instruction::make_exit()
    };
}

/// Build FP64 1D 3-point stencil kernel (uses even-aligned 64-bit register pairs).
/// Kernel params: [0]=in_ptr (u64), [1]=out_ptr (u64), [2]=N (u32).
[[nodiscard]] inline std::vector<Instruction> build_stencil1d_f64_program() {
    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),           // idx
        /* 4 */ Instruction::make_ld_param_u32(4, 2),                       // N
        /* 5 */ Instruction::make_iadd_imm(5, 4, -1),                       // N - 1
        /* 6 */ Instruction::make_mov_imm_u32(6, 1),
        /* 7 */ Instruction::make_alu3(Opcode::SET_LT_I32, 7, 3, 6),        // idx < 1
        /* 8 */ Instruction::make_bra(24, 7, 24),
        /* 9 */ Instruction::make_alu3(Opcode::SET_GE_I32, 7, 3, 5),        // idx >= N - 1
        /*10 */ Instruction::make_bra(24, 7, 24),
        /*11 */ Instruction::make_ld_param_u64(8, 0),                       // R8:R9 = in
        /*12 */ Instruction::make_ld_param_u64(10, 1),                      // R10:R11 = out
        /*13 */ Instruction::make_addr_add_u32(12, 8, 3, 8),                // &in[idx]
        /*14 */ Instruction::make_load(Opcode::LD_GLOBAL_F64, 14, 12, -8),  // R14:R15 = in[idx-1]
        /*15 */ Instruction::make_load(Opcode::LD_GLOBAL_F64, 16, 12, 0),   // R16:R17 = in[idx]
        /*16 */ Instruction::make_load(Opcode::LD_GLOBAL_F64, 18, 12, 8),   // R18:R19 = in[idx+1]
        /*17 */ Instruction::make_mov_imm_f64(20, 0.25),                    // R20:R21 = 0.25
        /*18 */ Instruction::make_mov_imm_f64(22, 0.5),                     // R22:R23 = 0.5
        /*19 */ Instruction::make_alu3(Opcode::DMUL, 24, 16, 22),           // R24:R25 = 0.5*center
        /*20 */ Instruction::make_alu4(Opcode::DFMA, 24, 14, 20, 24),       // + 0.25 * left
        /*21 */ Instruction::make_alu4(Opcode::DFMA, 24, 18, 20, 24),       // + 0.25 * right
        /*22 */ Instruction::make_addr_add_u32(12, 10, 3, 8),               // &out[idx]
        /*23 */ Instruction::make_store(Opcode::ST_GLOBAL_F64, 12, 24),     // out[idx]
        /*24 */ Instruction::make_exit()
    };
}

} // namespace jpgpu::workloads

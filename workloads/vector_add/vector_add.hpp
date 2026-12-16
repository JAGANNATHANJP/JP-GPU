#pragma once
/// @file vector_add.hpp
/// @brief JP-ISA vector addition kernels (FP32 and FP64): C[i] = A[i] + B[i].

#include "compute/instruction.hpp"

#include <vector>

namespace jpgpu::workloads {

/// Build FP32 vector_add kernel.
/// Kernel params: [0]=ptr_A (u64), [1]=ptr_B (u64), [2]=ptr_C (u64), [3]=N (u32).
[[nodiscard]] inline std::vector<Instruction> build_vector_add_f32_program() {
    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),          // idx = bx*bdim + tx
        /* 4 */ Instruction::make_ld_param_u32(4, 3),                       // N
        /* 5 */ Instruction::make_alu3(Opcode::SET_GE_I32, 5, 3, 4),        // idx >= N
        /* 6 */ Instruction::make_bra(17, 5, 17),                           // guard tail threads
        /* 7 */ Instruction::make_ld_param_u64(6, 0),                       // R6:R7   = A
        /* 8 */ Instruction::make_ld_param_u64(8, 1),                       // R8:R9   = B
        /* 9 */ Instruction::make_ld_param_u64(10, 2),                      // R10:R11 = C
        /*10 */ Instruction::make_addr_add_u32(12, 6, 3, 4),               // &A[idx]
        /*11 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 14, 12),      // A[idx]
        /*12 */ Instruction::make_addr_add_u32(12, 8, 3, 4),               // &B[idx]
        /*13 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 15, 12),      // B[idx]
        /*14 */ Instruction::make_alu3(Opcode::FADD, 14, 14, 15),           // A[idx] + B[idx]
        /*15 */ Instruction::make_addr_add_u32(12, 10, 3, 4),              // &C[idx]
        /*16 */ Instruction::make_store(Opcode::ST_GLOBAL_F32, 12, 14),     // C[idx] = sum
        /*17 */ Instruction::make_exit()
    };
}

/// Build FP64 vector_add kernel (even-aligned 64-bit register pairs).
/// Kernel params: [0]=ptr_A (u64), [1]=ptr_B (u64), [2]=ptr_C (u64), [3]=N (u32).
[[nodiscard]] inline std::vector<Instruction> build_vector_add_f64_program() {
    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),          // idx = bx*bdim + tx
        /* 4 */ Instruction::make_ld_param_u32(4, 3),                       // N
        /* 5 */ Instruction::make_alu3(Opcode::SET_GE_I32, 5, 3, 4),        // idx >= N
        /* 6 */ Instruction::make_bra(17, 5, 17),                           // guard tail threads
        /* 7 */ Instruction::make_ld_param_u64(6, 0),                       // R6:R7   = A
        /* 8 */ Instruction::make_ld_param_u64(8, 1),                       // R8:R9   = B
        /* 9 */ Instruction::make_ld_param_u64(10, 2),                      // R10:R11 = C
        /*10 */ Instruction::make_addr_add_u32(12, 6, 3, 8),               // &A[idx] (8 B/double)
        /*11 */ Instruction::make_load(Opcode::LD_GLOBAL_F64, 14, 12),      // R14:R15 = A[idx]
        /*12 */ Instruction::make_addr_add_u32(12, 8, 3, 8),               // &B[idx]
        /*13 */ Instruction::make_load(Opcode::LD_GLOBAL_F64, 16, 12),      // R16:R17 = B[idx]
        /*14 */ Instruction::make_alu3(Opcode::DADD, 14, 14, 16),           // R14:R15 = A + B
        /*15 */ Instruction::make_addr_add_u32(12, 10, 3, 8),              // &C[idx]
        /*16 */ Instruction::make_store(Opcode::ST_GLOBAL_F64, 12, 14),     // C[idx] = sum
        /*17 */ Instruction::make_exit()
    };
}

} // namespace jpgpu::workloads

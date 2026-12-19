#pragma once
/// @file reduction.hpp
/// @brief JP-ISA parallel tree reduction kernel (FP32, shared memory + BARRIER).

#include "compute/instruction.hpp"

#include <vector>

namespace jpgpu::workloads {

/// Build sequential-addressing FP32 block reduction kernel.
/// Requires power-of-2 blockDim.x and shared_mem_bytes >= blockDim.x * sizeof(float).
/// Writes one partial sum per block to partial_sums[blockIdx.x].
/// Kernel params: [0]=in_ptr (u64), [1]=partial_sums_ptr (u64), [2]=N (u32).
[[nodiscard]] inline std::vector<Instruction> build_reduction_f32_program() {
    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),          // idx = bx*bdim + tx
        /* 4 */ Instruction::make_ld_param_u32(4, 2),                       // N
        /* 5 */ Instruction::make_mov_imm_f32(5, 0.0f),                     // val = 0.0f
        /* 6 */ Instruction::make_alu3(Opcode::SET_LT_I32, 6, 3, 4),        // idx < N
        /* 7 */ Instruction::make_bra(9, 6, 12),
        /* 8 */ Instruction::make_bra(12, kInvalidReg, 12),                 // OOB keeps 0.0f
        /* 9 */ Instruction::make_ld_param_u64(8, 0),                       // R8:R9 = in
        /*10 */ Instruction::make_addr_add_u32(10, 8, 3, 4),                // &in[idx]
        /*11 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 5, 10),       // val = in[idx]
        /*12 */ Instruction::make_shift_imm(Opcode::ISHL_IMM, 7, 2, 2),     // tid * 4 bytes
        /*13 */ Instruction::make_store(Opcode::ST_SHARED_F32, 7, 5),       // sdata[tid] = val
        /*14 */ Instruction::make_barrier(),
        /*15 */ Instruction::make_shift_imm(Opcode::ISHR_IMM, 12, 1, 1),    // s = blockDim.x >> 1
        /*16 */ Instruction::make_mov_imm_u32(13, 0),                       // zero constant
        // Reduction loop header (PC 17)
        /*17 */ Instruction::make_alu3(Opcode::SET_GE_I32, 6, 13, 12),      // 0 >= s
        /*18 */ Instruction::make_bra(31, 6, 31),                           // uniform exit
        /*19 */ Instruction::make_alu3(Opcode::SET_LT_I32, 6, 2, 12),       // tid < s
        /*20 */ Instruction::make_bra(22, 6, 28),
        /*21 */ Instruction::make_bra(28, kInvalidReg, 28),                 // skip update
        /*22 */ Instruction::make_load(Opcode::LD_SHARED_F32, 5, 7),        // sdata[tid]
        /*23 */ Instruction::make_alu3(Opcode::IADD, 14, 2, 12),            // tid + s
        /*24 */ Instruction::make_shift_imm(Opcode::ISHL_IMM, 14, 14, 2),   // (tid + s) * 4
        /*25 */ Instruction::make_load(Opcode::LD_SHARED_F32, 15, 14),      // sdata[tid + s]
        /*26 */ Instruction::make_alu3(Opcode::FADD, 5, 5, 15),
        /*27 */ Instruction::make_store(Opcode::ST_SHARED_F32, 7, 5),       // sdata[tid] = sum
        /*28 */ Instruction::make_barrier(),
        /*29 */ Instruction::make_shift_imm(Opcode::ISHR_IMM, 12, 12, 1),   // s >>= 1
        /*30 */ Instruction::make_bra(17, kInvalidReg, 17),                 // repeat loop
        // Store block result from thread 0
        /*31 */ Instruction::make_alu3(Opcode::SET_EQ_I32, 6, 2, 13),       // tid == 0
        /*32 */ Instruction::make_bra(34, 6, 38),
        /*33 */ Instruction::make_bra(38, kInvalidReg, 38),
        /*34 */ Instruction::make_load(Opcode::LD_SHARED_F32, 5, 7),        // sdata[0]
        /*35 */ Instruction::make_ld_param_u64(8, 1),                       // R8:R9 = partial_sums
        /*36 */ Instruction::make_addr_add_u32(10, 8, 0, 4),                // &partial_sums[bx]
        /*37 */ Instruction::make_store(Opcode::ST_GLOBAL_F32, 10, 5),
        /*38 */ Instruction::make_exit()
    };
}

} // namespace jpgpu::workloads

#pragma once
/// @file graph_workloads.hpp
/// @brief CSR Graph Analytics workloads in JP-ISA (BFS, PageRank, SSSP) using global atomics.

#include "compute/instruction.hpp"

#include <cstdint>
#include <vector>

namespace jpgpu::workloads {

/// Sentinel infinity distance chosen to prevent uint32 overflow on edge relaxation.
inline constexpr uint32_t kGraphInf = 0x3FFFFFFFu;

/// Level-synchronous push BFS kernel on a CSR graph using ATOM_CAS_U32 + ATOM_ADD_U32.
/// Kernel params:
///   [0]=row_ptr (u64, uint32[V+1]), [1]=col_idx (u64, uint32[E]),
///   [2]=dist (u64, uint32[V]),      [3]=changed (u64, uint32[1]),
///   [4]=num_verts (u32),            [5]=curr_level (u32).
/// Requires regs_per_thread >= 28.
[[nodiscard]] inline std::vector<Instruction> build_bfs_level_csr_program() {
    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),           // u = bx*bdim + tx
        /* 4 */ Instruction::make_ld_param_u32(4, 4),                       // V
        /* 5 */ Instruction::make_alu3(Opcode::SET_GE_I32, 5, 3, 4),        // u >= V
        /* 6 */ Instruction::make_bra(35, 5, 35),
        /* 7 */ Instruction::make_ld_param_u64(8, 2),                       // R8:R9 = dist
        /* 8 */ Instruction::make_addr_add_u32(10, 8, 3, 4),                // &dist[u]
        /* 9 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 6, 10),       // du = dist[u]
        /*10 */ Instruction::make_ld_param_u32(7, 5),                       // curr_level
        /*11 */ Instruction::make_alu3(Opcode::SET_EQ_I32, 5, 6, 7),        // du == curr_level
        /*12 */ Instruction::make_bra(14, 5, 35),
        /*13 */ Instruction::make_bra(35, kInvalidReg, 35),
        /*14 */ Instruction::make_ld_param_u64(12, 0),                      // R12:R13 = row_ptr
        /*15 */ Instruction::make_addr_add_u32(14, 12, 3, 4),               // &row_ptr[u]
        /*16 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 16, 14, 0),   // e = row_ptr[u]
        /*17 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 17, 14, 4),   // end = row_ptr[u+1]
        /*18 */ Instruction::make_ld_param_u64(18, 1),                      // R18:R19 = col_idx
        /*19 */ Instruction::make_ld_param_u64(20, 3),                      // R20:R21 = changed
        /*20 */ Instruction::make_mov_imm_u32(22, kGraphInf),               // INF
        /*21 */ Instruction::make_iadd_imm(23, 7, 1),                       // next_level
        /*22 */ Instruction::make_mov_imm_u32(24, 1),                       // 1
        // Edge loop (PC 23)
        /*23 */ Instruction::make_alu3(Opcode::SET_GE_I32, 5, 16, 17),      // e >= end
        /*24 */ Instruction::make_bra(35, 5, 35),
        /*25 */ Instruction::make_addr_add_u32(14, 18, 16, 4),              // &col_idx[e]
        /*26 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 25, 14),      // v = col_idx[e]
        /*27 */ Instruction::make_addr_add_u32(10, 8, 25, 4),               // &dist[v]
        /*28 */ Instruction::make_atomic_cas(26, 10, 22, 23),               // old = CAS(&dist[v], INF, next)
        /*29 */ Instruction::make_alu3(Opcode::SET_EQ_I32, 5, 26, 22),      // old == INF?
        /*30 */ Instruction::make_bra(32, 5, 33),
        /*31 */ Instruction::make_bra(33, kInvalidReg, 33),
        /*32 */ Instruction::make_atomic(Opcode::ATOM_ADD_U32, 27, 20, 24), // changed[0]++
        /*33 */ Instruction::make_iadd_imm(16, 16, 1),                      // e++
        /*34 */ Instruction::make_bra(23, kInvalidReg, 23),
        /*35 */ Instruction::make_exit()
    };
}

/// One push PageRank iteration on a CSR graph using ATOM_ADD_F32.
/// Kernel params:
///   [0]=row_ptr (u64, uint32[V+1]),    [1]=col_idx (u64, uint32[E]),
///   [2]=out_contrib (u64, float[V]),   [3]=next_rank (u64, float[V]),
///   [4]=num_verts (u32).
/// Requires regs_per_thread >= 24.
[[nodiscard]] inline std::vector<Instruction> build_pagerank_push_csr_program() {
    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),           // u
        /* 4 */ Instruction::make_ld_param_u32(4, 4),                       // V
        /* 5 */ Instruction::make_alu3(Opcode::SET_GE_I32, 5, 3, 4),        // u >= V
        /* 6 */ Instruction::make_bra(24, 5, 24),
        /* 7 */ Instruction::make_ld_param_u64(8, 2),                       // R8:R9 = out_contrib
        /* 8 */ Instruction::make_addr_add_u32(10, 8, 3, 4),
        /* 9 */ Instruction::make_load(Opcode::LD_GLOBAL_F32, 6, 10),       // c = out_contrib[u]
        /*10 */ Instruction::make_ld_param_u64(12, 0),                      // R12:R13 = row_ptr
        /*11 */ Instruction::make_addr_add_u32(10, 12, 3, 4),
        /*12 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 16, 10, 0),   // e = row_ptr[u]
        /*13 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 17, 10, 4),   // end = row_ptr[u+1]
        /*14 */ Instruction::make_ld_param_u64(18, 1),                      // R18:R19 = col_idx
        /*15 */ Instruction::make_ld_param_u64(20, 3),                      // R20:R21 = next_rank
        // Edge loop (PC 16)
        /*16 */ Instruction::make_alu3(Opcode::SET_GE_I32, 5, 16, 17),      // e >= end
        /*17 */ Instruction::make_bra(24, 5, 24),
        /*18 */ Instruction::make_addr_add_u32(10, 18, 16, 4),              // &col_idx[e]
        /*19 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 7, 10),       // v = col_idx[e]
        /*20 */ Instruction::make_addr_add_u32(10, 20, 7, 4),               // &next_rank[v]
        /*21 */ Instruction::make_atomic(Opcode::ATOM_ADD_F32, 14, 10, 6),  // atomicAdd(&next_rank[v], c)
        /*22 */ Instruction::make_iadd_imm(16, 16, 1),
        /*23 */ Instruction::make_bra(16, kInvalidReg, 16),
        /*24 */ Instruction::make_exit()
    };
}

/// One Bellman-Ford relaxation iteration for weighted SSSP on a CSR graph using ATOM_MIN_U32.
/// Kernel params:
///   [0]=row_ptr (u64, uint32[V+1]), [1]=col_idx (u64, uint32[E]),
///   [2]=weights (u64, uint32[E]),   [3]=dist (u64, uint32[V]),
///   [4]=changed (u64, uint32[1]),   [5]=num_verts (u32).
/// Requires regs_per_thread >= 32.
[[nodiscard]] inline std::vector<Instruction> build_sssp_relax_csr_program() {
    return {
        /* 0 */ Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        /* 1 */ Instruction::make_mov_sr(1, SpecialReg::BlockDimX),
        /* 2 */ Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),
        /* 3 */ Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),           // u
        /* 4 */ Instruction::make_ld_param_u32(4, 5),                       // V
        /* 5 */ Instruction::make_alu3(Opcode::SET_GE_I32, 5, 3, 4),        // u >= V
        /* 6 */ Instruction::make_bra(37, 5, 37),
        /* 7 */ Instruction::make_ld_param_u64(8, 3),                       // R8:R9 = dist
        /* 8 */ Instruction::make_addr_add_u32(10, 8, 3, 4),
        /* 9 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 6, 10),       // du = dist[u]
        /*10 */ Instruction::make_mov_imm_u32(22, kGraphInf),
        /*11 */ Instruction::make_alu3(Opcode::SET_LT_I32, 5, 6, 22),       // du < INF
        /*12 */ Instruction::make_bra(14, 5, 37),
        /*13 */ Instruction::make_bra(37, kInvalidReg, 37),
        /*14 */ Instruction::make_ld_param_u64(12, 0),                      // R12:R13 = row_ptr
        /*15 */ Instruction::make_addr_add_u32(14, 12, 3, 4),
        /*16 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 16, 14, 0),   // e = row_ptr[u]
        /*17 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 17, 14, 4),   // end = row_ptr[u+1]
        /*18 */ Instruction::make_ld_param_u64(18, 1),                      // R18:R19 = col_idx
        /*19 */ Instruction::make_ld_param_u64(20, 2),                      // R20:R21 = weights
        /*20 */ Instruction::make_ld_param_u64(24, 4),                      // R24:R25 = changed
        /*21 */ Instruction::make_mov_imm_u32(23, 1),                       // 1
        // Edge loop (PC 22)
        /*22 */ Instruction::make_alu3(Opcode::SET_GE_I32, 5, 16, 17),      // e >= end
        /*23 */ Instruction::make_bra(37, 5, 37),
        /*24 */ Instruction::make_addr_add_u32(14, 18, 16, 4),
        /*25 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 26, 14),      // v = col_idx[e]
        /*26 */ Instruction::make_addr_add_u32(14, 20, 16, 4),
        /*27 */ Instruction::make_load(Opcode::LD_GLOBAL_I32, 27, 14),      // w = weights[e]
        /*28 */ Instruction::make_alu3(Opcode::IADD, 28, 6, 27),            // cand = du + w
        /*29 */ Instruction::make_addr_add_u32(10, 8, 26, 4),               // &dist[v]
        /*30 */ Instruction::make_atomic(Opcode::ATOM_MIN_U32, 29, 10, 28), // old = atomicMin(&dist[v], cand)
        /*31 */ Instruction::make_alu3(Opcode::SET_LT_I32, 5, 28, 29),      // cand < old
        /*32 */ Instruction::make_bra(34, 5, 35),
        /*33 */ Instruction::make_bra(35, kInvalidReg, 35),
        /*34 */ Instruction::make_atomic(Opcode::ATOM_ADD_U32, 30, 24, 23), // changed[0]++
        /*35 */ Instruction::make_iadd_imm(16, 16, 1),
        /*36 */ Instruction::make_bra(22, kInvalidReg, 22),
        /*37 */ Instruction::make_exit()
    };
}

} // namespace jpgpu::workloads

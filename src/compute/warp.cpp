/// @file warp.cpp
/// @brief Functional SIMT warp execution engine with 32-bit paired registers and SIMT stack.

#include "compute/warp.hpp"

#include <bit>
#include <stdexcept>
#include <string>

namespace jpgpu {

Warp::Warp(uint32_t warp_id,
           uint32_t warp_size,
           uint32_t regs_per_thread,
           Dim3 block_idx,
           Dim3 block_dim,
           Dim3 grid_dim,
           std::vector<Dim3> thread_coords,
           uint64_t initial_active_mask)
    : warp_id_(warp_id)
    , warp_size_(warp_size)
    , regs_per_thread_(regs_per_thread)
    , block_idx_(block_idx)
    , block_dim_(block_dim)
    , grid_dim_(grid_dim)
    , thread_coords_(std::move(thread_coords))
    , regs_(static_cast<size_t>(warp_size) * regs_per_thread, 0u)
{
    if (warp_size == 0 || warp_size > 64u) {
        throw std::runtime_error("Warp size must be in [1, 64]");
    }
    if (regs_per_thread < 2u) {
        throw std::runtime_error("Warp regs_per_thread must be >= 2");
    }
    if (thread_coords_.size() != warp_size) {
        throw std::runtime_error("Warp thread_coords size must equal warp_size");
    }
    if (initial_active_mask != 0) {
        stack_.push_back(SimtEntry{
            std::numeric_limits<uint32_t>::max(),
            0u,
            initial_active_mask
        });
    }
}

uint32_t Warp::current_pc() const {
    if (stack_.empty()) {
        throw std::runtime_error("Warp::current_pc called on finished warp");
    }
    return stack_.back().next_pc;
}

uint64_t Warp::active_mask() const noexcept {
    if (stack_.empty()) {
        return 0;
    }
    return stack_.back().active_mask;
}

uint32_t Warp::read_u32(uint32_t lane, uint16_t reg) const {
    if (lane >= warp_size_ || reg >= regs_per_thread_) {
        throw std::runtime_error("Warp::read_u32 out-of-bounds lane or register");
    }
    return regs_[static_cast<size_t>(lane) * regs_per_thread_ + reg];
}

void Warp::write_u32(uint32_t lane, uint16_t reg, uint32_t val) {
    if (lane >= warp_size_ || reg >= regs_per_thread_) {
        throw std::runtime_error("Warp::write_u32 out-of-bounds lane or register");
    }
    regs_[static_cast<size_t>(lane) * regs_per_thread_ + reg] = val;
}

int32_t Warp::read_i32(uint32_t lane, uint16_t reg) const {
    return static_cast<int32_t>(read_u32(lane, reg));
}

void Warp::write_i32(uint32_t lane, uint16_t reg, int32_t val) {
    write_u32(lane, reg, static_cast<uint32_t>(val));
}

float Warp::read_f32(uint32_t lane, uint16_t reg) const {
    return std::bit_cast<float>(read_u32(lane, reg));
}

void Warp::write_f32(uint32_t lane, uint16_t reg, float val) {
    write_u32(lane, reg, std::bit_cast<uint32_t>(val));
}

uint64_t Warp::read_u64(uint32_t lane, uint16_t even_reg) const {
    if ((even_reg % 2u) != 0) {
        throw std::runtime_error("Warp::read_u64 register must be even-aligned");
    }
    const uint64_t lo = read_u32(lane, even_reg);
    const uint64_t hi = read_u32(lane, static_cast<uint16_t>(even_reg + 1u));
    return lo | (hi << 32);
}

void Warp::write_u64(uint32_t lane, uint16_t even_reg, uint64_t val) {
    if ((even_reg % 2u) != 0) {
        throw std::runtime_error("Warp::write_u64 register must be even-aligned");
    }
    write_u32(lane, even_reg, static_cast<uint32_t>(val & 0xFFFFFFFFu));
    write_u32(lane, static_cast<uint16_t>(even_reg + 1u), static_cast<uint32_t>(val >> 32));
}

double Warp::read_f64(uint32_t lane, uint16_t even_reg) const {
    return std::bit_cast<double>(read_u64(lane, even_reg));
}

void Warp::write_f64(uint32_t lane, uint16_t even_reg, double val) {
    write_u64(lane, even_reg, std::bit_cast<uint64_t>(val));
}

uint32_t Warp::read_special_reg(uint32_t lane, SpecialReg sr) const {
    const Dim3& t = thread_coords_[lane];
    switch (sr) {
        case SpecialReg::ThreadIdxX: return t.x;
        case SpecialReg::ThreadIdxY: return t.y;
        case SpecialReg::ThreadIdxZ: return t.z;
        case SpecialReg::BlockIdxX:  return block_idx_.x;
        case SpecialReg::BlockIdxY:  return block_idx_.y;
        case SpecialReg::BlockIdxZ:  return block_idx_.z;
        case SpecialReg::BlockDimX:  return block_dim_.x;
        case SpecialReg::BlockDimY:  return block_dim_.y;
        case SpecialReg::BlockDimZ:  return block_dim_.z;
        case SpecialReg::GridDimX:   return grid_dim_.x;
        case SpecialReg::GridDimY:   return grid_dim_.y;
        case SpecialReg::GridDimZ:   return grid_dim_.z;
        case SpecialReg::LaneId:     return lane;
    }
    return 0;
}

void Warp::pop_completed_frames() noexcept {
    while (!stack_.empty()) {
        stack_.back().active_mask &= ~exited_mask_;
        if (stack_.back().active_mask == 0 ||
            stack_.back().next_pc == stack_.back().reconverge_pc) {
            stack_.pop_back();
        } else {
            break;
        }
    }
}

void Warp::execute_step(const std::vector<Instruction>& program,
                        const std::vector<uint64_t>& kernel_params,
                        MemorySpace& global_mem,
                        MemorySpace& shared_mem) {
    if (finished() || at_barrier_) {
        return;
    }

    pop_completed_frames();
    if (stack_.empty()) {
        return;
    }

    const uint32_t pc = stack_.back().next_pc;
    if (pc >= program.size()) {
        throw std::runtime_error("Warp PC out of program bounds: " + std::to_string(pc));
    }

    const Instruction& inst = program[pc];
    inst.validate(regs_per_thread_);

    const uint64_t mask = stack_.back().active_mask;
    ++instructions_executed_;

    if (inst.opcode == Opcode::EXIT) {
        exited_mask_ |= mask;
        stack_.pop_back();
        pop_completed_frames();
        return;
    }

    if (inst.opcode == Opcode::BARRIER) {
        at_barrier_ = true;
        stack_.back().next_pc = pc + 1u;
        pop_completed_frames();
        return;
    }

    if (inst.opcode == Opcode::BRA) {
        uint64_t taken_mask = 0;
        if (inst.src1 == kInvalidReg) {
            taken_mask = mask;
        } else {
            for (uint32_t lane = 0; lane < warp_size_; ++lane) {
                const uint64_t bit = 1ULL << lane;
                if ((mask & bit) != 0 && read_u32(lane, inst.src1) != 0) {
                    taken_mask |= bit;
                }
            }
        }
        const uint64_t fallthrough_mask = mask & ~taken_mask;

        if (fallthrough_mask == 0) {
            stack_.back().next_pc = inst.target_pc;
        } else if (taken_mask == 0) {
            stack_.back().next_pc = pc + 1u;
        } else {
            const uint32_t reconv = inst.reconverge_pc;
            stack_.back().next_pc = reconv;
            if (inst.target_pc != reconv) {
                stack_.push_back(SimtEntry{reconv, inst.target_pc, taken_mask});
            }
            if ((pc + 1u) != reconv) {
                stack_.push_back(SimtEntry{reconv, pc + 1u, fallthrough_mask});
            }
        }
        pop_completed_frames();
        return;
    }

    // Warp-level register shuffle: snapshot src1 across all lanes before writing dst.
    if (inst.opcode == Opcode::SHFL_DOWN_F32 || inst.opcode == Opcode::SHFL_XOR_F32) {
        std::vector<float> snap(warp_size_, 0.0f);
        for (uint32_t lane = 0; lane < warp_size_; ++lane) {
            snap[lane] = read_f32(lane, inst.src1);
        }
        for (uint32_t lane = 0; lane < warp_size_; ++lane) {
            if ((mask & (1ULL << lane)) == 0) {
                continue;
            }
            uint32_t src_lane = lane;
            if (inst.opcode == Opcode::SHFL_DOWN_F32) {
                const uint64_t candidate = static_cast<uint64_t>(lane) + inst.imm_u32;
                if (candidate < warp_size_) {
                    src_lane = static_cast<uint32_t>(candidate);
                }
            } else {
                const uint32_t candidate = lane ^ inst.imm_u32;
                if (candidate < warp_size_ && (mask & (1ULL << candidate)) != 0) {
                    src_lane = candidate;
                }
            }
            write_f32(lane, inst.dst, snap[src_lane]);
        }
        stack_.back().next_pc = pc + 1u;
        pop_completed_frames();
        return;
    }

    // Per-lane execution for arithmetic, special-register, and memory operations.
    for (uint32_t lane = 0; lane < warp_size_; ++lane) {
        if ((mask & (1ULL << lane)) == 0) {
            continue;
        }

        switch (inst.opcode) {
            case Opcode::NOP:
                break;

            case Opcode::MOV_IMM_U32:
                write_u32(lane, inst.dst, inst.imm_u32);
                break;

            case Opcode::MOV_IMM_F32:
                write_f32(lane, inst.dst, inst.imm_f32);
                break;

            case Opcode::MOV_IMM_F64:
                write_f64(lane, inst.dst, inst.imm_f64);
                break;

            case Opcode::MOV_SR:
                write_u32(lane, inst.dst, read_special_reg(lane, inst.special_reg));
                break;

            case Opcode::LD_PARAM_U32:
                if (inst.imm_u32 >= kernel_params.size()) {
                    throw std::runtime_error("LD_PARAM_U32 parameter index out of bounds");
                }
                write_u32(lane, inst.dst, static_cast<uint32_t>(kernel_params[inst.imm_u32]));
                break;

            case Opcode::LD_PARAM_U64:
                if (inst.imm_u32 >= kernel_params.size()) {
                    throw std::runtime_error("LD_PARAM_U64 parameter index out of bounds");
                }
                write_u64(lane, inst.dst, kernel_params[inst.imm_u32]);
                break;

            case Opcode::IADD:
                write_i32(lane, inst.dst, read_i32(lane, inst.src1) + read_i32(lane, inst.src2));
                break;

            case Opcode::ISUB:
                write_i32(lane, inst.dst, read_i32(lane, inst.src1) - read_i32(lane, inst.src2));
                break;

            case Opcode::IMUL:
                write_i32(lane, inst.dst, read_i32(lane, inst.src1) * read_i32(lane, inst.src2));
                break;

            case Opcode::IMAD:
                write_i32(lane, inst.dst,
                          read_i32(lane, inst.src1) * read_i32(lane, inst.src2) +
                          read_i32(lane, inst.src3));
                break;

            case Opcode::IADD_IMM:
                write_i32(lane, inst.dst, read_i32(lane, inst.src1) + inst.imm_i32);
                break;

            case Opcode::ISHL_IMM:
                write_u32(lane, inst.dst,
                          inst.imm_u32 >= 32u ? 0u : (read_u32(lane, inst.src1) << inst.imm_u32));
                break;

            case Opcode::ISHR_IMM:
                write_u32(lane, inst.dst,
                          inst.imm_u32 >= 32u ? 0u : (read_u32(lane, inst.src1) >> inst.imm_u32));
                break;

            case Opcode::SET_LT_I32:
                write_u32(lane, inst.dst,
                          read_i32(lane, inst.src1) < read_i32(lane, inst.src2) ? 1u : 0u);
                break;

            case Opcode::SET_GE_I32:
                write_u32(lane, inst.dst,
                          read_i32(lane, inst.src1) >= read_i32(lane, inst.src2) ? 1u : 0u);
                break;

            case Opcode::SET_EQ_I32:
                write_u32(lane, inst.dst,
                          read_i32(lane, inst.src1) == read_i32(lane, inst.src2) ? 1u : 0u);
                break;

            case Opcode::ADDR_ADD_U32: {
                const uint64_t base = read_u64(lane, inst.src1);
                const uint64_t idx = static_cast<uint64_t>(read_u32(lane, inst.src2));
                write_u64(lane, inst.dst, base + idx * static_cast<uint64_t>(inst.imm_u32));
                break;
            }

            case Opcode::FADD:
                write_f32(lane, inst.dst, read_f32(lane, inst.src1) + read_f32(lane, inst.src2));
                break;

            case Opcode::FSUB:
                write_f32(lane, inst.dst, read_f32(lane, inst.src1) - read_f32(lane, inst.src2));
                break;

            case Opcode::FMUL:
                write_f32(lane, inst.dst, read_f32(lane, inst.src1) * read_f32(lane, inst.src2));
                break;

            case Opcode::FFMA:
                write_f32(lane, inst.dst,
                          read_f32(lane, inst.src1) * read_f32(lane, inst.src2) +
                          read_f32(lane, inst.src3));
                break;

            case Opcode::DADD:
                write_f64(lane, inst.dst, read_f64(lane, inst.src1) + read_f64(lane, inst.src2));
                break;

            case Opcode::DSUB:
                write_f64(lane, inst.dst, read_f64(lane, inst.src1) - read_f64(lane, inst.src2));
                break;

            case Opcode::DMUL:
                write_f64(lane, inst.dst, read_f64(lane, inst.src1) * read_f64(lane, inst.src2));
                break;

            case Opcode::DFMA:
                write_f64(lane, inst.dst,
                          read_f64(lane, inst.src1) * read_f64(lane, inst.src2) +
                          read_f64(lane, inst.src3));
                break;

            case Opcode::LD_GLOBAL_I32: {
                const uint64_t addr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                write_i32(lane, inst.dst, global_mem.read_i32(addr));
                break;
            }

            case Opcode::ST_GLOBAL_I32: {
                const uint64_t addr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                global_mem.write_i32(addr, read_i32(lane, inst.src2));
                break;
            }

            case Opcode::LD_GLOBAL_F32: {
                const uint64_t addr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                write_f32(lane, inst.dst, global_mem.read_f32(addr));
                break;
            }

            case Opcode::ST_GLOBAL_F32: {
                const uint64_t addr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                global_mem.write_f32(addr, read_f32(lane, inst.src2));
                break;
            }

            case Opcode::LD_GLOBAL_F64: {
                const uint64_t addr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                write_f64(lane, inst.dst, global_mem.read_f64(addr));
                break;
            }

            case Opcode::ST_GLOBAL_F64: {
                const uint64_t addr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                global_mem.write_f64(addr, read_f64(lane, inst.src2));
                break;
            }

            case Opcode::LD_SHARED_F32: {
                const int64_t offset = static_cast<int64_t>(read_u32(lane, inst.src1)) + inst.imm_i32;
                if (offset < 0) {
                    throw std::runtime_error("Negative shared memory offset in LD_SHARED_F32");
                }
                write_f32(lane, inst.dst, shared_mem.read_f32(static_cast<uint64_t>(offset)));
                break;
            }

            case Opcode::ST_SHARED_F32: {
                const int64_t offset = static_cast<int64_t>(read_u32(lane, inst.src1)) + inst.imm_i32;
                if (offset < 0) {
                    throw std::runtime_error("Negative shared memory offset in ST_SHARED_F32");
                }
                shared_mem.write_f32(static_cast<uint64_t>(offset), read_f32(lane, inst.src2));
                break;
            }

            case Opcode::LD_SHARED_F64: {
                const int64_t offset = static_cast<int64_t>(read_u32(lane, inst.src1)) + inst.imm_i32;
                if (offset < 0) {
                    throw std::runtime_error("Negative shared memory offset in LD_SHARED_F64");
                }
                write_f64(lane, inst.dst, shared_mem.read_f64(static_cast<uint64_t>(offset)));
                break;
            }

            case Opcode::ST_SHARED_F64: {
                const int64_t offset = static_cast<int64_t>(read_u32(lane, inst.src1)) + inst.imm_i32;
                if (offset < 0) {
                    throw std::runtime_error("Negative shared memory offset in ST_SHARED_F64");
                }
                shared_mem.write_f64(static_cast<uint64_t>(offset), read_f64(lane, inst.src2));
                break;
            }

            case Opcode::CP_ASYNC_F32: {
                const uint64_t gaddr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                const uint32_t soff = read_u32(lane, inst.src2);
                shared_mem.write_f32(static_cast<uint64_t>(soff), global_mem.read_f32(gaddr));
                break;
            }

            case Opcode::CP_ASYNC_COMMIT:
            case Opcode::CP_ASYNC_WAIT:
            case Opcode::SHFL_DOWN_F32:
            case Opcode::SHFL_XOR_F32:
                break;

            case Opcode::ATOM_ADD_U32: {
                const uint64_t addr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                const uint32_t old_val = global_mem.read_u32(addr);
                global_mem.write_u32(addr, old_val + read_u32(lane, inst.src2));
                write_u32(lane, inst.dst, old_val);
                break;
            }

            case Opcode::ATOM_ADD_F32: {
                const uint64_t addr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                const float old_val = global_mem.read_f32(addr);
                global_mem.write_f32(addr, old_val + read_f32(lane, inst.src2));
                write_f32(lane, inst.dst, old_val);
                break;
            }

            case Opcode::ATOM_MIN_U32: {
                const uint64_t addr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                const uint32_t old_val = global_mem.read_u32(addr);
                const uint32_t cand = read_u32(lane, inst.src2);
                global_mem.write_u32(addr, std::min(old_val, cand));
                write_u32(lane, inst.dst, old_val);
                break;
            }

            case Opcode::ATOM_CAS_U32: {
                const uint64_t addr = static_cast<uint64_t>(
                    static_cast<int64_t>(read_u64(lane, inst.src1)) + inst.imm_i32);
                const uint32_t old_val = global_mem.read_u32(addr);
                if (old_val == read_u32(lane, inst.src2)) {
                    global_mem.write_u32(addr, read_u32(lane, inst.src3));
                }
                write_u32(lane, inst.dst, old_val);
                break;
            }

            case Opcode::BRA:
            case Opcode::BARRIER:
            case Opcode::EXIT:
                break;
        }
    }

    stack_.back().next_pc = pc + 1u;
    pop_completed_frames();
}

} // namespace jpgpu

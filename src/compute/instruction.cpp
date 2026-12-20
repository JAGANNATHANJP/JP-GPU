/// @file instruction.cpp
/// @brief Implementation of JP-ISA instruction metadata, register expansion, and validation.

#include "compute/instruction.hpp"

#include <sstream>
#include <stdexcept>

namespace jpgpu {

namespace {

bool dst_is_64bit(Opcode op) noexcept {
    switch (op) {
        case Opcode::MOV_IMM_F64:
        case Opcode::LD_PARAM_U64:
        case Opcode::ADDR_ADD_U32:
        case Opcode::DADD:
        case Opcode::DSUB:
        case Opcode::DMUL:
        case Opcode::DFMA:
        case Opcode::LD_GLOBAL_F64:
        case Opcode::LD_SHARED_F64:
            return true;
        default:
            return false;
    }
}

bool src1_is_64bit(Opcode op) noexcept {
    switch (op) {
        case Opcode::ADDR_ADD_U32:
        case Opcode::DADD:
        case Opcode::DSUB:
        case Opcode::DMUL:
        case Opcode::DFMA:
        case Opcode::LD_GLOBAL_I32:
        case Opcode::ST_GLOBAL_I32:
        case Opcode::LD_GLOBAL_F32:
        case Opcode::ST_GLOBAL_F32:
        case Opcode::LD_GLOBAL_F64:
        case Opcode::ST_GLOBAL_F64:
        case Opcode::CP_ASYNC_F32:
        case Opcode::ATOM_ADD_U32:
        case Opcode::ATOM_ADD_F32:
        case Opcode::ATOM_MIN_U32:
        case Opcode::ATOM_CAS_U32:
            return true;
        default:
            return false;
    }
}

bool src2_is_64bit(Opcode op) noexcept {
    switch (op) {
        case Opcode::DADD:
        case Opcode::DSUB:
        case Opcode::DMUL:
        case Opcode::DFMA:
        case Opcode::ST_GLOBAL_F64:
        case Opcode::ST_SHARED_F64:
            return true;
        default:
            return false;
    }
}

bool src3_is_64bit(Opcode op) noexcept {
    return op == Opcode::DFMA;
}

bool has_dst(Opcode op) noexcept {
    switch (op) {
        case Opcode::NOP:
        case Opcode::ST_GLOBAL_I32:
        case Opcode::ST_GLOBAL_F32:
        case Opcode::ST_GLOBAL_F64:
        case Opcode::ST_SHARED_F32:
        case Opcode::ST_SHARED_F64:
        case Opcode::CP_ASYNC_F32:
        case Opcode::CP_ASYNC_COMMIT:
        case Opcode::CP_ASYNC_WAIT:
        case Opcode::BRA:
        case Opcode::BARRIER:
        case Opcode::EXIT:
            return false;
        default:
            return true;
    }
}

void append_reg(std::vector<uint16_t>& out, uint16_t reg, bool is_64bit) {
    if (reg == kInvalidReg) {
        return;
    }
    out.push_back(reg);
    if (is_64bit) {
        out.push_back(static_cast<uint16_t>(reg + 1u));
    }
}

void validate_reg_operand(const char* role, uint16_t reg, bool is_64bit,
                          uint32_t max_regs, bool required) {
    if (reg == kInvalidReg) {
        if (required) {
            throw std::runtime_error(std::string("Instruction validation error: missing ") + role);
        }
        return;
    }

    if (is_64bit) {
        if ((reg % 2u) != 0) {
            throw std::runtime_error(
                std::string("Instruction validation error: 64-bit ") + role +
                " R" + std::to_string(reg) + " must be even-aligned");
        }
        if (static_cast<uint32_t>(reg) + 1u >= max_regs) {
            throw std::runtime_error(
                std::string("Instruction validation error: 64-bit ") + role +
                " pair R" + std::to_string(reg) + ":R" + std::to_string(reg + 1u) +
                " exceeds max_registers_per_thread (" + std::to_string(max_regs) + ")");
        }
    } else if (static_cast<uint32_t>(reg) >= max_regs) {
        throw std::runtime_error(
            std::string("Instruction validation error: ") + role +
            " R" + std::to_string(reg) + " exceeds max_registers_per_thread (" +
            std::to_string(max_regs) + ")");
    }
}

} // namespace

ExecPipeline pipeline_of(Opcode op) noexcept {
    switch (op) {
        case Opcode::FADD:
        case Opcode::FSUB:
        case Opcode::FMUL:
        case Opcode::FFMA:
        case Opcode::MOV_IMM_F32:
            return ExecPipeline::FP32;

        case Opcode::DADD:
        case Opcode::DSUB:
        case Opcode::DMUL:
        case Opcode::DFMA:
        case Opcode::MOV_IMM_F64:
            return ExecPipeline::FP64;

        case Opcode::LD_GLOBAL_I32:
        case Opcode::ST_GLOBAL_I32:
        case Opcode::LD_GLOBAL_F32:
        case Opcode::ST_GLOBAL_F32:
        case Opcode::LD_GLOBAL_F64:
        case Opcode::ST_GLOBAL_F64:
        case Opcode::LD_SHARED_F32:
        case Opcode::ST_SHARED_F32:
        case Opcode::LD_SHARED_F64:
        case Opcode::ST_SHARED_F64:
        case Opcode::CP_ASYNC_F32:
        case Opcode::CP_ASYNC_COMMIT:
        case Opcode::CP_ASYNC_WAIT:
        case Opcode::ATOM_ADD_U32:
        case Opcode::ATOM_ADD_F32:
        case Opcode::ATOM_MIN_U32:
        case Opcode::ATOM_CAS_U32:
            return ExecPipeline::MEM;

        case Opcode::NOP:
        case Opcode::BRA:
        case Opcode::BARRIER:
        case Opcode::EXIT:
            return ExecPipeline::CONTROL;

        case Opcode::MOV_IMM_U32:
        case Opcode::MOV_SR:
        case Opcode::LD_PARAM_U32:
        case Opcode::LD_PARAM_U64:
        case Opcode::IADD:
        case Opcode::ISUB:
        case Opcode::IMUL:
        case Opcode::IMAD:
        case Opcode::IADD_IMM:
        case Opcode::ISHL_IMM:
        case Opcode::ISHR_IMM:
        case Opcode::SET_LT_I32:
        case Opcode::SET_GE_I32:
        case Opcode::SET_EQ_I32:
        case Opcode::ADDR_ADD_U32:
        case Opcode::SHFL_DOWN_F32:
        case Opcode::SHFL_XOR_F32:
            return ExecPipeline::INT32;
    }
    return ExecPipeline::CONTROL;
}

const char* opcode_name(Opcode op) noexcept {
    switch (op) {
        case Opcode::NOP:           return "NOP";
        case Opcode::MOV_IMM_U32:   return "MOV_IMM_U32";
        case Opcode::MOV_IMM_F32:   return "MOV_IMM_F32";
        case Opcode::MOV_IMM_F64:   return "MOV_IMM_F64";
        case Opcode::MOV_SR:        return "MOV_SR";
        case Opcode::LD_PARAM_U32:  return "LD_PARAM_U32";
        case Opcode::LD_PARAM_U64:  return "LD_PARAM_U64";
        case Opcode::IADD:          return "IADD";
        case Opcode::ISUB:          return "ISUB";
        case Opcode::IMUL:          return "IMUL";
        case Opcode::IMAD:          return "IMAD";
        case Opcode::IADD_IMM:      return "IADD_IMM";
        case Opcode::ISHL_IMM:      return "ISHL_IMM";
        case Opcode::ISHR_IMM:      return "ISHR_IMM";
        case Opcode::SET_LT_I32:    return "SET_LT_I32";
        case Opcode::SET_GE_I32:    return "SET_GE_I32";
        case Opcode::SET_EQ_I32:    return "SET_EQ_I32";
        case Opcode::ADDR_ADD_U32:  return "ADDR_ADD_U32";
        case Opcode::FADD:          return "FADD";
        case Opcode::FSUB:          return "FSUB";
        case Opcode::FMUL:          return "FMUL";
        case Opcode::FFMA:          return "FFMA";
        case Opcode::DADD:          return "DADD";
        case Opcode::DSUB:          return "DSUB";
        case Opcode::DMUL:          return "DMUL";
        case Opcode::DFMA:          return "DFMA";
        case Opcode::LD_GLOBAL_I32: return "LD_GLOBAL_I32";
        case Opcode::ST_GLOBAL_I32: return "ST_GLOBAL_I32";
        case Opcode::LD_GLOBAL_F32: return "LD_GLOBAL_F32";
        case Opcode::ST_GLOBAL_F32: return "ST_GLOBAL_F32";
        case Opcode::LD_GLOBAL_F64: return "LD_GLOBAL_F64";
        case Opcode::ST_GLOBAL_F64: return "ST_GLOBAL_F64";
        case Opcode::LD_SHARED_F32: return "LD_SHARED_F32";
        case Opcode::ST_SHARED_F32: return "ST_SHARED_F32";
        case Opcode::LD_SHARED_F64: return "LD_SHARED_F64";
        case Opcode::ST_SHARED_F64: return "ST_SHARED_F64";
        case Opcode::CP_ASYNC_F32:    return "CP_ASYNC_F32";
        case Opcode::CP_ASYNC_COMMIT: return "CP_ASYNC_COMMIT";
        case Opcode::CP_ASYNC_WAIT:   return "CP_ASYNC_WAIT";
        case Opcode::SHFL_DOWN_F32:   return "SHFL_DOWN_F32";
        case Opcode::SHFL_XOR_F32:    return "SHFL_XOR_F32";
        case Opcode::ATOM_ADD_U32:    return "ATOM_ADD_U32";
        case Opcode::ATOM_ADD_F32:    return "ATOM_ADD_F32";
        case Opcode::ATOM_MIN_U32:    return "ATOM_MIN_U32";
        case Opcode::ATOM_CAS_U32:    return "ATOM_CAS_U32";
        case Opcode::BRA:           return "BRA";
        case Opcode::BARRIER:       return "BARRIER";
        case Opcode::EXIT:          return "EXIT";
    }
    return "UNKNOWN";
}

const char* pipeline_name(ExecPipeline pipe) noexcept {
    switch (pipe) {
        case ExecPipeline::INT32:   return "INT32";
        case ExecPipeline::FP32:    return "FP32";
        case ExecPipeline::FP64:    return "FP64";
        case ExecPipeline::MEM:     return "MEM";
        case ExecPipeline::CONTROL: return "CONTROL";
    }
    return "UNKNOWN";
}

const char* cache_hint_name(CacheHint hint) noexcept {
    switch (hint) {
        case CacheHint::CA: return "CA";
        case CacheHint::CG: return "CG";
        case CacheHint::CS: return "CS";
    }
    return "CA";
}

std::vector<uint16_t> Instruction::read_registers() const {
    std::vector<uint16_t> regs;
    append_reg(regs, src1, src1_is_64bit(opcode));
    append_reg(regs, src2, src2_is_64bit(opcode));
    append_reg(regs, src3, src3_is_64bit(opcode));
    return regs;
}

std::vector<uint16_t> Instruction::written_registers() const {
    std::vector<uint16_t> regs;
    if (has_dst(opcode)) {
        append_reg(regs, dst, dst_is_64bit(opcode));
    }
    return regs;
}

void Instruction::validate(uint32_t max_registers_per_thread) const {
    if (max_registers_per_thread < 2u) {
        throw std::runtime_error("Instruction validation error: max_registers_per_thread must be >= 2");
    }

    const bool req_dst = has_dst(opcode);
    bool req_s1 = false;
    bool req_s2 = false;
    bool req_s3 = false;

    switch (opcode) {
        case Opcode::IADD_IMM:
        case Opcode::ISHL_IMM:
        case Opcode::ISHR_IMM:
        case Opcode::LD_GLOBAL_I32:
        case Opcode::LD_GLOBAL_F32:
        case Opcode::LD_GLOBAL_F64:
        case Opcode::LD_SHARED_F32:
        case Opcode::LD_SHARED_F64:
        case Opcode::SHFL_DOWN_F32:
        case Opcode::SHFL_XOR_F32:
            req_s1 = true;
            break;

        case Opcode::IADD:
        case Opcode::ISUB:
        case Opcode::IMUL:
        case Opcode::SET_LT_I32:
        case Opcode::SET_GE_I32:
        case Opcode::SET_EQ_I32:
        case Opcode::ADDR_ADD_U32:
        case Opcode::FADD:
        case Opcode::FSUB:
        case Opcode::FMUL:
        case Opcode::DADD:
        case Opcode::DSUB:
        case Opcode::DMUL:
        case Opcode::ST_GLOBAL_I32:
        case Opcode::ST_GLOBAL_F32:
        case Opcode::ST_GLOBAL_F64:
        case Opcode::ST_SHARED_F32:
        case Opcode::ST_SHARED_F64:
        case Opcode::CP_ASYNC_F32:
        case Opcode::ATOM_ADD_U32:
        case Opcode::ATOM_ADD_F32:
        case Opcode::ATOM_MIN_U32:
            req_s1 = true;
            req_s2 = true;
            break;

        case Opcode::IMAD:
        case Opcode::FFMA:
        case Opcode::DFMA:
        case Opcode::ATOM_CAS_U32:
            req_s1 = true;
            req_s2 = true;
            req_s3 = true;
            break;

        default:
            break;
    }

    validate_reg_operand("dst", dst, dst_is_64bit(opcode), max_registers_per_thread, req_dst);
    validate_reg_operand("src1", src1, src1_is_64bit(opcode), max_registers_per_thread, req_s1);
    validate_reg_operand("src2", src2, src2_is_64bit(opcode), max_registers_per_thread, req_s2);
    validate_reg_operand("src3", src3, src3_is_64bit(opcode), max_registers_per_thread, req_s3);
}

std::string Instruction::to_string() const {
    std::ostringstream oss;
    oss << opcode_name(opcode);
    auto fmt_reg = [](uint16_t r, bool is_64) {
        if (is_64) {
            return "R" + std::to_string(r) + ":R" + std::to_string(r + 1u);
        }
        return "R" + std::to_string(r);
    };

    if (has_dst(opcode) && dst != kInvalidReg) {
        oss << " " << fmt_reg(dst, dst_is_64bit(opcode));
    }
    if (src1 != kInvalidReg) {
        oss << ", " << fmt_reg(src1, src1_is_64bit(opcode));
    }
    if (src2 != kInvalidReg) {
        oss << ", " << fmt_reg(src2, src2_is_64bit(opcode));
    }
    if (src3 != kInvalidReg) {
        oss << ", " << fmt_reg(src3, src3_is_64bit(opcode));
    }
    if (opcode == Opcode::BRA) {
        oss << " -> PC=" << target_pc;
    }
    return oss.str();
}

Instruction Instruction::make_mov_imm_u32(uint16_t dst_reg, uint32_t val) {
    Instruction inst;
    inst.opcode = Opcode::MOV_IMM_U32;
    inst.dst = dst_reg;
    inst.imm_u32 = val;
    return inst;
}

Instruction Instruction::make_mov_imm_f32(uint16_t dst_reg, float val) {
    Instruction inst;
    inst.opcode = Opcode::MOV_IMM_F32;
    inst.dst = dst_reg;
    inst.imm_f32 = val;
    return inst;
}

Instruction Instruction::make_mov_imm_f64(uint16_t dst_pair, double val) {
    Instruction inst;
    inst.opcode = Opcode::MOV_IMM_F64;
    inst.dst = dst_pair;
    inst.imm_f64 = val;
    return inst;
}

Instruction Instruction::make_mov_sr(uint16_t dst_reg, SpecialReg sr) {
    Instruction inst;
    inst.opcode = Opcode::MOV_SR;
    inst.dst = dst_reg;
    inst.special_reg = sr;
    return inst;
}

Instruction Instruction::make_ld_param_u32(uint16_t dst_reg, uint32_t param_idx) {
    Instruction inst;
    inst.opcode = Opcode::LD_PARAM_U32;
    inst.dst = dst_reg;
    inst.imm_u32 = param_idx;
    return inst;
}

Instruction Instruction::make_ld_param_u64(uint16_t dst_pair, uint32_t param_idx) {
    Instruction inst;
    inst.opcode = Opcode::LD_PARAM_U64;
    inst.dst = dst_pair;
    inst.imm_u32 = param_idx;
    return inst;
}

Instruction Instruction::make_alu3(Opcode op, uint16_t dst_reg, uint16_t s1, uint16_t s2) {
    Instruction inst;
    inst.opcode = op;
    inst.dst = dst_reg;
    inst.src1 = s1;
    inst.src2 = s2;
    return inst;
}

Instruction Instruction::make_alu4(Opcode op, uint16_t dst_reg, uint16_t s1, uint16_t s2, uint16_t s3) {
    Instruction inst;
    inst.opcode = op;
    inst.dst = dst_reg;
    inst.src1 = s1;
    inst.src2 = s2;
    inst.src3 = s3;
    return inst;
}

Instruction Instruction::make_iadd_imm(uint16_t dst_reg, uint16_t s1, int32_t imm) {
    Instruction inst;
    inst.opcode = Opcode::IADD_IMM;
    inst.dst = dst_reg;
    inst.src1 = s1;
    inst.imm_i32 = imm;
    return inst;
}

Instruction Instruction::make_shift_imm(Opcode op, uint16_t dst_reg, uint16_t s1, uint32_t shift_bits) {
    Instruction inst;
    inst.opcode = op;
    inst.dst = dst_reg;
    inst.src1 = s1;
    inst.imm_u32 = shift_bits;
    return inst;
}

Instruction Instruction::make_addr_add_u32(uint16_t dst_pair, uint16_t base_pair,
                                           uint16_t idx_reg, uint32_t scale_bytes) {
    Instruction inst;
    inst.opcode = Opcode::ADDR_ADD_U32;
    inst.dst = dst_pair;
    inst.src1 = base_pair;
    inst.src2 = idx_reg;
    inst.imm_u32 = scale_bytes;
    return inst;
}

Instruction Instruction::make_load(Opcode op, uint16_t dst_reg, uint16_t addr_reg,
                                   int32_t offset_bytes, CacheHint hint) {
    Instruction inst;
    inst.opcode = op;
    inst.dst = dst_reg;
    inst.src1 = addr_reg;
    inst.imm_i32 = offset_bytes;
    inst.cache_hint = hint;
    return inst;
}

Instruction Instruction::make_store(Opcode op, uint16_t addr_reg, uint16_t val_reg,
                                    int32_t offset_bytes, CacheHint hint) {
    Instruction inst;
    inst.opcode = op;
    inst.src1 = addr_reg;
    inst.src2 = val_reg;
    inst.imm_i32 = offset_bytes;
    inst.cache_hint = hint;
    return inst;
}

Instruction Instruction::make_cp_async_f32(uint16_t global_addr_pair,
                                           uint16_t shared_off_reg,
                                           int32_t global_offset_bytes,
                                           CacheHint hint) {
    Instruction inst;
    inst.opcode = Opcode::CP_ASYNC_F32;
    inst.src1 = global_addr_pair;
    inst.src2 = shared_off_reg;
    inst.imm_i32 = global_offset_bytes;
    inst.cache_hint = hint;
    return inst;
}

Instruction Instruction::make_cp_async_commit() {
    Instruction inst;
    inst.opcode = Opcode::CP_ASYNC_COMMIT;
    return inst;
}

Instruction Instruction::make_cp_async_wait(uint32_t keep_in_flight) {
    Instruction inst;
    inst.opcode = Opcode::CP_ASYNC_WAIT;
    inst.imm_u32 = keep_in_flight;
    return inst;
}

Instruction Instruction::make_shfl(Opcode op, uint16_t dst_reg, uint16_t src_reg,
                                   uint32_t lane_delta_or_mask) {
    Instruction inst;
    inst.opcode = op;
    inst.dst = dst_reg;
    inst.src1 = src_reg;
    inst.imm_u32 = lane_delta_or_mask;
    return inst;
}

Instruction Instruction::make_atomic(Opcode op, uint16_t dst_reg,
                                     uint16_t addr_pair, uint16_t val_reg,
                                     int32_t offset_bytes) {
    Instruction inst;
    inst.opcode = op;
    inst.dst = dst_reg;
    inst.src1 = addr_pair;
    inst.src2 = val_reg;
    inst.imm_i32 = offset_bytes;
    return inst;
}

Instruction Instruction::make_atomic_cas(uint16_t dst_reg, uint16_t addr_pair,
                                         uint16_t cmp_reg, uint16_t val_reg,
                                         int32_t offset_bytes) {
    Instruction inst;
    inst.opcode = Opcode::ATOM_CAS_U32;
    inst.dst = dst_reg;
    inst.src1 = addr_pair;
    inst.src2 = cmp_reg;
    inst.src3 = val_reg;
    inst.imm_i32 = offset_bytes;
    return inst;
}

Instruction Instruction::make_bra(uint32_t target, uint16_t pred_reg, uint32_t reconverge) {
    Instruction inst;
    inst.opcode = Opcode::BRA;
    inst.src1 = pred_reg;
    inst.target_pc = target;
    inst.reconverge_pc = reconverge;
    return inst;
}

Instruction Instruction::make_barrier() {
    Instruction inst;
    inst.opcode = Opcode::BARRIER;
    return inst;
}

Instruction Instruction::make_exit() {
    Instruction inst;
    inst.opcode = Opcode::EXIT;
    return inst;
}

} // namespace jpgpu

#pragma once
/// @file instruction.hpp
/// @brief JP-ISA virtual instruction representation (DD-007).
///
/// Models a structured SIMT instruction set using 32-bit register slots.
/// 64-bit values (FP64 operands and 64-bit global addresses) occupy an
/// even-aligned consecutive register pair (R[reg], R[reg + 1]).

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace jpgpu {

/// Sentinel indicating an unused register operand.
inline constexpr uint16_t kInvalidReg = std::numeric_limits<uint16_t>::max();

/// Cache allocation policy hint for global-memory and cp.async instructions.
enum class CacheHint : uint8_t {
    CA = 0,  // Cache-all: allocate in L1 and L2 (v1.0 default)
    CG = 1,  // Cache-global: bypass L1 allocation, allocate in L2 only
    CS = 2   // Cache-streaming: bypass L1 allocation, L2 evict-first
};

/// Execution pipeline targeted by an instruction during SM dispatch.
enum class ExecPipeline {
    INT32,
    FP32,
    FP64,
    MEM,
    CONTROL
};

/// Read-only hardware special registers accessible via MOV_SR.
enum class SpecialReg : uint8_t {
    ThreadIdxX = 0,
    ThreadIdxY,
    ThreadIdxZ,
    BlockIdxX,
    BlockIdxY,
    BlockIdxZ,
    BlockDimX,
    BlockDimY,
    BlockDimZ,
    GridDimX,
    GridDimY,
    GridDimZ,
    LaneId
};

/// JP-ISA opcodes covering integer, FP32, FP64, memory, and SIMT control flow.
enum class Opcode : uint16_t {
    NOP = 0,

    // Setup & parameter loading
    MOV_IMM_U32,     // R[dst] = imm_u32
    MOV_IMM_F32,     // R[dst] = imm_f32 (bits)
    MOV_IMM_F64,     // R[dst..dst+1] = imm_f64 (bits)
    MOV_SR,          // R[dst] = special_reg
    LD_PARAM_U32,    // R[dst] = kernel_param_u32[imm_u32]
    LD_PARAM_U64,    // R[dst..dst+1] = kernel_param_u64[imm_u32]

    // 32-bit Integer ALU (INT32 pipeline)
    IADD,            // R[dst] = R[src1] + R[src2] (int32)
    ISUB,            // R[dst] = R[src1] - R[src2] (int32)
    IMUL,            // R[dst] = R[src1] * R[src2] (int32)
    IMAD,            // R[dst] = R[src1] * R[src2] + R[src3] (int32)
    IADD_IMM,        // R[dst] = R[src1] + imm_i32
    ISHL_IMM,        // R[dst] = R[src1] << imm_u32
    ISHR_IMM,        // R[dst] = R[src1] >> imm_u32
    SET_LT_I32,      // R[dst] = (int32(R[src1]) <  int32(R[src2])) ? 1 : 0
    SET_GE_I32,      // R[dst] = (int32(R[src1]) >= int32(R[src2])) ? 1 : 0
    SET_EQ_I32,      // R[dst] = (int32(R[src1]) == int32(R[src2])) ? 1 : 0

    // 64-bit Address calculation (INT32 pipeline, writes 64-bit pair)
    ADDR_ADD_U32,    // Pair[dst] = Pair[src1] + uint64(R[src2]) * imm_u32

    // 32-bit Floating-Point ALU (FP32 pipeline)
    FADD,            // R[dst] = R[src1] + R[src2] (float)
    FSUB,            // R[dst] = R[src1] - R[src2] (float)
    FMUL,            // R[dst] = R[src1] * R[src2] (float)
    FFMA,            // R[dst] = R[src1] * R[src2] + R[src3] (float)

    // 64-bit Floating-Point ALU (FP64 pipeline, operates on even register pairs)
    DADD,            // Pair[dst] = Pair[src1] + Pair[src2] (double)
    DSUB,            // Pair[dst] = Pair[src1] - Pair[src2] (double)
    DMUL,            // Pair[dst] = Pair[src1] * Pair[src2] (double)
    DFMA,            // Pair[dst] = Pair[src1] * Pair[src2] + Pair[src3] (double)

    // Global & Shared Memory (MEM pipeline; global addr is 64-bit pair, shared addr is 32-bit byte offset)
    LD_GLOBAL_I32,   // R[dst] = GlobalMem[Pair[src1] + imm_i32]
    ST_GLOBAL_I32,   // GlobalMem[Pair[src1] + imm_i32] = R[src2]
    LD_GLOBAL_F32,   // R[dst] = GlobalMem[Pair[src1] + imm_i32]
    ST_GLOBAL_F32,   // GlobalMem[Pair[src1] + imm_i32] = R[src2]
    LD_GLOBAL_F64,   // Pair[dst] = GlobalMem[Pair[src1] + imm_i32]
    ST_GLOBAL_F64,   // GlobalMem[Pair[src1] + imm_i32] = Pair[src2]

    LD_SHARED_F32,   // R[dst] = SharedMem[R[src1] + imm_i32]
    ST_SHARED_F32,   // SharedMem[R[src1] + imm_i32] = R[src2]
    LD_SHARED_F64,   // Pair[dst] = SharedMem[R[src1] + imm_i32]
    ST_SHARED_F64,   // SharedMem[R[src1] + imm_i32] = Pair[src2]

    // Async Global -> Shared Bypass (MEM pipeline; cp.async style)
    CP_ASYNC_F32,    // SharedMem[R[src2]] = GlobalMem[Pair[src1] + imm_i32] (bypasses registers)
    CP_ASYNC_COMMIT, // Seal current open cp.async ops into a committed async group
    CP_ASYNC_WAIT,   // Wait until <= imm_u32 committed cp.async groups remain in flight

    // Warp-level Shuffle (INT32/MIO pipe; register-to-register lane exchange)
    SHFL_DOWN_F32,   // R[dst][lane] = lane+imm < warp_size ? R[src1][lane+imm] : R[src1][lane]
    SHFL_XOR_F32,    // R[dst][lane] = active(lane^imm) ? R[src1][lane^imm] : R[src1][lane]

    // Global Atomic RMW (MEM pipe; bypasses L1 allocation, serialized in L2)
    ATOM_ADD_U32,    // R[dst] = old; *u32(Pair[src1]+imm_i32) = old + R[src2]
    ATOM_ADD_F32,    // R[dst] = old; *f32(Pair[src1]+imm_i32) = old + R[src2]
    ATOM_MIN_U32,    // R[dst] = old; *u32(Pair[src1]+imm_i32) = min(old, R[src2])
    ATOM_CAS_U32,    // R[dst] = old; if (old == R[src2]) *u32(Pair[src1]+imm_i32) = R[src3]

    // Control Flow & Synchronization (CONTROL pipeline)
    BRA,             // Unconditional (src1 == kInvalidReg) or conditional (R[src1] != 0) branch
    BARRIER,         // Block-level synchronization (__syncthreads)
    EXIT             // Terminate thread execution
};

/// Classify an opcode into its target SM execution pipeline.
[[nodiscard]] ExecPipeline pipeline_of(Opcode op) noexcept;

/// Human-readable opcode mnemonic.
[[nodiscard]] const char* opcode_name(Opcode op) noexcept;

/// Human-readable pipeline name.
[[nodiscard]] const char* pipeline_name(ExecPipeline pipe) noexcept;

/// Human-readable cache hint suffix.
[[nodiscard]] const char* cache_hint_name(CacheHint hint) noexcept;

/// Structured JP-ISA instruction.
struct Instruction {
    Opcode     opcode        = Opcode::NOP;
    uint16_t   dst           = kInvalidReg;
    uint16_t   src1          = kInvalidReg;
    uint16_t   src2          = kInvalidReg;
    uint16_t   src3          = kInvalidReg;
    SpecialReg special_reg   = SpecialReg::ThreadIdxX;
    uint32_t   imm_u32       = 0;
    int32_t    imm_i32       = 0;
    float      imm_f32       = 0.0f;
    double     imm_f64       = 0.0;
    uint32_t   target_pc     = 0;
    uint32_t   reconverge_pc = 0;
    CacheHint  cache_hint    = CacheHint::CA;

    /// Target execution pipeline for this instruction.
    [[nodiscard]] ExecPipeline pipeline() const noexcept { return pipeline_of(opcode); }

    /// Return all 32-bit physical register indices read by this instruction
    /// (64-bit operands expand into {reg, reg + 1}).
    [[nodiscard]] std::vector<uint16_t> read_registers() const;

    /// Return all 32-bit physical register indices written by this instruction
    /// (64-bit operands expand into {reg, reg + 1}).
    [[nodiscard]] std::vector<uint16_t> written_registers() const;

    /// Validate operand presence, register bounds, and even-pair alignment for 64-bit operands.
    /// Throws std::runtime_error on the first invariant violation found.
    void validate(uint32_t max_registers_per_thread) const;

    /// Human-readable disassembly string.
    [[nodiscard]] std::string to_string() const;

    // ----------------------------------------------------------------
    // Factory helpers for building well-formed JP-ISA instructions
    // ----------------------------------------------------------------
    [[nodiscard]] static Instruction make_mov_imm_u32(uint16_t dst_reg, uint32_t val);
    [[nodiscard]] static Instruction make_mov_imm_f32(uint16_t dst_reg, float val);
    [[nodiscard]] static Instruction make_mov_imm_f64(uint16_t dst_pair, double val);
    [[nodiscard]] static Instruction make_mov_sr(uint16_t dst_reg, SpecialReg sr);
    [[nodiscard]] static Instruction make_ld_param_u32(uint16_t dst_reg, uint32_t param_idx);
    [[nodiscard]] static Instruction make_ld_param_u64(uint16_t dst_pair, uint32_t param_idx);

    [[nodiscard]] static Instruction make_alu3(Opcode op, uint16_t dst_reg, uint16_t s1, uint16_t s2);
    [[nodiscard]] static Instruction make_alu4(Opcode op, uint16_t dst_reg, uint16_t s1, uint16_t s2, uint16_t s3);
    [[nodiscard]] static Instruction make_iadd_imm(uint16_t dst_reg, uint16_t s1, int32_t imm);
    [[nodiscard]] static Instruction make_shift_imm(Opcode op, uint16_t dst_reg, uint16_t s1, uint32_t shift_bits);
    [[nodiscard]] static Instruction make_addr_add_u32(uint16_t dst_pair, uint16_t base_pair,
                                                       uint16_t idx_reg, uint32_t scale_bytes);

    [[nodiscard]] static Instruction make_load(Opcode op, uint16_t dst_reg, uint16_t addr_reg,
                                               int32_t offset_bytes = 0,
                                               CacheHint hint = CacheHint::CA);
    [[nodiscard]] static Instruction make_store(Opcode op, uint16_t addr_reg, uint16_t val_reg,
                                                int32_t offset_bytes = 0,
                                                CacheHint hint = CacheHint::CA);
    [[nodiscard]] static Instruction make_cp_async_f32(uint16_t global_addr_pair,
                                                       uint16_t shared_off_reg,
                                                       int32_t global_offset_bytes = 0,
                                                       CacheHint hint = CacheHint::CG);
    [[nodiscard]] static Instruction make_cp_async_commit();
    [[nodiscard]] static Instruction make_cp_async_wait(uint32_t keep_in_flight = 0);
    [[nodiscard]] static Instruction make_shfl(Opcode op, uint16_t dst_reg, uint16_t src_reg,
                                              uint32_t lane_delta_or_mask);
    [[nodiscard]] static Instruction make_atomic(Opcode op, uint16_t dst_reg,
                                                uint16_t addr_pair, uint16_t val_reg,
                                                int32_t offset_bytes = 0);
    [[nodiscard]] static Instruction make_atomic_cas(uint16_t dst_reg, uint16_t addr_pair,
                                                    uint16_t cmp_reg, uint16_t val_reg,
                                                    int32_t offset_bytes = 0);

    [[nodiscard]] static Instruction make_bra(uint32_t target, uint16_t pred_reg = kInvalidReg,
                                              uint32_t reconverge = 0);
    [[nodiscard]] static Instruction make_barrier();
    [[nodiscard]] static Instruction make_exit();
};

} // namespace jpgpu

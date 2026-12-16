/// @file test_instruction.cpp
/// @brief Unit tests for JP-ISA instruction representation and paired-register semantics.

#include "compute/instruction.hpp"

#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using namespace jpgpu;

TEST(InstructionTest, PipelineClassification) {
    EXPECT_EQ(pipeline_of(Opcode::IADD), ExecPipeline::INT32);
    EXPECT_EQ(pipeline_of(Opcode::ADDR_ADD_U32), ExecPipeline::INT32);
    EXPECT_EQ(pipeline_of(Opcode::FADD), ExecPipeline::FP32);
    EXPECT_EQ(pipeline_of(Opcode::FFMA), ExecPipeline::FP32);
    EXPECT_EQ(pipeline_of(Opcode::DADD), ExecPipeline::FP64);
    EXPECT_EQ(pipeline_of(Opcode::DFMA), ExecPipeline::FP64);
    EXPECT_EQ(pipeline_of(Opcode::LD_GLOBAL_F32), ExecPipeline::MEM);
    EXPECT_EQ(pipeline_of(Opcode::ST_SHARED_F64), ExecPipeline::MEM);
    EXPECT_EQ(pipeline_of(Opcode::BRA), ExecPipeline::CONTROL);
    EXPECT_EQ(pipeline_of(Opcode::BARRIER), ExecPipeline::CONTROL);
    EXPECT_EQ(pipeline_of(Opcode::EXIT), ExecPipeline::CONTROL);
}

TEST(InstructionTest, RegisterExpansion32BitAnd64BitPairs) {
    auto fadd = Instruction::make_alu3(Opcode::FADD, 3, 1, 2);
    EXPECT_EQ(fadd.written_registers(), (std::vector<uint16_t>{3}));
    EXPECT_EQ(fadd.read_registers(), (std::vector<uint16_t>{1, 2}));

    auto dadd = Instruction::make_alu3(Opcode::DADD, 4, 0, 2);
    EXPECT_EQ(dadd.written_registers(), (std::vector<uint16_t>{4, 5}));
    EXPECT_EQ(dadd.read_registers(), (std::vector<uint16_t>{0, 1, 2, 3}));

    auto ld64 = Instruction::make_load(Opcode::LD_GLOBAL_F64, 6, 0, 16);
    EXPECT_EQ(ld64.written_registers(), (std::vector<uint16_t>{6, 7}));
    EXPECT_EQ(ld64.read_registers(), (std::vector<uint16_t>{0, 1}));

    auto st32 = Instruction::make_store(Opcode::ST_GLOBAL_F32, 2, 5, 4);
    EXPECT_TRUE(st32.written_registers().empty());
    EXPECT_EQ(st32.read_registers(), (std::vector<uint16_t>{2, 3, 5}));

    auto st_sh64 = Instruction::make_store(Opcode::ST_SHARED_F64, 1, 4, 0);
    EXPECT_TRUE(st_sh64.written_registers().empty());
    EXPECT_EQ(st_sh64.read_registers(), (std::vector<uint16_t>{1, 4, 5}));
}

TEST(InstructionTest, RejectsUnaligned64BitRegisters) {
    auto bad_fp64_dst = Instruction::make_alu3(Opcode::DADD, 1, 0, 2);
    EXPECT_THROW(bad_fp64_dst.validate(64), std::runtime_error);

    auto bad_global_addr = Instruction::make_load(Opcode::LD_GLOBAL_F32, 0, 1);
    EXPECT_THROW(bad_global_addr.validate(64), std::runtime_error);

    auto bad_shared_val = Instruction::make_store(Opcode::ST_SHARED_F64, 1, 3);
    EXPECT_THROW(bad_shared_val.validate(64), std::runtime_error);
}

TEST(InstructionTest, RejectsOutOfBoundsAndMissingOperands) {
    auto out_of_range = Instruction::make_alu3(Opcode::FADD, 64, 0, 1);
    EXPECT_THROW(out_of_range.validate(64), std::runtime_error);

    // Register 62 is even, so pair R62:R63 fits in 64 registers (0..63),
    // but with 63 registers, R62:R63 overflows.
    auto pair_valid = Instruction::make_alu3(Opcode::DADD, 62, 0, 2);
    EXPECT_NO_THROW(pair_valid.validate(64));
    EXPECT_THROW(pair_valid.validate(63), std::runtime_error);

    Instruction missing_operands;
    missing_operands.opcode = Opcode::FADD;
    EXPECT_THROW(missing_operands.validate(64), std::runtime_error);
}

TEST(InstructionTest, SampleVectorAddProgramValidates) {
    std::vector<Instruction> prog = {
        Instruction::make_mov_sr(0, SpecialReg::BlockIdxX),
        Instruction::make_mov_sr(1, SpecialReg::BlockDimX),
        Instruction::make_mov_sr(2, SpecialReg::ThreadIdxX),
        Instruction::make_alu4(Opcode::IMAD, 3, 0, 1, 2),
        Instruction::make_ld_param_u32(4, 3),
        Instruction::make_alu3(Opcode::SET_GE_I32, 5, 3, 4),
        Instruction::make_bra(17, 5, 17),
        Instruction::make_ld_param_u64(6, 0),
        Instruction::make_ld_param_u64(8, 1),
        Instruction::make_ld_param_u64(10, 2),
        Instruction::make_addr_add_u32(12, 6, 3, 4),
        Instruction::make_load(Opcode::LD_GLOBAL_F32, 14, 12),
        Instruction::make_addr_add_u32(12, 8, 3, 4),
        Instruction::make_load(Opcode::LD_GLOBAL_F32, 15, 12),
        Instruction::make_alu3(Opcode::FADD, 14, 14, 15),
        Instruction::make_addr_add_u32(12, 10, 3, 4),
        Instruction::make_store(Opcode::ST_GLOBAL_F32, 12, 14),
        Instruction::make_exit()
    };

    for (const auto& inst : prog) {
        EXPECT_NO_THROW(inst.validate(64)) << inst.to_string();
    }
    EXPECT_NE(prog.back().to_string().find("EXIT"), std::string::npos);
}

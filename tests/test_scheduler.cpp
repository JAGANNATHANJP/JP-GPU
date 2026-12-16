/// @file test_scheduler.cpp
/// @brief Unit tests for Scoreboard (RAW/WAW/64-bit pairs) and WarpScheduler policies.

#include "scheduler/scoreboard.hpp"
#include "scheduler/warp_scheduler.hpp"

#include <gtest/gtest.h>
#include <vector>

using namespace jpgpu;

TEST(ScoreboardTest, TracksRAWWAWAnd64BitPairs) {
    Scoreboard sb(4, 32, true);

    // Matches our Phase 3 trace:
    //   I1 (cycle 1, L=20): LD R1 -> ready at cycle 21
    //   I2 (cycle 2, L=6):  FADD R2, R3, R4 -> ready at cycle 8
    //   I3 (L=6):           FADD R2, R5, R6 -> WAW on R2 until cycle 8
    //   I4 (L=6):           FADD R7, R1, R2 -> RAW on R1 (21) and R2 (14 after I3)
    auto i1 = Instruction::make_load(Opcode::LD_GLOBAL_F32, 1, 10);
    auto i2 = Instruction::make_alu3(Opcode::FADD, 2, 3, 4);
    auto i3 = Instruction::make_alu3(Opcode::FADD, 2, 5, 6);
    auto i4 = Instruction::make_alu3(Opcode::FADD, 7, 1, 2);

    EXPECT_TRUE(sb.is_ready(0, i1, 1));
    sb.reserve(0, i1, 21);

    EXPECT_TRUE(sb.is_ready(0, i2, 2));
    sb.reserve(0, i2, 8);

    // WAW hazard on R2 at cycle 3..7, clears at cycle 8
    EXPECT_FALSE(sb.is_ready(0, i3, 3));
    EXPECT_FALSE(sb.is_ready(0, i3, 7));
    EXPECT_TRUE(sb.is_ready(0, i3, 8));
    sb.reserve(0, i3, 14);

    // RAW hazard on R1 until cycle 21
    EXPECT_FALSE(sb.is_ready(0, i4, 14));
    EXPECT_FALSE(sb.is_ready(0, i4, 20));
    EXPECT_TRUE(sb.is_ready(0, i4, 21));

    // 64-bit pair hazard check: DADD R4, R0, R2 reserves BOTH R4 and R5
    auto dadd = Instruction::make_alu3(Opcode::DADD, 4, 0, 2);
    auto read_upper_half = Instruction::make_alu3(Opcode::FADD, 8, 5, 6);
    sb.clear_warp(1);
    EXPECT_TRUE(sb.is_ready(1, dadd, 1));
    sb.reserve(1, dadd, 9);
    EXPECT_FALSE(sb.is_ready(1, read_upper_half, 8));
    EXPECT_TRUE(sb.is_ready(1, read_upper_half, 9));
}

TEST(WarpSchedulerTest, RoundRobinCyclesAndSkipsStalled) {
    WarpScheduler sched(SchedulePolicy::RoundRobin, {0, 1, 2});
    std::vector<WarpCandidate> cands = {
        {0, false, false, true, false},
        {1, false, false, false, false},  // stalled
        {2, false, false, true, false}
    };

    auto pick1 = sched.select_next(cands);
    ASSERT_TRUE(pick1.has_value());
    EXPECT_EQ(*pick1, 0u);
    sched.notify_issued(*pick1);

    auto pick2 = sched.select_next(cands);
    ASSERT_TRUE(pick2.has_value());
    EXPECT_EQ(*pick2, 2u);  // skips stalled warp 1
    sched.notify_issued(*pick2);

    auto pick3 = sched.select_next(cands);
    ASSERT_TRUE(pick3.has_value());
    EXPECT_EQ(*pick3, 0u);  // wraps around
}

TEST(WarpSchedulerTest, GreedySticksUntilStall) {
    WarpScheduler sched(SchedulePolicy::Greedy, {0, 1});
    std::vector<WarpCandidate> cands = {
        {0, false, false, true, false},
        {1, false, false, true, false}
    };

    for (int i = 0; i < 3; ++i) {
        auto pick = sched.select_next(cands);
        ASSERT_TRUE(pick.has_value());
        EXPECT_EQ(*pick, 0u);
        sched.notify_issued(*pick);
    }

    // Warp 0 stalls -> switches to warp 1
    cands[0].data_ready = false;
    auto pick = sched.select_next(cands);
    ASSERT_TRUE(pick.has_value());
    EXPECT_EQ(*pick, 1u);
    sched.notify_issued(*pick);
}

TEST(WarpSchedulerTest, TwoLevelDemotesLongLatencyAndPromotesPending) {
    WarpScheduler sched(SchedulePolicy::TwoLevel, {0, 1, 2, 3}, 2);
    EXPECT_EQ(sched.active_set(), (std::vector<uint32_t>{0, 1}));
    EXPECT_EQ(sched.pending_queue().size(), 2u);

    std::vector<WarpCandidate> cands = {
        {0, false, false, false, true},   // long-latency memory stall -> demote
        {1, false, false, true, false},
        {2, false, false, true, false},   // ready in pending -> promote
        {3, false, false, true, false}
    };

    auto pick = sched.select_next(cands);
    ASSERT_TRUE(pick.has_value());
    EXPECT_EQ(sched.active_set(), (std::vector<uint32_t>{1, 2}));
    EXPECT_EQ(sched.pending_queue().front(), 3u);
    EXPECT_EQ(sched.pending_queue().back(), 0u);
    EXPECT_EQ(*pick, 1u);
}

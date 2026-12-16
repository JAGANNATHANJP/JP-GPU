#pragma once
/// @file warp_scheduler.hpp
/// @brief Sub-core warp scheduler supporting round_robin, greedy (GTO), and two_level policies.

#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

namespace jpgpu {

/// Supported SM warp scheduling policies (matching gpu_config.json).
enum class SchedulePolicy {
    RoundRobin,
    Greedy,
    TwoLevel
};

/// Convert policy string ("round_robin" | "greedy" | "two_level") to enum.
[[nodiscard]] SchedulePolicy parse_schedule_policy(const std::string& policy);

/// Per-warp status snapshot inspected by a WarpScheduler each cycle.
struct WarpCandidate {
    uint32_t warp_id              = 0;
    bool     finished             = false;
    bool     at_barrier           = false;
    bool     data_ready           = false;  // true if scoreboard has no pending RAW/WAW hazard
    bool     long_latency_stalled = false;  // true if stalled waiting on long-latency memory op

    [[nodiscard]] bool eligible() const noexcept {
        return !finished && !at_barrier && data_ready;
    }
};

/// Per-sub-core warp scheduler owning an assigned subset of SM warp slots.
class WarpScheduler {
public:
    WarpScheduler(SchedulePolicy policy,
                  std::vector<uint32_t> owned_warp_ids,
                  uint32_t two_level_active_limit = 4);

    [[nodiscard]] SchedulePolicy policy() const noexcept { return policy_; }
    [[nodiscard]] const std::vector<uint32_t>& owned_warps() const noexcept {
        return owned_warps_;
    }
    [[nodiscard]] const std::vector<uint32_t>& active_set() const noexcept {
        return active_set_;
    }
    [[nodiscard]] const std::deque<uint32_t>& pending_queue() const noexcept {
        return pending_queue_;
    }

    /// Select up to 1 eligible warp from `candidates` (indexed by warp_id)
    /// without advancing RR/GTO state until `notify_issued()` is called.
    [[nodiscard]] std::optional<uint32_t> select_next(
        const std::vector<WarpCandidate>& candidates);

    /// Commit selection bookkeeping after the chosen warp actually enters a pipeline.
    void notify_issued(uint32_t warp_id);

    /// Reset scheduler state for a new kernel/block assignment.
    void reset(std::vector<uint32_t> owned_warp_ids);

private:
    void sync_two_level_sets(const std::vector<WarpCandidate>& candidates);

    SchedulePolicy        policy_ = SchedulePolicy::RoundRobin;
    uint32_t              two_level_active_limit_ = 4;
    std::vector<uint32_t> owned_warps_;

    size_t                rr_cursor_ = 0;
    std::optional<uint32_t> last_issued_warp_;

    // Two-level pools
    std::vector<uint32_t> active_set_;
    std::deque<uint32_t>  pending_queue_;
};

} // namespace jpgpu

/// @file warp_scheduler.cpp
/// @brief Implementation of round_robin, greedy (GTO), and two_level warp scheduling.

#include "scheduler/warp_scheduler.hpp"

#include <algorithm>
#include <stdexcept>

namespace jpgpu {

SchedulePolicy parse_schedule_policy(const std::string& policy) {
    if (policy == "round_robin") {
        return SchedulePolicy::RoundRobin;
    }
    if (policy == "greedy") {
        return SchedulePolicy::Greedy;
    }
    if (policy == "two_level") {
        return SchedulePolicy::TwoLevel;
    }
    throw std::runtime_error("Unknown scheduler policy: " + policy);
}

WarpScheduler::WarpScheduler(SchedulePolicy policy,
                             std::vector<uint32_t> owned_warp_ids,
                             uint32_t two_level_active_limit)
    : policy_(policy)
    , two_level_active_limit_(std::max(1u, two_level_active_limit))
{
    reset(std::move(owned_warp_ids));
}

void WarpScheduler::reset(std::vector<uint32_t> owned_warp_ids) {
    owned_warps_ = std::move(owned_warp_ids);
    rr_cursor_ = 0;
    last_issued_warp_.reset();
    active_set_.clear();
    pending_queue_.clear();

    if (policy_ == SchedulePolicy::TwoLevel) {
        const size_t limit = std::min(static_cast<size_t>(two_level_active_limit_),
                                      owned_warps_.size());
        for (size_t i = 0; i < owned_warps_.size(); ++i) {
            if (i < limit) {
                active_set_.push_back(owned_warps_[i]);
            } else {
                pending_queue_.push_back(owned_warps_[i]);
            }
        }
    }
}

void WarpScheduler::sync_two_level_sets(const std::vector<WarpCandidate>& candidates) {
    // 1. Remove finished warps and demote long-latency-stalled warps to pending queue.
    std::vector<uint32_t> kept;
    kept.reserve(active_set_.size());
    for (uint32_t wid : active_set_) {
        const auto& c = candidates.at(wid);
        if (c.finished) {
            continue;
        }
        if (c.long_latency_stalled) {
            pending_queue_.push_back(wid);
        } else {
            kept.push_back(wid);
        }
    }
    active_set_.swap(kept);

    // 2. Drop finished warps from pending queue before promoting.
    std::deque<uint32_t> remaining;
    while (!pending_queue_.empty()) {
        uint32_t wid = pending_queue_.front();
        pending_queue_.pop_front();
        if (!candidates.at(wid).finished) {
            remaining.push_back(wid);
        }
    }
    pending_queue_.swap(remaining);

    // 3. Promote from pending queue up to active_set_limit_ (preferring non-stalled warps).
    const size_t cap = static_cast<size_t>(two_level_active_limit_);
    size_t scan_limit = pending_queue_.size();
    while (active_set_.size() < cap && scan_limit > 0) {
        uint32_t wid = pending_queue_.front();
        pending_queue_.pop_front();
        --scan_limit;
        if (!candidates.at(wid).long_latency_stalled) {
            active_set_.push_back(wid);
        } else {
            pending_queue_.push_back(wid);
        }
    }
    // If active_set_ is still empty and pending warps exist, refill so progress can resume.
    while (active_set_.empty() && !pending_queue_.empty() && active_set_.size() < cap) {
        active_set_.push_back(pending_queue_.front());
        pending_queue_.pop_front();
    }
}

std::optional<uint32_t> WarpScheduler::select_next(const std::vector<WarpCandidate>& candidates) {
    if (owned_warps_.empty()) {
        return std::nullopt;
    }

    if (policy_ == SchedulePolicy::Greedy) {
        if (last_issued_warp_.has_value()) {
            const uint32_t wid = *last_issued_warp_;
            if (wid < candidates.size() && candidates[wid].eligible()) {
                return wid;
            }
        }
        // Fallback: select oldest eligible warp in owned_warps_.
        for (uint32_t wid : owned_warps_) {
            if (wid < candidates.size() && candidates[wid].eligible()) {
                return wid;
            }
        }
        return std::nullopt;
    }

    if (policy_ == SchedulePolicy::TwoLevel) {
        sync_two_level_sets(candidates);
        if (active_set_.empty()) {
            return std::nullopt;
        }
        const size_t n = active_set_.size();
        const size_t start = rr_cursor_ % n;
        for (size_t offset = 0; offset < n; ++offset) {
            const uint32_t wid = active_set_[(start + offset) % n];
            if (wid < candidates.size() && candidates[wid].eligible()) {
                return wid;
            }
        }
        return std::nullopt;
    }

    // RoundRobin
    const size_t n = owned_warps_.size();
    const size_t start = rr_cursor_ % n;
    for (size_t offset = 0; offset < n; ++offset) {
        const uint32_t wid = owned_warps_[(start + offset) % n];
        if (wid < candidates.size() && candidates[wid].eligible()) {
            return wid;
        }
    }
    return std::nullopt;
}

void WarpScheduler::notify_issued(uint32_t warp_id) {
    last_issued_warp_ = warp_id;

    if (policy_ == SchedulePolicy::TwoLevel) {
        for (size_t i = 0; i < active_set_.size(); ++i) {
            if (active_set_[i] == warp_id) {
                rr_cursor_ = (i + 1u) % active_set_.size();
                return;
            }
        }
        return;
    }

    for (size_t i = 0; i < owned_warps_.size(); ++i) {
        if (owned_warps_[i] == warp_id) {
            rr_cursor_ = (i + 1u) % owned_warps_.size();
            return;
        }
    }
}

} // namespace jpgpu

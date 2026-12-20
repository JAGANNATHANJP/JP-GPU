/// @file sm_core.cpp
/// @brief Implementation of cycle-level SM execution, sub-core scheduling, and occupancy.

#include "compute/sm_core.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace jpgpu {

namespace {

uint32_t ops_per_lane(Opcode op) noexcept {
    switch (op) {
        case Opcode::FFMA:
        case Opcode::DFMA:
            return 2u;
        default:
            return 1u;
    }
}

bool counts_as_int32_compute(Opcode op) noexcept {
    switch (op) {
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
            return true;
        default:
            return false;
    }
}

bool counts_as_fp32_compute(Opcode op) noexcept {
    switch (op) {
        case Opcode::FADD:
        case Opcode::FSUB:
        case Opcode::FMUL:
        case Opcode::FFMA:
            return true;
        default:
            return false;
    }
}

bool counts_as_fp64_compute(Opcode op) noexcept {
    switch (op) {
        case Opcode::DADD:
        case Opcode::DSUB:
        case Opcode::DMUL:
        case Opcode::DFMA:
            return true;
        default:
            return false;
    }
}

bool is_global_mem_op(Opcode op, uint32_t& elem_bytes, bool& is_write) noexcept {
    switch (op) {
        case Opcode::LD_GLOBAL_I32:
        case Opcode::LD_GLOBAL_F32:
            elem_bytes = 4u;
            is_write = false;
            return true;
        case Opcode::LD_GLOBAL_F64:
            elem_bytes = 8u;
            is_write = false;
            return true;
        case Opcode::ST_GLOBAL_I32:
        case Opcode::ST_GLOBAL_F32:
            elem_bytes = 4u;
            is_write = true;
            return true;
        case Opcode::ST_GLOBAL_F64:
            elem_bytes = 8u;
            is_write = true;
            return true;
        default:
            return false;
    }
}

bool is_atomic_op(Opcode op) noexcept {
    switch (op) {
        case Opcode::ATOM_ADD_U32:
        case Opcode::ATOM_ADD_F32:
        case Opcode::ATOM_MIN_U32:
        case Opcode::ATOM_CAS_U32:
            return true;
        default:
            return false;
    }
}

bool is_shared_mem_op(Opcode op, uint32_t& elem_bytes) noexcept {
    switch (op) {
        case Opcode::LD_SHARED_F32:
        case Opcode::ST_SHARED_F32:
            elem_bytes = 4u;
            return true;
        case Opcode::LD_SHARED_F64:
        case Opcode::ST_SHARED_F64:
            elem_bytes = 8u;
            return true;
        default:
            return false;
    }
}

} // namespace

SMCore::SMCore(uint32_t sm_id,
               const GPUConfig& config,
               std::optional<PipelineLatencies> latencies_override)
    : sm_id_(sm_id)
    , config_(config)
    , scoreboard_(config.compute.max_warps_per_sm,
                  config.register_file.max_registers_per_thread,
                  config.scheduler.scoreboard_enabled)
    , pipelines_(config, latencies_override)
    , l1_cache_(config.l1_cache.size_kb,
                config.l1_cache.line_size_bytes,
                config.l1_cache.associativity,
                config.l1_cache.write_policy)
    , slots_(config.compute.max_warps_per_sm)
{
    const SchedulePolicy policy = parse_schedule_policy(config.scheduler.policy);
    const uint32_t num_sched = std::max(1u, config.compute.warp_schedulers_per_sm);
    schedulers_.reserve(num_sched);

    for (uint32_t s = 0; s < num_sched; ++s) {
        std::vector<uint32_t> owned;
        for (uint32_t slot = s; slot < config.compute.max_warps_per_sm; slot += num_sched) {
            owned.push_back(slot);
        }
        schedulers_.emplace_back(policy, std::move(owned));
    }
}

bool SMCore::can_accept_block(uint32_t warps_needed,
                              uint32_t regs_needed,
                              uint32_t shared_mem_bytes) const noexcept {
    if (blocks_.size() + 1u > config_.compute.max_thread_blocks_per_sm) {
        return false;
    }
    if (used_warps_ + warps_needed > config_.compute.max_warps_per_sm) {
        return false;
    }
    if (used_registers_ + regs_needed > config_.register_file.registers_per_sm) {
        return false;
    }
    const uint64_t max_shared = static_cast<uint64_t>(config_.shared_memory.size_kb) * 1024ULL;
    if (static_cast<uint64_t>(used_shared_bytes_) + shared_mem_bytes > max_shared) {
        return false;
    }
    return true;
}

void SMCore::assign_block(ThreadBlock block, uint32_t regs_per_thread, uint32_t shared_mem_bytes) {
    const uint32_t warps_needed = static_cast<uint32_t>(block.num_warps());
    const uint32_t regs_needed = warps_needed * config_.compute.warp_size * regs_per_thread;

    if (!can_accept_block(warps_needed, regs_needed, shared_mem_bytes)) {
        throw std::runtime_error("SMCore::assign_block called without available SM capacity");
    }

    ResidentBlock rb{std::move(block), regs_needed, shared_mem_bytes, {}};
    rb.slot_ids.reserve(warps_needed);
    blocks_.push_back(std::move(rb));
    auto block_it = std::prev(blocks_.end());

    size_t warp_idx = 0;
    for (uint32_t slot = 0; slot < slots_.size() && warp_idx < warps_needed; ++slot) {
        if (!slots_[slot].occupied) {
            slots_[slot].occupied = true;
            slots_[slot].block_it = block_it;
            slots_[slot].warp_index_in_block = warp_idx;
            slots_[slot].long_latency_until = 0;
            slots_[slot].open_cp_async_ready = 0;
            slots_[slot].committed_cp_async_groups.clear();
            scoreboard_.clear_warp(slot);
            block_it->slot_ids.push_back(slot);
            ++warp_idx;
        }
    }

    used_warps_ += warps_needed;
    used_registers_ += regs_needed;
    used_shared_bytes_ += shared_mem_bytes;
    stats_.blocks_executed += 1;
    stats_.warps_executed += warps_needed;
}

void SMCore::retire_finished_blocks() {
    for (auto it = blocks_.begin(); it != blocks_.end();) {
        if (it->block.finished()) {
            for (uint32_t slot : it->slot_ids) {
                slots_[slot].occupied = false;
                slots_[slot].long_latency_until = 0;
                slots_[slot].open_cp_async_ready = 0;
                slots_[slot].committed_cp_async_groups.clear();
                scoreboard_.clear_warp(slot);
            }
            used_warps_ -= static_cast<uint32_t>(it->block.num_warps());
            used_registers_ -= it->regs_used;
            used_shared_bytes_ -= it->shared_used;
            it = blocks_.erase(it);
        } else {
            ++it;
        }
    }
}

void SMCore::step_cycle(uint64_t cycle,
                        const std::vector<Instruction>& program,
                        const std::vector<uint64_t>& kernel_params,
                        MemorySpace& global_mem,
                        MemorySubsystem* mem_subsystem) {
    if (blocks_.empty()) {
        return;
    }

    ++stats_.active_cycles;

    // 1. Release block-level BARRIERs if all non-finished warps in a block have arrived.
    for (auto& rb : blocks_) {
        (void)rb.block.release_barriers_if_ready();
    }

    // 2. Snapshot candidate readiness across all SM warp slots.
    const uint32_t num_slots = config_.compute.max_warps_per_sm;
    std::vector<WarpCandidate> candidates(num_slots);
    uint64_t active_warps_this_cycle = 0;

    for (uint32_t slot = 0; slot < num_slots; ++slot) {
        candidates[slot].warp_id = slot;
        if (!slots_[slot].occupied) {
            candidates[slot].finished = true;
            continue;
        }

        Warp& w = slots_[slot].block_it->block.warps()[slots_[slot].warp_index_in_block];
        if (w.finished()) {
            candidates[slot].finished = true;
            continue;
        }

        ++active_warps_this_cycle;
        if (w.at_barrier()) {
            candidates[slot].at_barrier = true;
            continue;
        }

        const uint32_t pc = w.current_pc();
        if (pc >= program.size()) {
            throw std::runtime_error("SMCore: warp PC out of program bounds");
        }
        const Instruction& inst = program[pc];
        bool ready = scoreboard_.is_ready(slot, inst, cycle);
        bool long_stalled = (!ready && slots_[slot].long_latency_until > cycle);

        // Enforce cp.async.wait_group(keep_in_flight) before allowing warp to proceed.
        if (ready && inst.opcode == Opcode::CP_ASYNC_WAIT) {
            auto& groups = slots_[slot].committed_cp_async_groups;
            while (!groups.empty() && groups.front() <= cycle) {
                groups.pop_front();
            }
            const size_t keep = static_cast<size_t>(inst.imm_u32);
            if (groups.size() > keep) {
                const size_t wait_count = groups.size() - keep;
                uint64_t wait_until = 0;
                for (size_t gi = 0; gi < wait_count; ++gi) {
                    wait_until = std::max(wait_until, groups[gi]);
                }
                if (wait_until > cycle) {
                    ready = false;
                    long_stalled = true;
                }
            }
        }

        candidates[slot].data_ready = ready;
        candidates[slot].long_latency_stalled = long_stalled;
    }
    stats_.active_warp_cycles += active_warps_this_cycle;

    // 3. Step sub-core schedulers with rotating arbitration order across shared SM pipelines.
    const uint32_t num_sched = static_cast<uint32_t>(schedulers_.size());
    const uint32_t issue_width = std::max(1u, config_.compute.instruction_issue_width);

    for (uint32_t offset = 0; offset < num_sched; ++offset) {
        const uint32_t s = static_cast<uint32_t>((cycle + offset) % num_sched);

        for (uint32_t iw = 0; iw < issue_width; ++iw) {
            const auto picked = schedulers_[s].select_next(candidates);
            if (!picked.has_value()) {
                // Attribute ncu-style stall reason if this scheduler owns active non-finished warps.
                bool has_long_dep = false;
                bool has_short_dep = false;
                bool has_bar = false;
                for (uint32_t owned_slot : schedulers_[s].owned_warps()) {
                    if (candidates[owned_slot].finished) {
                        continue;
                    }
                    if (candidates[owned_slot].at_barrier) {
                        has_bar = true;
                    } else if (!candidates[owned_slot].data_ready) {
                        if (candidates[owned_slot].long_latency_stalled) {
                            has_long_dep = true;
                        } else {
                            has_short_dep = true;
                        }
                    }
                }
                if (has_long_dep) {
                    ++stats_.stall_long_scoreboard;
                    ++stats_.stall_data_dependency;
                } else if (has_short_dep) {
                    ++stats_.stall_short_scoreboard;
                    ++stats_.stall_data_dependency;
                } else if (has_bar) {
                    ++stats_.stall_barrier;
                }
                break;
            }

            const uint32_t slot = *picked;
            auto& slot_ref = slots_[slot];
            Warp& w = slot_ref.block_it->block.warps()[slot_ref.warp_index_in_block];
            const Instruction& inst = program[w.current_pc()];

            if (!pipelines_.can_accept(inst.pipeline(), cycle)) {
                ++stats_.stall_pipe_structural;
                break;
            }

            const uint64_t mask = w.active_mask();
            const uint32_t active_lanes = static_cast<uint32_t>(std::popcount(mask));

            // Compute instruction latency BEFORE execute_step mutates address registers.
            uint32_t latency = pipelines_.latency_for(inst);
            if (mem_subsystem != nullptr) {
                uint32_t elem_bytes = 0;
                bool is_write = false;
                if (is_global_mem_op(inst.opcode, elem_bytes, is_write)) {
                    std::vector<uint64_t> addrs;
                    addrs.reserve(active_lanes);
                    for (uint32_t lane = 0; lane < w.warp_size(); ++lane) {
                        if ((mask & (1ULL << lane)) != 0) {
                            const uint64_t addr = static_cast<uint64_t>(
                                static_cast<int64_t>(w.read_u64(lane, inst.src1)) + inst.imm_i32);
                            addrs.push_back(addr);
                        }
                    }
                    const GlobalAccessResult gres = mem_subsystem->try_access_global_warp(
                        l1_cache_, sm_id_, addrs, elem_bytes, is_write, cycle, inst.cache_hint);
                    if (!gres.accepted) {
                        ++stats_.stall_mshr_full;
                        break;
                    }
                    latency = gres.latency_cycles;
                } else if (inst.opcode == Opcode::CP_ASYNC_F32) {
                    std::vector<uint64_t> gaddrs;
                    std::vector<uint64_t> saddrs;
                    gaddrs.reserve(active_lanes);
                    saddrs.reserve(active_lanes);
                    for (uint32_t lane = 0; lane < w.warp_size(); ++lane) {
                        if ((mask & (1ULL << lane)) != 0) {
                            const uint64_t gaddr = static_cast<uint64_t>(
                                static_cast<int64_t>(w.read_u64(lane, inst.src1)) + inst.imm_i32);
                            gaddrs.push_back(gaddr);
                            saddrs.push_back(static_cast<uint64_t>(w.read_u32(lane, inst.src2)));
                        }
                    }
                    const GlobalAccessResult gres = mem_subsystem->try_access_global_warp(
                        l1_cache_, sm_id_, gaddrs, 4u, false, cycle, inst.cache_hint);
                    if (!gres.accepted) {
                        ++stats_.stall_mshr_full;
                        break;
                    }
                    const uint32_t sh_lat = mem_subsystem->access_shared_warp(saddrs, 4u);
                    const uint32_t sh_extra =
                        (sh_lat > config_.shared_memory.access_latency_cycles)
                            ? (sh_lat - config_.shared_memory.access_latency_cycles)
                            : 0u;
                    latency = gres.latency_cycles + sh_extra;
                } else if (is_atomic_op(inst.opcode)) {
                    std::vector<uint64_t> addrs;
                    addrs.reserve(active_lanes);
                    for (uint32_t lane = 0; lane < w.warp_size(); ++lane) {
                        if ((mask & (1ULL << lane)) != 0) {
                            const uint64_t addr = static_cast<uint64_t>(
                                static_cast<int64_t>(w.read_u64(lane, inst.src1)) + inst.imm_i32);
                            addrs.push_back(addr);
                        }
                    }
                    const GlobalAccessResult ares = mem_subsystem->try_access_atomic_warp(
                        l1_cache_, sm_id_, addrs, cycle);
                    if (!ares.accepted) {
                        ++stats_.stall_mshr_full;
                        break;
                    }
                    latency = ares.latency_cycles;
                } else if (inst.opcode == Opcode::SHFL_DOWN_F32 ||
                           inst.opcode == Opcode::SHFL_XOR_F32) {
                    latency = config_.shared_memory.access_latency_cycles + 3u;
                } else if (inst.opcode == Opcode::CP_ASYNC_COMMIT ||
                           inst.opcode == Opcode::CP_ASYNC_WAIT) {
                    latency = 1u;
                } else if (is_shared_mem_op(inst.opcode, elem_bytes)) {
                    std::vector<uint64_t> addrs;
                    addrs.reserve(active_lanes);
                    for (uint32_t lane = 0; lane < w.warp_size(); ++lane) {
                        if ((mask & (1ULL << lane)) != 0) {
                            const int64_t off =
                                static_cast<int64_t>(w.read_u32(lane, inst.src1)) + inst.imm_i32;
                            if (off >= 0) {
                                addrs.push_back(static_cast<uint64_t>(off));
                            }
                        }
                    }
                    latency = mem_subsystem->access_shared_warp(addrs, elem_bytes);
                }
            } else if (inst.opcode == Opcode::SHFL_DOWN_F32 ||
                       inst.opcode == Opcode::SHFL_XOR_F32) {
                latency = 4u;
            } else if (inst.opcode == Opcode::CP_ASYNC_COMMIT ||
                       inst.opcode == Opcode::CP_ASYNC_WAIT) {
                latency = 1u;
            }

            // Register-file operand collector: charge bank conflicts across distinct source regs.
            if (config_.register_file.bank_conflicts_enabled) {
                const uint32_t nbanks = std::max(1u, config_.register_file.num_banks);
                std::vector<uint16_t> srcs = inst.read_registers();
                std::sort(srcs.begin(), srcs.end());
                srcs.erase(std::unique(srcs.begin(), srcs.end()), srcs.end());
                if (srcs.size() > 1) {
                    std::vector<uint32_t> counts(nbanks, 0u);
                    uint32_t max_c = 0u;
                    for (uint16_t r : srcs) {
                        const uint32_t c = ++counts[r % nbanks];
                        if (c > max_c) {
                            max_c = c;
                        }
                    }
                    if (max_c > 1u) {
                        const uint32_t extra =
                            (max_c - 1u) * config_.register_file.bank_access_latency_cycles;
                        latency += extra;
                        ++stats_.reg_bank_conflicts;
                        stats_.reg_bank_conflict_cycles += extra;
                    }
                }
            }

            (void)pipelines_.try_accept(inst.pipeline(), cycle);

            uint64_t eligible_others = 0;
            for (uint32_t owned_slot : schedulers_[s].owned_warps()) {
                if (owned_slot != slot && candidates[owned_slot].eligible()) {
                    ++eligible_others;
                }
            }
            stats_.stall_not_selected += eligible_others;

            const uint64_t ready_cycle = cycle + latency;
            stats_.max_inflight_cycle = std::max(stats_.max_inflight_cycle, ready_cycle);

            if (inst.opcode == Opcode::CP_ASYNC_F32) {
                slot_ref.open_cp_async_ready = std::max(slot_ref.open_cp_async_ready, ready_cycle);
            } else if (inst.opcode == Opcode::CP_ASYNC_COMMIT) {
                slot_ref.committed_cp_async_groups.push_back(slot_ref.open_cp_async_ready);
                slot_ref.open_cp_async_ready = 0;
            }

            if (counts_as_fp32_compute(inst.opcode)) {
                stats_.fp32_ops += static_cast<uint64_t>(active_lanes) * ops_per_lane(inst.opcode);
            } else if (counts_as_fp64_compute(inst.opcode)) {
                stats_.fp64_ops += static_cast<uint64_t>(active_lanes) * ops_per_lane(inst.opcode);
            } else if (counts_as_int32_compute(inst.opcode)) {
                stats_.int32_ops += static_cast<uint64_t>(active_lanes) * ops_per_lane(inst.opcode);
            }

            scoreboard_.reserve(slot, inst, ready_cycle);
            if (pipelines_.is_long_latency(inst) &&
                latency > config_.l1_cache.hit_latency_cycles + 5u) {
                slot_ref.long_latency_until = ready_cycle;
            }

            w.execute_step(program, kernel_params, global_mem, slot_ref.block_it->block.shared_mem());
            schedulers_[s].notify_issued(slot);
            ++stats_.warp_instructions_issued;

            // Prevent the same warp from dual-issuing dependent/second instructions in one cycle.
            candidates[slot].finished = true;
        }
    }

    // 4. Retire any blocks whose warps have all reached EXIT.
    retire_finished_blocks();
}

} // namespace jpgpu

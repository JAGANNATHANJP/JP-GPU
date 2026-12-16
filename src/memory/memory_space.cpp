/// @file memory_space.cpp
/// @brief Implementation of flat byte-addressable MemorySpace.

#include "memory/memory_space.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace jpgpu {

MemorySpace::MemorySpace(uint64_t capacity_bytes)
    : storage_(capacity_bytes, 0)
{
    if (capacity_bytes == 0) {
        throw std::runtime_error("MemorySpace capacity_bytes must be > 0");
    }
}

void MemorySpace::check_range(uint64_t addr, uint64_t bytes) const {
    if (addr > capacity_bytes() || bytes > capacity_bytes() - addr) {
        throw std::runtime_error(
            "MemorySpace out-of-bounds access at addr=" + std::to_string(addr) +
            " size=" + std::to_string(bytes) +
            " (capacity=" + std::to_string(capacity_bytes()) + ")");
    }
}

uint64_t MemorySpace::allocate(uint64_t bytes, uint64_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1u)) != 0) {
        throw std::runtime_error("MemorySpace::allocate alignment must be a power of 2");
    }
    if (bytes == 0) {
        throw std::runtime_error("MemorySpace::allocate bytes must be > 0");
    }

    const uint64_t mask = alignment - 1u;
    const uint64_t aligned = (next_offset_ + mask) & ~mask;
    if (aligned < next_offset_ || aligned > capacity_bytes() ||
        bytes > capacity_bytes() - aligned) {
        throw std::runtime_error("MemorySpace out of memory during allocate()");
    }
    next_offset_ = aligned + bytes;
    return aligned;
}

void MemorySpace::reset() noexcept {
    std::fill(storage_.begin(), storage_.end(), static_cast<uint8_t>(0));
    next_offset_ = 0;
}

void MemorySpace::copy_to_device(uint64_t dev_addr, const void* host_src, uint64_t bytes) {
    if (bytes == 0) {
        return;
    }
    if (host_src == nullptr) {
        throw std::runtime_error("MemorySpace::copy_to_device received null host_src");
    }
    check_range(dev_addr, bytes);
    std::memcpy(storage_.data() + dev_addr, host_src, bytes);
}

void MemorySpace::copy_from_device(void* host_dst, uint64_t dev_addr, uint64_t bytes) const {
    if (bytes == 0) {
        return;
    }
    if (host_dst == nullptr) {
        throw std::runtime_error("MemorySpace::copy_from_device received null host_dst");
    }
    check_range(dev_addr, bytes);
    std::memcpy(host_dst, storage_.data() + dev_addr, bytes);
}

uint32_t MemorySpace::read_u32(uint64_t addr) const {
    check_range(addr, sizeof(uint32_t));
    uint32_t val = 0;
    std::memcpy(&val, storage_.data() + addr, sizeof(val));
    return val;
}

void MemorySpace::write_u32(uint64_t addr, uint32_t val) {
    check_range(addr, sizeof(uint32_t));
    std::memcpy(storage_.data() + addr, &val, sizeof(val));
}

int32_t MemorySpace::read_i32(uint64_t addr) const {
    return static_cast<int32_t>(read_u32(addr));
}

void MemorySpace::write_i32(uint64_t addr, int32_t val) {
    write_u32(addr, static_cast<uint32_t>(val));
}

float MemorySpace::read_f32(uint64_t addr) const {
    check_range(addr, sizeof(float));
    float val = 0.0f;
    std::memcpy(&val, storage_.data() + addr, sizeof(val));
    return val;
}

void MemorySpace::write_f32(uint64_t addr, float val) {
    check_range(addr, sizeof(float));
    std::memcpy(storage_.data() + addr, &val, sizeof(val));
}

uint64_t MemorySpace::read_u64(uint64_t addr) const {
    check_range(addr, sizeof(uint64_t));
    uint64_t val = 0;
    std::memcpy(&val, storage_.data() + addr, sizeof(val));
    return val;
}

void MemorySpace::write_u64(uint64_t addr, uint64_t val) {
    check_range(addr, sizeof(uint64_t));
    std::memcpy(storage_.data() + addr, &val, sizeof(val));
}

double MemorySpace::read_f64(uint64_t addr) const {
    check_range(addr, sizeof(double));
    double val = 0.0;
    std::memcpy(&val, storage_.data() + addr, sizeof(val));
    return val;
}

void MemorySpace::write_f64(uint64_t addr, double val) {
    check_range(addr, sizeof(double));
    std::memcpy(storage_.data() + addr, &val, sizeof(val));
}

} // namespace jpgpu

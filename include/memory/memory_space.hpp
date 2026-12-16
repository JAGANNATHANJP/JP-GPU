#pragma once
/// @file memory_space.hpp
/// @brief Byte-addressable flat memory buffer for Global and Shared memory modeling.

#include <cstdint>
#include <vector>

namespace jpgpu {

/// Flat byte-addressable memory space with aligned allocation and bounds-checked I/O.
class MemorySpace {
public:
    explicit MemorySpace(uint64_t capacity_bytes);

    [[nodiscard]] uint64_t capacity_bytes() const noexcept {
        return static_cast<uint64_t>(storage_.size());
    }
    [[nodiscard]] uint64_t allocated_bytes() const noexcept { return next_offset_; }

    /// Bump-allocate an aligned region and return its device byte address.
    /// Throws std::runtime_error if capacity is exceeded or alignment is invalid.
    [[nodiscard]] uint64_t allocate(uint64_t bytes, uint64_t alignment = 128);

    /// Reset bump allocator offset and zero out memory.
    void reset() noexcept;

    /// Host <-> device raw byte copies.
    void copy_to_device(uint64_t dev_addr, const void* host_src, uint64_t bytes);
    void copy_from_device(void* host_dst, uint64_t dev_addr, uint64_t bytes) const;

    /// Strict-aliasing-safe typed loads and stores.
    [[nodiscard]] uint32_t read_u32(uint64_t addr) const;
    void write_u32(uint64_t addr, uint32_t val);

    [[nodiscard]] int32_t read_i32(uint64_t addr) const;
    void write_i32(uint64_t addr, int32_t val);

    [[nodiscard]] float read_f32(uint64_t addr) const;
    void write_f32(uint64_t addr, float val);

    [[nodiscard]] uint64_t read_u64(uint64_t addr) const;
    void write_u64(uint64_t addr, uint64_t val);

    [[nodiscard]] double read_f64(uint64_t addr) const;
    void write_f64(uint64_t addr, double val);

private:
    void check_range(uint64_t addr, uint64_t bytes) const;

    std::vector<uint8_t> storage_;
    uint64_t next_offset_ = 0;
};

} // namespace jpgpu

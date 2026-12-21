#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace warpdb::cuda {

constexpr std::size_t default_device_budget(std::size_t free_bytes) {
    // Leave 30% free for other allocations. Split before multiplying to
    // round down without overflow or floating-point drift.
    return free_bytes / 10 * 7 + (free_bytes % 10 * 7) / 10;
}

// Host planning and device allocation share the same padding and bounds checks.
class ArenaLayout {
public:
    static constexpr std::size_t alignment = 128;

    explicit ArenaLayout(std::size_t capacity) : capacity_(capacity) {}

    template <typename T>
    std::size_t reserve(std::size_t count) {
        static_assert(alignment % alignof(T) == 0, "unsupported arena element alignment");
        if (!count) return 0;

        // INVARIANT: a rejected request never advances the cursor. Check the
        // size and padding separately so a wrapped sum cannot alias live data.
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("arena allocation size overflow");
        }
        const auto bytes = count * sizeof(T);
        const auto padding = (alignment - used_ % alignment) % alignment;
        const auto remaining = capacity_ - used_;
        if (padding > remaining || bytes > remaining - padding) {
            throw std::length_error("device arena capacity exceeded");
        }

        const auto offset = used_ + padding;
        used_ = offset + bytes;
        requested_ += bytes;
        if (used_ > peak_) peak_ = used_;
        return offset;
    }

    void reset() {
        requested_ = 0;
        used_ = 0;
    }

    std::size_t capacity_bytes() const { return capacity_; }
    std::size_t requested_bytes() const { return requested_; }
    std::size_t used_bytes() const { return used_; }
    std::size_t peak_bytes() const { return peak_; }

private:
    std::size_t capacity_;
    std::size_t requested_ = 0;
    std::size_t used_ = 0;
    std::size_t peak_ = 0;
};

} // namespace warpdb::cuda

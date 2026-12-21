#pragma once

#include "arena_layout.hpp"
#include "resources.cuh"

#include <cstdint>

namespace warpdb::cuda {

class Arena {
public:
    explicit Arena(std::size_t bytes) : storage_(bytes), layout_(bytes) {
        // Every offset assumes this base alignment. Reject a misaligned
        // allocation before exposing any typed pointer to a kernel.
        if (reinterpret_cast<std::uintptr_t>(storage_.data()) % ArenaLayout::alignment) {
            throw std::runtime_error("misaligned device arena");
        }
    }

    template <typename T>
    [[nodiscard]] T* allocate(std::size_t count) {
        if (!count) return nullptr;
        const auto offset = layout_.reserve<T>(count);
        return reinterpret_cast<T*>(storage_.data() + offset);
    }

    void reset(const Stream& stream) {
        // INVARIANT: all borrowers use this one stream. If any work fails,
        // leave the cursor intact rather than reusing potentially live bytes.
        stream.wait();
        layout_.reset();
    }

    std::size_t capacity_bytes() const { return layout_.capacity_bytes(); }
    std::size_t requested_bytes() const { return layout_.requested_bytes(); }
    std::size_t used_bytes() const { return layout_.used_bytes(); }
    std::size_t peak_bytes() const { return layout_.peak_bytes(); }

private:
    DeviceBuffer<std::uint8_t> storage_;
    ArenaLayout layout_;
};

} // namespace warpdb::cuda

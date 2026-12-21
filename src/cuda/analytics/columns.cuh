#pragma once

#include "arena.cuh"
#include "engine/analytics.hpp"

#include <initializer_list>
#include <limits>

namespace warpdb::analytics {
using Key = std::int32_t;
using Row = std::uint64_t;
using Word = unsigned long long;
using cuda::Arena;
using cuda::Stream;
using cuda::check;

constexpr unsigned threads = 256;
constexpr Row max_rows = std::numeric_limits<Key>::max();
constexpr Key max_price = 10'000'000;

// INVARIANT: each line contributes at most one nonnegative product. This
// bound protects every partial sum as well as the signed result.
static_assert(max_rows * max_price * 100 <= std::numeric_limits<std::int64_t>::max());
static_assert(sizeof(std::size_t) >= sizeof(Row));

inline void validate(Row size, std::initializer_list<const Key*> columns) {
    if (size > max_rows) throw std::length_error("analytics table exceeds dense int32 IDs");
    for (auto* column : columns) {
        if (size && !column) throw std::invalid_argument("missing analytics column");
    }
}

inline unsigned blocks(Row size) {
    return static_cast<unsigned>((size + threads - 1) / threads);
}

inline std::size_t budget(std::size_t bytes, std::size_t buffers) {
    // Count worst-case alignment padding before admitting any transfers.
    const auto required = bytes + buffers * cuda::ArenaLayout::alignment;
    std::size_t free, total;
    check(cudaMemGetInfo(&free, &total), "read analytics memory");
    if (required > cuda::default_device_budget(free)) {
        throw std::length_error("analytics stage exceeds device budget");
    }
    return required;
}

inline Key* upload(const Key* input, Row size, Arena& arena, const Stream& stream) {
    auto* output = arena.allocate<Key>(size);
    if (size) {
        check(cudaMemcpyAsync(output, input, size * sizeof(Key), cudaMemcpyHostToDevice,
                              stream.get()), "upload analytics column");
    }
    return output;
}

__device__ inline bool valid(Key price, Key discount) {
    return price >= 0 && price <= max_price && discount >= 0 && discount <= 100;
}
} // namespace warpdb::analytics

#pragma once

#include "engine/cpu.hpp"

#include <cstdint>
#include <vector>

namespace warpdb::cuda {

class Arena;
class Stream;

struct Groups {
    // IDs map original label positions to dense slots in ascending portfolio order.
    std::uint64_t* ids;
    unsigned long long* sums;
    unsigned long long* matches;
    std::int32_t* keys;
    std::uint64_t size;
};

// All consumers must use the same stream and keep the arena alive. Prove
// signed sum and count bounds before issuing 64-bit atomic updates.
[[nodiscard]] Groups prepare_groups(const Labels& labels, Arena& arena, const Stream& stream);

// Each call borrows fresh sort scratch until the next stage reset.
[[nodiscard]] std::vector<Group> finish_groups(const Groups& groups, std::uint64_t limit,
                                              Arena& arena, const Stream& stream,
                                              std::uint64_t* cardinality = nullptr);

} // namespace warpdb::cuda

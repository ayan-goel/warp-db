#pragma once

#include "selection.cuh"

#include <cstdint>

namespace warpdb::cuda {

struct JoinRanges {
    // starts and counts index runs in sorted_labels, whose entries point
    // back to the original labels. offsets includes the terminal match count.
    std::uint64_t* sorted_labels;
    std::uint64_t* starts;
    std::uint64_t* counts;
    std::uint64_t* offsets;
};

// Supply the selection from the same validated dataset. The input columns
// and the arena must outlive the enqueued work on stream.
[[nodiscard]] JoinRanges probe_labels(const Dataset& data, const Selection& selected,
                                      Arena& arena, const Stream& stream);

} // namespace warpdb::cuda

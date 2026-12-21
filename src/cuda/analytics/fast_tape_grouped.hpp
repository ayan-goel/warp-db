#pragma once

#include "fast_tape_pack.hpp"

#include <numeric>
#include <vector>

namespace warpdb::analytics::fast {
constexpr unsigned short_rows = 64;
constexpr unsigned segment_rows = 256;
constexpr unsigned split_flag = 1u << 15;

struct Segment {
    unsigned first;
    std::uint16_t symbol, size_flags;
};

inline unsigned segment_capacity(Shape s) {
    // A nonempty symbol uses one descriptor plus one per additional full
    // chunk boundary crossed. This bounds the directory before packing.
    return s.symbols + s.trades / segment_rows;
}

struct Directory {
    std::vector<Segment> segments;
    unsigned small{};
};

inline Directory pack_grouped(const Tape& tape, Shape s, Word* trades, unsigned* labels) {
    std::vector<unsigned> offsets(s.symbols + 1);
    for (auto id : tape.data().trades.symbol_id) ++offsets[static_cast<unsigned>(id) + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

    // Partition the directory by run length to keep adjacent lanes equally
    // busy. A split symbol must use atomic merges even for its last tail.
    Directory result;
    result.segments.reserve(segment_capacity(s));
    for (bool small : {true, false}) {
        for (unsigned id = 0; id < s.symbols; ++id) {
            const unsigned end = offsets[id + 1], n = end - offsets[id];
            if ((n <= short_rows) != small) continue;
            const unsigned flags = n > segment_rows ? split_flag : 0;
            for (unsigned i = offsets[id]; i < end; i += segment_rows) {
                const unsigned size = std::min(end - i, segment_rows);
                result.segments.push_back({i, static_cast<std::uint16_t>(id),
                                           static_cast<std::uint16_t>(size | flags)});
            }
        }
        if (small) result.small = static_cast<unsigned>(result.segments.size());
    }
    pack(tape, s, trades, labels, offsets.data());
    return result;
}
} // namespace warpdb::analytics::fast

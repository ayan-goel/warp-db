#pragma once

#include "window_pack.hpp"

#include <utility>

namespace warpdb::analytics::window {
inline constexpr unsigned price_flag = 0x80000000u;
inline constexpr unsigned wide_flag = 0x40000000u;
inline constexpr unsigned price_rows = 192;
inline constexpr unsigned hot_rows = 4096;

struct PriceImage {
    Image image;
    std::array<std::vector<unsigned char>, 4> ticks;
};

namespace prices {
struct Cursor {
    unsigned quantity, tick;
};

inline void scatter(const fast::Word* source, unsigned rows, const Segment& run,
                    Bucket& out, std::vector<unsigned char>& ticks, unsigned first_tick) {
    // All segments of a symbol use the same base. Only the final segment
    // has padding, so the histogram can walk the run as a contiguous array.
    static_assert(segment_rows % 3 == 0 && price_rows % 6 == 0);
    std::array<unsigned, 128> counts{};
    for (unsigned i = 0; i < rows; ++i) {
        const auto row = source[i / 3] >> (21 * (i % 3));
        ++counts[(row >> 10) & 127];
    }

    std::array<Cursor, 128> cursors{};
    unsigned words = static_cast<unsigned>(out.words.size());
    unsigned tick = first_tick;
    for (unsigned delta = 0; delta < counts.size(); ++delta) {
        cursors[delta] = {words * 6, tick};
        tick += counts[delta];
        for (unsigned offset = 0; offset < counts[delta]; offset += price_rows) {
            const auto n = std::min(price_rows, counts[delta] - offset);
            out.segments.push_back({words, n, price_flag | (run.base + delta), run.symbol});
            words += (n + 5) / 6;
        }
    }
    out.words.resize(words);
    ticks.resize((tick + 1) / 2);

    // Word boundaries pad quantity runs for coalesced warp loads. Tick
    // nibbles instead share a dense stream across every price and symbol.
    for (unsigned i = 0; i < rows; ++i) {
        const auto row = source[i / 3] >> (21 * (i % 3));
        auto& cursor = cursors[(row >> 10) & 127];
        const unsigned q = cursor.quantity++, t = cursor.tick++;
        out.words[q / 6] |= (row & 1023) << (10 * (q % 6));
        ticks[t / 2] |= static_cast<unsigned char>(((row >> 17) & 15) << (4 * (t % 2)));
    }
}

inline void repack(Bucket& bucket, std::vector<unsigned char>& ticks) {
    Bucket out;
    unsigned hot = 0;
    const auto& segments = bucket.segments;
    for (std::size_t begin = 0; begin < segments.size();) {
        const auto& run = segments[begin];
        std::size_t end = begin + 1;
        unsigned rows = run.rows;
        while (end < segments.size() && segments[end].symbol == run.symbol) {
            rows += segments[end++].rows;
        }
        // Delay allocation until a hot symbol exists. Even 128 distinct
        // prices add at most 128 partial words, covered by the 4,096-row cutoff.
        if (rows >= hot_rows) {
            if (hot == 0) {
                out.words.reserve(bucket.words.size());
                out.words.insert(out.words.end(), bucket.words.begin(), bucket.words.begin() + run.first);
                out.segments.assign(segments.data(), segments.data() + begin);
                ticks.reserve((bucket.words.size() * 3 + 1) / 2);
            }
            scatter(bucket.words.data() + run.first, rows, run, out, ticks, hot);
            hot += rows;
        } else if (hot) {
            for (std::size_t i = begin; i < end; ++i) {
                auto part = segments[i];
                const auto* src = bucket.words.data() + part.first;
                part.first = static_cast<unsigned>(out.words.size());
                out.segments.push_back(part);
                out.words.insert(out.words.end(), src, src + (part.rows + 2) / 3);
            }
        }
        begin = end;
    }
    if (hot) bucket = std::move(out);
}
} // namespace prices

inline PriceImage encode_prices(const Tape& tape) {
    PriceImage result{encode(tape), {}};
    for (unsigned i = 0; i < result.ticks.size(); ++i) {
        prices::repack(result.image.buckets[i], result.ticks[i]);
    }
    return result;
}
} // namespace warpdb::analytics::window

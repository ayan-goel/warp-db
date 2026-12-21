#pragma once

#include "fast_tape_pack.hpp"

#include <array>

namespace warpdb::analytics::window {
inline constexpr unsigned segment_rows = 768;

struct Segment {
    unsigned first, rows, base, symbol;
};

struct Bucket {
    std::vector<unsigned long long> words;
    std::vector<Segment> segments;
};

struct Image {
    std::array<Bucket, 4> buckets;
    std::vector<std::uint16_t> labels;
    unsigned fanout{};
};

struct Run {
    unsigned rows{}, base{1u << 20}, cursor{};
};

inline void layout(Bucket& bucket, Run* runs, unsigned symbols) {
    // The input cap bounds the directory to 65,536 runs per bucket plus
    // one split per 768 trades. Each split starts on a fresh word.
    unsigned words = 0;
    for (unsigned id = 0; id < symbols; ++id) {
        auto& run = runs[id];
        run.cursor = words * 3;
        for (unsigned offset = 0; offset < run.rows; offset += segment_rows) {
            const unsigned n = std::min(segment_rows, run.rows - offset);
            bucket.segments.push_back({words, n, run.base, id});
            words += (n + 2) / 3;
        }
    }
    bucket.words.resize(words);
}

inline Image encode(const Tape& tape) {
    const auto s = fast::shape(tape);
    const auto& [t, l] = tape.data();
    Image result;
    // Only fixed, consecutive fanout lets the GPU infer a label's symbol
    // from its position. Reject any mismatch before discarding symbol IDs.
    if (s.labels % s.symbols) throw std::invalid_argument("uneven window labels");
    result.fanout = s.labels / s.symbols;
    result.labels.resize(s.labels);
    for (unsigned i = 0; i < s.labels; ++i) {
        if (static_cast<unsigned>(l.symbol_id[i]) != i / result.fanout) {
            throw std::invalid_argument("unordered window labels");
        }
        result.labels[i] = static_cast<std::uint16_t>(l.portfolio_id[i]);
    }

    std::vector<Run> runs(result.buckets.size() * s.symbols);
    for (unsigned i = 0; i < s.trades; ++i) {
        // Tape already validates nonnegative prices, quantities and key
        // bounds. Check time before subtraction, even for excluded buckets.
        if (t.ts[i] < 90 || t.ts[i] >= 130 || t.qty[i] > 1023 || t.price_ticks[i] >= (1 << 20)) {
            throw std::invalid_argument("trade exceeds window domain");
        }
        const unsigned bucket = static_cast<unsigned>(t.ts[i] - 90) / 10;
        auto& run = runs[bucket * s.symbols + static_cast<unsigned>(t.symbol_id[i])];
        ++run.rows;
        run.base = std::min(run.base, static_cast<unsigned>(t.price_ticks[i]));
    }
    for (unsigned b = 0; b < result.buckets.size(); ++b) {
        layout(result.buckets[b], runs.data() + b * s.symbols, s.symbols);
    }

    // Stable counting scatter preserves duplicates without sorting full
    // rows. Zero-initialized words let each of three rows write its own bits.
    for (unsigned i = 0; i < s.trades; ++i) {
        const unsigned tick = static_cast<unsigned>(t.ts[i] - 90), bucket = tick / 10;
        auto& run = runs[bucket * s.symbols + static_cast<unsigned>(t.symbol_id[i])];
        const unsigned delta = static_cast<unsigned>(t.price_ticks[i]) - run.base;
        if (delta > 127) throw std::invalid_argument("window price span exceeds seven bits");
        const fast::Word row = (tick % 10 << 17) | (delta << 10) | static_cast<unsigned>(t.qty[i]);
        const unsigned pos = run.cursor++;
        result.buckets[bucket].words[pos / 3] |= row << (21 * (pos % 3));
    }
    return result;
}
} // namespace warpdb::analytics::window

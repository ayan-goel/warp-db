#pragma once

#include "fast_tape_pack.hpp"

namespace warpdb::analytics::fast {
constexpr unsigned batch = 1u << 18;

inline unsigned delta_fanout(const Tape& tape, Shape s) {
    const auto& labels = tape.data().labels;
    // Keep the dictionary and all chunks inside the original trade buffer.
    // A tiny shard can cost more bytes to encode than its wide representation.
    if (4ull * s.symbols > 3ull * s.trades || s.labels % s.symbols) return 0;
    const unsigned fanout = s.labels / s.symbols;
    for (unsigned i = 0; i < s.labels; ++i) {
        if (static_cast<unsigned>(labels.symbol_id[i]) != i / fanout) return 0;
    }
    return fanout;
}

inline unsigned delta_pack(const Tape& tape, Shape s, Word* trades, unsigned* labels) {
    const unsigned fanout = delta_fanout(tape, s);
    if (!fanout) return 0;

    const auto& [t, l] = tape.data();
    auto* base = reinterpret_cast<unsigned*>(trades);
    std::fill_n(base, s.symbols, ~0u);
    for (unsigned i = 0; i < s.trades; ++i) {
        if (t.price_ticks[i] >= (1 << 20)) return 0;
        auto& minimum = base[t.symbol_id[i]];
        minimum = std::min(minimum, static_cast<unsigned>(t.price_ticks[i]));
    }

    // Full chunks occupy a multiple of four bytes, so each metadata array
    // remains aligned even when the final price array has an odd length.
    auto* cursor = reinterpret_cast<unsigned char*>(base + s.symbols);
    for (unsigned begin = 0; begin < s.trades; begin += batch) {
        const unsigned n = std::min(batch, s.trades - begin);
        auto* fields = reinterpret_cast<unsigned*>(cursor);
        auto* offsets = reinterpret_cast<unsigned char*>(fields + n);
        for (unsigned j = 0; j < n; ++j) {
            const auto i = begin + j;
            const auto id = static_cast<unsigned>(t.symbol_id[i]);
            const auto delta = static_cast<Word>(t.ts[i]) - static_cast<Word>(s.epoch);
            const auto price = static_cast<unsigned>(t.price_ticks[i]) - base[id];
            // Never narrow lossy values. The wide packer rewrites the whole
            // buffer if any row fails, including a row in the final chunk.
            if (delta > 31 || price > 255 || t.qty[i] > 1023) return 0;
            fields[j] = id | (static_cast<unsigned>(t.qty[i]) << 16)
                           | (static_cast<unsigned>(delta) << 26);
            offsets[j] = static_cast<unsigned char>(price);
        }
        cursor = offsets + n;
    }
    auto* ids = reinterpret_cast<std::uint16_t*>(labels);
    for (unsigned i = 0; i < s.labels; ++i) ids[i] = static_cast<std::uint16_t>(l.portfolio_id[i]);
    return fanout;
}
} // namespace warpdb::analytics::fast

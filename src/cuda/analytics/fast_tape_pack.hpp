#pragma once

#include "engine/tape.hpp"

#include <algorithm>

namespace warpdb::analytics::fast {
using Word = unsigned long long;
static_assert(sizeof(Word) == 8 && sizeof(unsigned) == 4);

struct Shape {
    unsigned trades, labels, symbols, groups;
    std::int64_t epoch;

    std::size_t bytes() const { return trades * sizeof(Word) + labels * sizeof(unsigned); }
};

inline Shape shape(const Tape& tape) {
    const auto& [t, l] = tape.data();
    // A 16-bit index must address every dictionary slot. Reject a wider
    // snapshot before allocating GPU buffers so the caller can replan.
    if (!t.size() || !l.size() || tape.symbols() > 65536 || tape.portfolios() > 65536) {
        throw std::invalid_argument("unsupported compact tape dimensions");
    }
    Shape result{static_cast<unsigned>(t.size()), static_cast<unsigned>(l.size()),
                 tape.symbols(), tape.portfolios(), *std::min_element(t.ts.begin(), t.ts.end())};
    if (result.bytes() > (256ull << 20)) throw std::length_error("compact staging exceeds 256 MiB");
    return result;
}

inline void pack(const Tape& tape, Shape s, Word* trades, unsigned* labels,
                 unsigned* cursors = nullptr) {
    const auto& [t, l] = tape.data();
    for (unsigned i = 0; i < s.trades; ++i) {
        // Tape already checks nonnegative products and index bounds. Unsigned
        // subtraction also handles snapshots spanning both signed extremes.
        const auto delta = static_cast<Word>(t.ts[i]) - static_cast<Word>(s.epoch);
        if (delta > 65535 || t.price_ticks[i] >= (1 << 20) || t.qty[i] >= (1 << 12)) {
            throw std::invalid_argument("trade exceeds compact field width");
        }
        const unsigned id = static_cast<unsigned>(t.symbol_id[i]);
        const unsigned pos = cursors ? cursors[id]++ : i;
        trades[pos] = (delta << 48) | (static_cast<Word>(t.price_ticks[i]) << 28)
                    | (static_cast<Word>(t.qty[i]) << 16) | id;
    }
    for (unsigned i = 0; i < s.labels; ++i) {
        labels[i] = (static_cast<unsigned>(l.portfolio_id[i]) << 16)
                  | static_cast<unsigned>(l.symbol_id[i]);
    }
}
} // namespace warpdb::analytics::fast

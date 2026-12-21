#pragma once

#include "market_histogram.hpp"

#include <cstring>
#include <tuple>

namespace warpdb::analytics::window {
namespace market {

struct Trade {
    unsigned symbol, price, qty, ms;

    auto key() const { return std::tuple{symbol, price, qty > 1023}; }
};

inline void pack(std::vector<Trade>& trades, Bucket& bucket, std::vector<unsigned char>& ticks) {
    // Separate large quantities at the same price. One large order must
    // neither widen every nearby trade nor be split into multiple matches.
    std::sort(trades.begin(), trades.end(), [](const Trade& a, const Trade& b) {
        return a.key() < b.key();
    });
    ticks.resize(trades.size() * sizeof(unsigned));
    for (unsigned i = 0; i < trades.size();) {
        const auto& first = trades[i];
        const bool wide = first.qty > 1023;
        const unsigned slots = wide ? 2 : 6;
        const unsigned bits = wide ? 32 : 10;
        const auto base = price_flag | (wide ? wide_flag : 0u) | first.price;
        Segment part{static_cast<unsigned>(bucket.words.size()), 0, base, first.symbol};
        do {
            const auto& row = trades[i];
            std::memcpy(ticks.data() + i * sizeof(unsigned), &row.ms, sizeof(unsigned));
            const unsigned slot = part.rows % slots;
            if (!slot) bucket.words.push_back(0);
            bucket.words.back() |= static_cast<fast::Word>(row.qty) << (slot * bits);
            ++i;
            ++part.rows;
        } while (i < trades.size() && part.rows < 32 * slots && trades[i].key() == first.key());
        bucket.segments.push_back(part);
    }
}
} // namespace market

inline PriceImage encode_market(const Tape& tape, bool force_sort = false) {
    const auto s = fast::shape(tape);
    const auto& [t, l] = tape.data();
    PriceImage result;
    // This plan ranks instruments directly. Only an identity mapping can
    // substitute the pair ID for the portfolio ID without changing results.
    if (s.groups != s.symbols || s.labels != s.symbols)
        throw std::invalid_argument("expected one output per trading pair");
    result.image.fanout = 1;
    for (unsigned i = 0; i < s.symbols; ++i) {
        if (static_cast<unsigned>(l.symbol_id[i]) != i || l.portfolio_id[i] != l.symbol_id[i])
            throw std::invalid_argument("expected identity labels");
        result.image.labels.push_back(static_cast<std::uint16_t>(i));
    }
    if (!force_sort && market::try_histogram(tape, result)) return result;
    std::array<std::vector<market::Trade>, 2> halves;
    for (unsigned i = 0; i < s.trades; ++i) {
        // Tape enforces nonnegative prices and sizes. The upper price bits
        // select the decoder, so out-of-domain prices must fail before packing.
        if (t.ts[i] < 0 || t.ts[i] >= 2 * market::noon || t.price_ticks[i] >= wide_flag)
            throw std::invalid_argument("market time or price out of range");
        halves[t.ts[i] >= market::noon].push_back({
            static_cast<unsigned>(t.symbol_id[i]), static_cast<unsigned>(t.price_ticks[i]),
            static_cast<unsigned>(t.qty[i]), static_cast<unsigned>(t.ts[i])});
    }
    for (unsigned i = 0; i < halves.size(); ++i)
        market::pack(halves[i], result.image.buckets[i], result.ticks[i]);
    return result;
}
} // namespace warpdb::analytics::window

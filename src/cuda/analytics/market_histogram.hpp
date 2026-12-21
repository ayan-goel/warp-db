#pragma once

#include "price_pack.hpp"

#include <cstring>

namespace warpdb::analytics::window::market {
constexpr unsigned noon = 43'200'000;

struct Range {
    unsigned key, begin, end, low, high, step;
};

struct Cursor {
    unsigned count{}, word{}, tick{}, shift{};
};

inline void scatter(const Tape& tape, Range r, Bucket& out, std::vector<unsigned char>& ticks) {
    const auto& t = tape.data().trades;
    std::vector<Cursor> bins(2 * ((r.high - r.low) / r.step + 1));
    auto bin = [&](unsigned i) -> Cursor& {
        const auto price = static_cast<unsigned>(t.price_ticks[i]) - r.low;
        return bins[2 * (price / r.step) + (t.qty[i] > 1023)];
    };
    for (unsigned i = r.begin; i < r.end; ++i) ++bin(i).count;

    unsigned words = static_cast<unsigned>(out.words.size());
    unsigned bytes = static_cast<unsigned>(ticks.size());
    for (unsigned index = 0; index < bins.size(); ++index) {
        auto& cur = bins[index];
        if (!cur.count) continue;
        const bool wide = index % 2;
        const unsigned slots = wide ? 2 : 6;
        const auto price = r.low + (index / 2) * r.step;
        cur.word = words;
        cur.tick = bytes;
        bytes += 4 * cur.count;
        for (unsigned n = cur.count; n;) {
            const unsigned rows = std::min(n, 32 * slots);
            out.segments.push_back({words, rows, price_flag | (wide ? wide_flag : 0u) | price, r.key / 2});
            words += (rows + slots - 1) / slots;
            n -= rows;
        }
    }
    out.words.resize(words);
    ticks.resize(bytes);
    for (unsigned i = r.begin; i < r.end; ++i) {
        auto& cur = bin(i);
        const auto ms = static_cast<unsigned>(t.ts[i]);
        std::memcpy(ticks.data() + cur.tick, &ms, sizeof(ms));
        cur.tick += sizeof(ms);
        out.words[cur.word] |= static_cast<fast::Word>(t.qty[i]) << cur.shift;
        cur.shift += t.qty[i] > 1023 ? 32 : 10;
        if (cur.shift >= 60) {
            ++cur.word;
            cur.shift = 0;
        }
    }
}

inline bool try_histogram(const Tape& tape, PriceImage& result) {
    const auto& t = tape.data().trades;
    std::vector<Range> spans;
    // Each key must appear in one contiguous interval. Check every row
    // before emitting anything so a late inversion can use the sort path.
    for (unsigned i = 0; i < t.size(); ++i) {
        if (t.ts[i] < 0 || t.ts[i] >= 2 * noon || t.price_ticks[i] >= wide_flag)
            throw std::invalid_argument("market time or price out of range");
        const unsigned key = 2 * static_cast<unsigned>(t.symbol_id[i]) + (t.ts[i] >= noon);
        const auto price = static_cast<unsigned>(t.price_ticks[i]);
        if (spans.empty() || spans.back().key < key)
            spans.push_back({key, i, i, price, price, 10000});
        auto& r = spans.back();
        if (r.key != key) return false;
        // Prices are decimal ticks. Shrink the stride until every price
        // is representable exactly, including instruments with unit ticks.
        while (r.step > 1 && price % r.step) r.step /= 10;
        r.low = std::min(r.low, price);
        r.high = std::max(r.high, price);
        r.end = i + 1;
    }
    for (auto r : spans) {
        // Bound scratch to 16 MiB and avoid sparse histograms whose
        // initialization would dominate the actual scan.
        const auto distance = (r.high - r.low) / r.step;
        if (distance >= (1u << 19) || distance > 4 * (r.end - r.begin)) return false;
    }
    for (auto r : spans)
        scatter(tape, r, result.image.buckets[r.key % 2], result.ticks[r.key % 2]);
    return true;
}
} // namespace warpdb::analytics::window::market

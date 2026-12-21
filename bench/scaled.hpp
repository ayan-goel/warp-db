#pragma once

#include "engine/fixtures.hpp"

#include <algorithm>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace warpdb::bench {

constexpr unsigned held_out_seed = 2027;

inline Dataset scaled_input(unsigned scale, bool shuffled,
                            Distribution distribution = Distribution::Concentrated) {
    // These are the three declared E2 scales. Their largest symbol and
    // portfolio identifiers fit the reference signed 32-bit columns.
    if (scale != 1 && scale != 2 && scale != 4) throw std::invalid_argument("invalid E2 scale");
    const std::size_t rows = 65'536 * scale;
    const std::size_t matches = 16 * rows;
    const auto fanout = distribution == Distribution::Uniform ? 16 :
                        distribution == Distribution::Concentrated ? 1024 : matches;
    Dataset data;
    auto& [trades, labels] = data;
    trades.symbol_id.resize(rows);
    std::iota(trades.symbol_id.begin(), trades.symbol_id.end(), 0);
    if (shuffled) {
        // Match the E1 permutation across standard libraries. Rejection
        // avoids modulo bias when the remaining length is not a power of two.
        std::mt19937_64 rng(held_out_seed);
        for (auto n = rows; n > 1; --n) {
            const auto limit = rng.max() - rng.max() % n;
            auto draw = rng();
            while (draw >= limit) draw = rng();
            std::swap(trades.symbol_id[n - 1], trades.symbol_id[draw % n]);
        }
    }
    trades.trade_id.reserve(rows);
    for (auto symbol : trades.symbol_id) trades.trade_id.push_back(symbol + 1);
    trades.ts.assign(rows, 100);
    trades.price_ticks.assign(rows, 1);
    trades.qty.assign(rows, 1);
    labels.symbol_id.reserve(matches);
    labels.portfolio_id.reserve(matches);
    for (std::size_t i = 0; i < matches; ++i) {
        labels.symbol_id.push_back(static_cast<std::int32_t>(i / fanout));
        labels.portfolio_id.push_back(static_cast<std::int32_t>(i % 1024));
    }
    return data;
}

inline std::string input_checksum(const Dataset& data) {
    // Hash lengths and fixed-width columns in the same little-endian order
    // as query_latency.cpp so the reference-size inputs are comparable.
    std::uint64_t hash = 14695981039346656037ULL;
    auto append = [&](auto value) {
        auto bits = static_cast<std::uint64_t>(value);
        for (std::size_t i = 0; i < sizeof(value); ++i) {
            hash = (hash ^ (bits & 255u)) * 1099511628211ULL;
            bits >>= 8;
        }
    };
    const auto& [trades, labels] = data;
    append(trades.size());
    for (auto value : trades.trade_id) append(value);
    for (auto value : trades.symbol_id) append(value);
    for (auto value : trades.ts) append(value);
    for (auto value : trades.price_ticks) append(value);
    for (auto value : trades.qty) append(value);
    append(labels.size());
    for (auto value : labels.symbol_id) append(value);
    for (auto value : labels.portfolio_id) append(value);
    std::ostringstream result;
    result << std::hex << std::setfill('0') << std::setw(16) << hash;
    return result.str();
}

} // namespace warpdb::bench

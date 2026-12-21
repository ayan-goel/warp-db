#include "engine/fixtures.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace warpdb {
namespace {

constexpr std::uint64_t probe_rows = 65'536;
constexpr std::uint64_t fanout = 16;
constexpr std::uint64_t build_rows = probe_rows * fanout;

std::uint64_t run_length(Distribution distribution) {
    switch (distribution) {
        case Distribution::Uniform: return fanout;
        case Distribution::Concentrated: return 64 * fanout;
        case Distribution::SingleKey: return build_rows;
    }
    throw std::invalid_argument("Unknown E1 distribution");
}

void shuffle_probes(std::vector<std::int32_t>& symbols, std::uint64_t seed) {
    // Explicit Fisher-Yates draws keep a seed reproducible across standard
    // libraries, which can choose different mappings for std::shuffle.
    std::mt19937_64 rng(seed);
    for (auto remaining = symbols.size(); remaining > 1; --remaining) {
        // Only accept a whole number of equal-sized buckets to avoid modulo bias.
        const auto limit = rng.max() - rng.max() % remaining;
        auto draw = rng();
        while (draw >= limit) {
            draw = rng();
        }
        std::swap(symbols[remaining - 1], symbols[draw % remaining]);
    }
}

} // namespace

Dataset trades_small() {
    return {
        .trades = {
            .trade_id = {1, 2, 3, 4, 5, 6},
            .symbol_id = {10, 10, 20, 30, 20, 20},
            .ts = {100, 101, 102, 103, 99, 110},
            .price_ticks = {120, 100, 50, 999, 80, 70},
            .qty = {2, 3, 4, 1, 2, 1},
        },
        .labels = {
            .symbol_id = {10, 10, 20, 20, 40},
            .portfolio_id = {7, 9, 7, 7, 8},
        },
    };
}

Dataset join_skew(Distribution distribution, std::optional<std::uint64_t> shuffle_seed) {
    const auto matches = run_length(distribution);
    Dataset data;
    auto& [trades, labels] = data;
    trades.symbol_id.resize(probe_rows);
    std::iota(trades.symbol_id.begin(), trades.symbol_id.end(), 0);
    if (shuffle_seed) {
        shuffle_probes(trades.symbol_id, *shuffle_seed);
    }

    // Derive the only varying payload from the symbol so a shuffled trade
    // retains its identity when comparing per-row traces.
    trades.trade_id.reserve(probe_rows);
    for (auto symbol : trades.symbol_id) {
        trades.trade_id.push_back(symbol + 1);
    }
    trades.ts.assign(probe_rows, 100);
    trades.price_ticks.assign(probe_rows, 1);
    trades.qty.assign(probe_rows, 1);

    labels.symbol_id.reserve(build_rows);
    labels.portfolio_id.reserve(build_rows);
    for (std::uint64_t j = 0; j < build_rows; ++j) {
        labels.symbol_id.push_back(static_cast<std::int32_t>(j / matches));
        labels.portfolio_id.push_back(static_cast<std::int32_t>(j % 1024));
    }
    return data;
}

} // namespace warpdb

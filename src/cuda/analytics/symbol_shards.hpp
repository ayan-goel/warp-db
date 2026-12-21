#pragma once

#include "engine/tape.hpp"

#include <utility>
#include <vector>

namespace warpdb::analytics {

// Require a validated whole tape so its overflow bound covers the final
// portfolio reduction, including contributions from other ranks.
inline std::vector<Tape> symbol_shards(const Tape& input, unsigned count) {
    const auto& [trades, labels] = input.data();
    // Match the collective team capacity. The compact path also requires
    // both tables to be nonempty on every worker.
    if (!count || count > 8 || count > input.symbols() ||
        count > trades.size() || count > labels.size()) {
        throw std::invalid_argument("unsupported symbol shard count");
    }
    if (count == 1) return std::vector<Tape>(1, input);

    // Count first so even heavily skewed ranks allocate each column once.
    std::vector<std::size_t> rows(count), pairs(count);
    for (auto id : trades.symbol_id) ++rows[static_cast<unsigned>(id) % count];
    for (auto id : labels.symbol_id) ++pairs[static_cast<unsigned>(id) % count];

    std::vector<Dataset> shards(count);
    for (unsigned rank = 0; rank < count; ++rank) {
        if (!rows[rank] || !pairs[rank]) throw std::invalid_argument("empty symbol shard");
        auto& [t, l] = shards[rank];
        t.trade_id.reserve(rows[rank]);
        t.symbol_id.reserve(rows[rank]);
        t.ts.reserve(rows[rank]);
        t.price_ticks.reserve(rows[rank]);
        t.qty.reserve(rows[rank]);
        l.symbol_id.reserve(pairs[rank]);
        l.portfolio_id.reserve(pairs[rank]);
    }

    // The rank and local ID recover the original symbol exactly. Stable
    // appends preserve duplicate labels and consecutive fanout when present.
    for (std::size_t i = 0; i < trades.size(); ++i) {
        const auto id = static_cast<unsigned>(trades.symbol_id[i]);
        auto& t = shards[id % count].trades;
        t.trade_id.push_back(trades.trade_id[i]);
        t.symbol_id.push_back(static_cast<std::int32_t>(id / count));
        t.ts.push_back(trades.ts[i]);
        t.price_ticks.push_back(trades.price_ticks[i]);
        t.qty.push_back(trades.qty[i]);
    }
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const auto id = static_cast<unsigned>(labels.symbol_id[i]);
        auto& l = shards[id % count].labels;
        l.symbol_id.push_back(static_cast<std::int32_t>(id / count));
        l.portfolio_id.push_back(labels.portfolio_id[i]);
    }

    std::vector<Tape> result;
    result.reserve(count);
    for (unsigned rank = 0; rank < count; ++rank) {
        const unsigned symbols = 1 + (input.symbols() - 1 - rank) / count;
        result.emplace_back(std::move(shards[rank]), symbols, input.portfolios());
    }
    return result;
}
} // namespace warpdb::analytics

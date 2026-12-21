#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace warpdb {

struct Trades {
    std::vector<std::int64_t> trade_id;
    std::vector<std::int32_t> symbol_id;
    std::vector<std::int64_t> ts;
    std::vector<std::int64_t> price_ticks;
    std::vector<std::int32_t> qty;

    [[nodiscard]] std::uint64_t size() const { return trade_id.size(); }
};

struct Labels {
    std::vector<std::int32_t> symbol_id;
    std::vector<std::int32_t> portfolio_id;

    [[nodiscard]] std::uint64_t size() const { return symbol_id.size(); }
};

struct Dataset {
    Trades trades;
    Labels labels;

    void validate() const {
        // Check once before borrowing columns. Unequal lengths make row IDs unsafe.
        const auto rows = trades.size();
        if (trades.symbol_id.size() != rows || trades.ts.size() != rows ||
            trades.price_ticks.size() != rows || trades.qty.size() != rows) {
            throw std::invalid_argument("inconsistent trades column lengths");
        }
        if (labels.portfolio_id.size() != labels.size()) {
            throw std::invalid_argument("inconsistent labels column lengths");
        }
    }
};

} // namespace warpdb

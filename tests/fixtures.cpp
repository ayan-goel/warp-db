#include "engine/fixtures.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace warpdb;

void check(bool condition, const char* reason) {
    if (!condition) {
        throw std::runtime_error(reason);
    }
}

void expect_invalid(const Dataset& data) {
    try {
        data.validate();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Accepted inconsistent column lengths");
}

void check_small() {
    auto data = trades_small();
    data.validate();
    const auto& t = data.trades;
    check(t.trade_id == std::vector<std::int64_t>{1, 2, 3, 4, 5, 6}, "Trade IDs");
    check(t.symbol_id == std::vector<std::int32_t>{10, 10, 20, 30, 20, 20}, "Trade symbols");
    check(t.ts == std::vector<std::int64_t>{100, 101, 102, 103, 99, 110}, "Trade timestamps");
    check(t.price_ticks == std::vector<std::int64_t>{120, 100, 50, 999, 80, 70}, "Trade prices");
    check(t.qty == std::vector<std::int32_t>{2, 3, 4, 1, 2, 1}, "Trade quantities");
    check(data.labels.symbol_id == std::vector<std::int32_t>{10, 10, 20, 20, 40}, "Label symbols");
    check(data.labels.portfolio_id == std::vector<std::int32_t>{7, 9, 7, 7, 8}, "Portfolio IDs");

    Dataset{}.validate();
    data.trades.qty.pop_back();
    expect_invalid(data);
    data = trades_small();
    data.labels.symbol_id.push_back(1);
    expect_invalid(data);
}

void check_skew(Distribution distribution, std::uint64_t matches_per_key) {
    const auto data = join_skew(distribution);
    data.validate();
    const auto& [trades, labels] = data;
    check(trades.size() == 65'536 && labels.size() == 1'048'576, "E1 input sizes");
    for (std::uint64_t i = 0; i < trades.size(); ++i) {
        check(trades.symbol_id[i] == static_cast<std::int32_t>(i), "E1 ordered probes");
        check(trades.trade_id[i] == trades.symbol_id[i] + 1, "E1 trade identity");
        check(trades.ts[i] == 100 && trades.price_ticks[i] == 1 && trades.qty[i] == 1,
              "E1 trade payload");
    }
    for (std::uint64_t i = 0; i < labels.size(); ++i) {
        check(labels.symbol_id[i] == static_cast<std::int32_t>(i / matches_per_key), "E1 build key");
        check(labels.portfolio_id[i] == static_cast<std::int32_t>(i % 1024), "E1 portfolio");
    }
}

void check_shuffle() {
    const auto ordered = join_skew(Distribution::Concentrated);
    auto shuffled = join_skew(Distribution::Concentrated, 42);
    shuffled.validate();
    auto& probes = shuffled.trades.symbol_id;
    // The first four draws fix the tail. This catches library-dependent
    // permutations even when repeated runs on one machine agree.
    const std::vector<std::int32_t> tail{1488, 63026, 61214, 58070};
    check(probes.size() == ordered.trades.size() &&
              std::equal(tail.rbegin(), tail.rend(), probes.rbegin()), "Seed 42 permutation");
    check(probes == join_skew(Distribution::Uniform, 42).trades.symbol_id, "Seed drift");
    const auto zero = join_skew(Distribution::Concentrated, 0).trades.symbol_id;
    check(probes != zero && zero != ordered.trades.symbol_id, "Ignored zero seed");
    check(shuffled.labels.symbol_id == ordered.labels.symbol_id &&
              shuffled.labels.portfolio_id == ordered.labels.portfolio_id,
          "Shuffle changed build rows");
    for (std::uint64_t i = 0; i < shuffled.trades.size(); ++i) {
        check(shuffled.trades.trade_id[i] == probes[i] + 1, "Shuffle broke trade identity");
    }
    std::sort(probes.begin(), probes.end());
    check(probes == ordered.trades.symbol_id, "Shuffle lost or duplicated probe rows");
}

} // namespace

int main() {
    try {
        check_small();
        check_skew(Distribution::Uniform, 16);
        check_skew(Distribution::Concentrated, 1024);
        check_skew(Distribution::SingleKey, 1'048'576);
        check_shuffle();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

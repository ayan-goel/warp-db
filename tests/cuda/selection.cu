#include "arena.cuh"
#include "selection.cuh"
#include "engine/fixtures.hpp"

#include <iostream>
#include <limits>
#include <random>
#include <string_view>

namespace {
using namespace warpdb;
using namespace warpdb::cuda;

void compare(const Dataset& data, const TurnoverPlan& plan, Arena& arena, const Stream& stream) {
    arena.reset(stream);
    const auto expected = execute(data, plan);
    const auto actual = select_trades(data.trades, plan, arena, stream);
    if (actual.count != expected.selected.size()) throw std::runtime_error("selected count");
    if (!actual.count) return;
    std::vector<std::uint64_t> rows(actual.count);
    std::vector<std::int64_t> turnover(actual.count);
    check(cudaMemcpyAsync(rows.data(), actual.rows, rows.size() * sizeof(rows[0]),
                          cudaMemcpyDeviceToHost, stream.get()), "read rows");
    check(cudaMemcpyAsync(turnover.data(), actual.turnover, turnover.size() * sizeof(turnover[0]),
                          cudaMemcpyDeviceToHost, stream.get()), "read turnover");
    stream.wait();
    if (rows != expected.selected) throw std::runtime_error("unstable row order");
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto j = rows[i];
        // The CPU query has already checked every selected product for overflow.
        if (turnover[i] != data.trades.price_ticks[j] * data.trades.qty[j]) {
            throw std::runtime_error("projected turnover");
        }
    }
}

void extremes(Arena& arena, const Stream& stream) {
    auto data = trades_small();
    data.labels = {};
    data.trades.price_ticks[0] = std::numeric_limits<std::int64_t>::min();
    data.trades.qty[0] = 1;
    compare(data, {}, arena, stream);
    data.trades.qty[0] = -1;
    compare(data, {101, 110, 1}, arena, stream);
    arena.reset(stream);
    try {
        (void)select_trades(data.trades, {}, arena, stream);
    } catch (const std::overflow_error&) {
        return;
    }
    throw std::runtime_error("missed INT64_MIN * -1");
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    unsigned seed = 0;
    try {
        Stream stream;
        Arena arena(8 << 20);
        extremes(arena, stream);
        compare(trades_small(), {}, arena, stream);
        compare(trades_small(), {5, 5, 1}, arena, stream);
        for (auto size : {0, 1, 31, 32, 33, 127, 128, 129, 16385}) {
            Dataset data;
            auto& t = data.trades;
            t.trade_id.resize(size);
            t.symbol_id.resize(size);
            t.ts.assign(size, 100);
            t.price_ticks.assign(size, -10);
            t.qty.assign(size, 2);
            compare(data, {}, arena, stream);
            compare(data, {101, 110, 1}, arena, stream);
        }
        if (!quick) compare(join_skew(Distribution::Uniform), {}, arena, stream);
        for (; seed < (quick ? 4u : 1000u); ++seed) {
            std::mt19937 rng(seed);
            Dataset data;
            auto& t = data.trades;
            const auto n = rng() % 513;
            for (unsigned i = 0; i < n; ++i) {
                t.trade_id.push_back(i);
                t.symbol_id.push_back(0);
                t.ts.push_back(95 + rng() % 21);
                t.price_ticks.push_back(static_cast<int>(rng() % 2001) - 1000);
                t.qty.push_back(static_cast<int>(rng() % 101) - 50);
            }
            compare(data, {}, arena, stream);
        }
    } catch (const std::exception& e) {
        std::cerr << "device=0 query=selection stage=filter seed=" << seed
                  << " error=" << e.what() << '\n';
        return 1;
    }
}

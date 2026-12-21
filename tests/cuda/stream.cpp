#include "engine/fixtures.hpp"
#include "engine/gpu.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using namespace warpdb;
constexpr std::size_t budget = 8u << 20;

void compare(const Dataset& data, const TurnoverPlan& plan, const GpuOptions& options,
             bool expect_split = false) {
    const auto expected = execute(data, plan);
    const auto result = execute_streamed(data, plan, options);
    if (result.rows != expected.rows) throw std::runtime_error("ordered group mismatch");
    const auto& stats = result.stats;
    // A probe may be revisited for multiple build chunks. Logical selection
    // and group counts must still describe the original query before LIMIT.
    if (stats.selected != expected.stats.selected || stats.matches != expected.stats.matches ||
        stats.groups != expected.stats.groups) {
        throw std::runtime_error("streaming changed logical cardinalities");
    }
    if (stats.peak_bytes > stats.reserved_bytes || stats.reserved_bytes > options.budget_bytes) {
        throw std::runtime_error("streaming exceeded device budget");
    }
    if (expect_split && (stats.batches < 2 || !stats.peak_bytes)) {
        throw std::runtime_error("oversized input did not exercise multiple device batches");
    }
    if (!result.selected.empty() || !result.counts.empty() || !result.offsets.empty() ||
        !result.pairs.empty()) {
        throw std::runtime_error("streaming retained per-row diagnostics");
    }
}

template <typename Error>
void expect_error(auto run, const char* message) {
    try {
        run();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

Dataset hot_build() {
    // Repartitioning a single key cannot shrink its bucket. Portfolio 3
    // loses in each half but wins globally with 38,400 of 96,000 matches.
    constexpr std::size_t count = 96'000;
    Dataset data{{{1}, {7}, {100}, {1}, {1}}, {}};
    data.labels.symbol_id.assign(count, 7);
    for (std::size_t i = 0; i < count; ++i) {
        const int local = i < count / 2 ? 1 : 2;
        data.labels.portfolio_id.push_back(i % 5 < 2 ? 3 : local);
    }
    return data;
}

void hot_probe(const GpuOptions& options) {
    // The probe columns alone occupy more than 8 MiB. Repeated trade IDs
    // remain distinct rows, including at the tail of the last chunk.
    constexpr std::size_t count = 270'001;
    Dataset data{{}, {{0, 0}, {-1, -1}}};
    auto& trades = data.trades;
    trades.trade_id.assign(count, 1);
    trades.symbol_id.assign(count, 0);
    trades.ts.assign(count, 100);
    trades.price_ticks.assign(count, 5);
    trades.qty.assign(count, 1);
    trades.ts.front() = 99;
    trades.price_ticks.back() = -31;
    compare(data, {}, options, true);
}

void failures(GpuOptions options) {
    auto data = hot_build();
    // The exact total exceeds int64 even though every contribution fits.
    // Splitting must never turn this into a successful wrapped result.
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    data.labels.portfolio_id.assign(data.labels.size(), 7);
    data.trades.price_ticks[0] = maximum / static_cast<std::int64_t>(data.labels.size()) + 1;
    expect_error<std::overflow_error>([&] { return execute_streamed(data, {}, options); },
                                      "accepted overflowing group");
    auto small = trades_small();
    small.trades.price_ticks[0] = maximum;
    expect_error<std::overflow_error>([&] { return execute_streamed(small, {}, options); },
                                      "accepted overflowing projection");
    options.budget_bytes = 1;
    expect_error<std::length_error>([&] { return execute_streamed(trades_small(), {}, options); },
                                    "accepted a one-byte device budget");
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) {
        std::cerr << "usage: " << argv[0] << " [--quick]\n";
        return 1;
    }
    GpuOptions options{.mode = Mode::Tiles, .budget_bytes = budget};
    try {
        const auto small = trades_small();
        compare({}, {}, options);
        compare({small.trades, {}}, {}, options);
        compare({{}, small.labels}, {}, options);
        compare(small, {110, 110, 1}, options);
        compare(small, {}, options);
        const auto skew = hot_build();
        compare(skew, {100, 110, 1}, options, true);
        if (quick) return 0;

        hot_probe(options);
        failures(options);
        // The two runners-up tie across chunks. Only the smaller signed ID
        // may occupy the second slot after all partial groups are merged.
        for (auto mode : {Mode::Rows, Mode::Tiles, Mode::Graph, Mode::GridStride,
                          Mode::Persistent, Mode::Tasks}) {
            options.mode = mode;
            compare(skew, {100, 110, 2}, options, true);
        }
    } catch (const std::exception& error) {
        std::cerr << "device=0 query=turnover stage=stream mode=" << static_cast<int>(options.mode)
                  << " error=" << error.what() << '\n';
        return 1;
    }
}

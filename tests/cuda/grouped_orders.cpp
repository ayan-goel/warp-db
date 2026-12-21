#include "../../src/cuda/analytics/prepared.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace warpdb;
using Column = std::vector<std::int32_t>;

struct Input {
    Column segments, buyers, dates, priorities, ids, ships, prices, discounts;

    Customers customers() const { return {segments.size(), segments.data()}; }
    Orders orders() const { return {buyers.size(), buyers.data(), dates.data(), priorities.data()}; }
    LineItems lines() const {
        return {ids.size(), ids.data(), ships.data(), prices.data(), discounts.data(), nullptr};
    }
};

Input make(unsigned n, unsigned seed, bool ties = false) {
    std::mt19937 rng(seed);
    Input data{{1, 0, 255}, {}, {}, {}, {}, {}, {}, {}};
    for (unsigned i = 0; i < n; ++i) {
        data.buyers.push_back(ties ? 0 : static_cast<int>(rng() % 3));
        data.dates.push_back(ties ? 19940101 : 19950312 + static_cast<int>(rng() % 6));
        data.priorities.push_back(static_cast<int>(i));
    }
    // Reverse the input order so the grouped encoding must scatter keys
    // correctly across warp, block and transfer boundaries.
    for (unsigned i = 0; i < 4 * n; ++i) {
        data.ids.push_back(static_cast<int>(n - 1 - i % n));
        data.ships.push_back(ties ? 19950316 : 19950314 + static_cast<int>(rng() % 5));
        data.prices.push_back(ties ? 0 : static_cast<int>(rng() % 10'000'001));
        data.discounts.push_back(static_cast<int>(rng() % 16));
    }
    return data;
}

void compare(Input data) {
    // The original independent join validates all rows, aggregates by
    // atomic updates and applies a full block ranking to the dense domain.
    const auto expected = q3(data.customers(), data.orders(), data.lines());
    auto pinned = analytics::prepare_grouped_orders(data.customers(), data.orders(), data.lines(), false);
    auto resident = analytics::prepare_grouped_orders(data.customers(), data.orders(), data.lines(), true);
    data = {};
    for (auto* plan : {pinned.get(), resident.get()}) {
        std::array<Revenue, 10> rows{};
        if (execute_prepared(plan, rows.data(), 0) >= 0) throw std::runtime_error("short output");
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto count = plan->execute(rows.data(), sizeof(rows));
            if (count != static_cast<int>(expected.size()) ||
                !std::equal(expected.begin(), expected.end(), rows.begin())) {
                throw std::runtime_error("incorrect grouped Q3 result");
            }
        }
    }
}

void reject(const Input& data) {
    try {
        analytics::prepare_grouped_orders(data.customers(), data.orders(), data.lines(), false);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid grouped input accepted");
}

void boundaries() {
    Input data{{1}, {0, 0}, {19900101, 19950314}, {-1, 8}, {}, {}, {}, {}};
    compare(data);
    data.ids.assign(255, 1);
    data.ships.assign(255, 19991231);
    data.prices.assign(255, 10'000'000);
    data.discounts.assign(255, 15);
    data.ships[0] = 19920101;
    compare(data);
    data.ships[0] = 20000101;
    reject(data);
    data.ships[0] = 19911231;
    reject(data);
    data.ships[0] = 19950315;
    data.discounts[0] = 16;
    reject(data);
    data.discounts[0] = 10;
    data.ids[0] = 2;
    reject(data);
    data.ids[0] = 1;
    data.ids.push_back(1);
    data.ships.push_back(19950316);
    data.prices.push_back(10);
    data.discounts.push_back(5);
    reject(data);
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) return 1;
    unsigned seed = 0;
    try {
        boundaries();
        compare(make(quick ? 257 : 65537, 0, true));
        if (!quick) compare(make(65537, 17));
        for (; seed < (quick ? 3u : 1000u); ++seed) {
            auto input = make(1 + (seed * 73) % 1024, seed);
            // Perturb one ID per warp to exercise variable prefix offsets.
            for (std::size_t i = 1; i < input.ids.size(); i += 32) input.ids[i] = input.ids[i - 1];
            compare(std::move(input));
        }
    } catch (const std::exception& error) {
        std::cerr << "grouped Q3 seed=" << seed << " failed: " << error.what() << '\n';
        return 1;
    }
}

#include "../../src/cuda/analytics/prepared.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace warpdb;
using Column = std::vector<std::int32_t>;

struct Data {
    Column segments, customers, dates, priorities;
    Column orders, shipped, price, discount, quantity;

    Customers buyers() const { return {segments.size(), segments.data()}; }
    Orders purchases() const {
        return {customers.size(), customers.data(), dates.data(), priorities.data()};
    }
    LineItems items() const {
        return {orders.size(), orders.data(), shipped.data(), price.data(), discount.data(),
                quantity.data()};
    }
};

void require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

void compare(const Data& data) {
    std::int64_t sum = 0;
    std::map<int, std::int64_t> groups;
    // Use a sparse, ordered map and a complete host sort so neither the GPU
    // sentinel encoding nor its hierarchical truncation can hide errors.
    for (std::size_t i = 0; i < data.orders.size(); ++i) {
        const auto date = data.shipped[i];
        const auto pct = data.discount[i];
        const std::int64_t price = data.price[i];
        if (date >= 19940101 && date < 19950101 && pct >= 5 && pct <= 7 && data.quantity[i] < 24) {
            sum += price * pct;
        }
        const auto id = static_cast<std::size_t>(data.orders[i]);
        const auto buyer = static_cast<std::size_t>(data.customers[id]);
        if (date > 19950315 && data.dates[id] < 19950315 && data.segments[buyer] == 1) {
            groups[data.orders[i]] += price * (100 - pct);
        }
    }
    std::vector<Revenue> expected;
    for (auto [order, revenue] : groups) {
        const auto i = static_cast<std::size_t>(order);
        expected.push_back({order, data.dates[i], data.priorities[i], revenue});
    }
    std::sort(expected.begin(), expected.end(), [](const Revenue& a, const Revenue& b) {
        if (a.revenue != b.revenue) return a.revenue > b.revenue;
        return std::pair(a.order_date, a.order_id) < std::pair(b.order_date, b.order_id);
    });
    if (expected.size() > 10) expected.resize(10);
    require(q6(data.items()) == sum, "wrong Q6 revenue");
    if (!data.orders.empty()) {
        auto scan = analytics::prepare_compact(data.items());
        std::int64_t result{};
        require(scan->execute(&result, sizeof(result)) == 1 && result == sum, "wrong compact revenue");
    }
    require(q3(data.buyers(), data.purchases(), data.items()) == expected, "wrong Q3 rows");
}

void boundaries() {
    Data data{{1, 0}, {0, 0, 0, 1}, {19950314, 19950315, 19940101, 19950314}, {4, 3, 2, 1},
              {0, 0, 1, 0, 0, 0, 1, 2, 3, 0}, {19940101, 19941231, 19950101, 19940101,
               19950315, 19950316, 19950316, 19950316, 19950316, 19950316},
              {100, 200, 300, 400, 500, 600, 700, 800, 900, 1000},
              {5, 7, 6, 6, 0, 0, 10, 100, 4, 10}, {23, 1, 1, 24, 1, 1, 1, 1, 1, 1}};
    compare(data);
    std::int64_t scalar = 0;
    std::array<Revenue, 10> rows{};
    require(warpdb_q6(data.items(), &scalar) == 1 && scalar == 1900, "Q6 C ABI");
    require(warpdb_q3(data.buyers(), data.purchases(), data.items(), rows.data()) == 2 &&
            rows[0] == Revenue{0, 19950314, 4, 150000} && rows[1] == Revenue{2, 19940101, 2, 0},
            "Q3 C ABI");
    data.discount[0] = 101;
    require(warpdb_q6(data.items(), &scalar) == -1 && scalar == 1900 && *warpdb_error(),
            "invalid discount changed scalar");
    data.discount[0] = 5;
    data.price[0] = 10'000'001;
    require(warpdb_q6(data.items(), &scalar) == -1, "unbounded price");
    data.price[0] = 100;
    data.quantity[0] = -1;
    require(warpdb_q6(data.items(), &scalar) == -1, "negative quantity");
    data.quantity[0] = 23;
    for (auto* key : {&data.customers[0], &data.orders[0]}) {
        *key = -1;
        require(warpdb_q3(data.buyers(), data.purchases(), data.items(), rows.data()) == -1,
                "invalid foreign key");
        *key = 0;
    }
    auto lines = data.items();
    lines.ship_date = nullptr;
    require(warpdb_q6(lines, &scalar) == -1, "missing column");
    lines.size = std::numeric_limits<std::uint64_t>::max();
    require(warpdb_q6(lines, &scalar) == -1, "unbounded row count");
    require(warpdb_q6({}, nullptr) == -1, "null output");
    require(warpdb_q6({}, &scalar) == 1 && !scalar && !*warpdb_error(), "stale error");
}

Data generate(unsigned seed, unsigned n, bool ties) {
    // Named seeds reproduce each test independently of the previous sizes.
    std::mt19937 rng(seed);
    Data data;
    data.segments = {1, 1, 1, 0};
    for (unsigned i = 0; i < n; ++i) {
        data.customers.push_back(ties ? 0 : static_cast<int>(rng() % 4));
        data.dates.push_back(ties ? 19950314 : 19950312 + static_cast<int>(rng() % 5));
        data.priorities.push_back(static_cast<int>(i % 3));
        data.orders.push_back(static_cast<int>(ties ? i : rng() % n));
        data.shipped.push_back(ties || rng() % 2 ? 19950316 : 19940501);
        data.price.push_back(ties ? 250 : static_cast<int>(rng() % 10000001));
        data.discount.push_back(ties ? 0 : static_cast<int>(rng() % 12));
        data.quantity.push_back(static_cast<int>(rng() % 32));
    }
    return data;
}

void wide_sums() {
    // Force both reductions past 32 bits, including many writers to one order.
    auto data = generate(0, 257, true);
    data.price.assign(257, 10'000'000);
    data.orders.assign(257, 0);
    compare(data);
    data.shipped.assign(257, 19940101);
    data.discount.assign(257, 7);
    data.quantity.assign(257, 1);
    compare(data);
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) return 1;
    unsigned seed = 0;
    try {
        compare({});
        boundaries();
        wide_sums();
        compare(generate(0, quick ? 257 : 65537, true));
        for (unsigned n : {1u, 31u, 32u, 33u, 255u, 256u, 257u}) compare(generate(42, n, false));
        for (; seed < (quick ? 2u : 1000u); ++seed) {
            compare(generate(seed, (seed * 73) % 1025, false));
        }
    } catch (const std::exception& error) {
        std::cerr << "query=analytics seed=" << seed << " error=" << error.what() << '\n';
        return 1;
    }
}

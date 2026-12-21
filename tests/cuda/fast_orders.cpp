#include "../../src/cuda/analytics/prepared.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace {
using namespace warpdb;
using Column = std::vector<std::int32_t>;

struct Input {
    Column segment, buyer, date, priority, order, ship, price, discount;

    analytics::Plan prepare(bool resident) const {
        return analytics::prepare_fast_orders(
            {segment.size(), segment.data()},
            {buyer.size(), buyer.data(), date.data(), priority.data()},
            {order.size(), order.data(), ship.data(), price.data(), discount.data(), nullptr}, resident);
    }
};

Input generate(unsigned seed, unsigned buyers, unsigned orders, unsigned lines) {
    std::mt19937 rng(seed);
    Input data;
    auto draw = [&](unsigned n) { return static_cast<int>(rng() % n); };
    for (unsigned i = 0; i < buyers; ++i) data.segment.push_back(draw(3));
    for (unsigned i = 0; i < orders; ++i) {
        data.buyer.push_back(draw(buyers));
        data.date.push_back(19950312 + draw(6));
        data.priority.push_back(draw(19) - 9);
    }
    for (unsigned i = 0; i < lines; ++i) {
        data.order.push_back(draw(orders));
        data.ship.push_back(19950314 + draw(4));
        data.price.push_back(draw(10'000'001));
        data.discount.push_back(draw(101));
    }
    return data;
}

std::vector<Revenue> reference(const Input& data) {
    // Independent signed aggregation and a full sort avoid sharing either
    // the zero marker or the GPU's candidate compaction with the oracle.
    std::vector<std::int64_t> sums(data.buyer.size(), -1);
    for (std::size_t i = 0; i < data.order.size(); ++i) {
        const auto id = static_cast<std::size_t>(data.order[i]);
        const auto buyer = static_cast<std::size_t>(data.buyer[id]);
        if (data.segment[buyer] != 1 || data.date[id] >= 19950315 || data.ship[i] <= 19950315) continue;
        if (sums[id] < 0) sums[id] = 0;
        sums[id] += std::int64_t{data.price[i]} * (100 - data.discount[i]);
    }
    std::vector<Revenue> rows;
    for (std::size_t i = 0; i < sums.size(); ++i) {
        if (sums[i] >= 0) rows.push_back({static_cast<int>(i), data.date[i], data.priority[i], sums[i]});
    }
    std::sort(rows.begin(), rows.end(), [](const Revenue& x, const Revenue& y) {
        return std::tuple{-x.revenue, x.order_date, x.order_id} <
               std::tuple{-y.revenue, y.order_date, y.order_id};
    });
    if (rows.size() > 10) rows.resize(10);
    return rows;
}

void check(Input data) {
    const auto expected = reference(data);
    auto pinned = data.prepare(false);
    auto resident = data.prepare(true);
    data = {};
    for (auto* query : {pinned.get(), resident.get()}) {
        std::array<Revenue, 10> rows{};
        if (execute_prepared(query, rows.data(), sizeof(Revenue)) >= 0) {
            throw std::runtime_error("short output accepted");
        }
        for (int i = 0; i < 2; ++i) {
            const int n = query->execute(rows.data(), sizeof(rows));
            if (n != static_cast<int>(expected.size()) || !std::equal(expected.begin(), expected.end(), rows.begin())) {
                throw std::runtime_error("fast Q3 differs from scalar oracle");
            }
        }
    }
}

void reject(Input data) {
    try {
        data.prepare(false);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("unsafe fast Q3 input accepted");
}

void limits() {
    Input data{{1}, {0}, {19900101}, {-4}, {0}, {20051231}, {10'000'000}, {0}};
    check(data);
    for (auto* field : {&data.segment, &data.buyer, &data.order, &data.price, &data.discount}) {
        const int value = field->front();
        field->front() = -1;
        reject(data);
        field->front() = value;
    }
    data.ship[0] = 20060101;
    reject(data);
    data.ship[0] = 19950315;
    data.segment[0] = 256;
    reject(data);
    data.segment[0] = 1;
    data.discount[0] = 101;
    reject(data);
}

void ties(unsigned n) {
    auto data = generate(10, 1, n, n);
    data.segment[0] = 1;
    for (unsigned i = 0; i < n; ++i) {
        data.order[i] = static_cast<int>(i);
        data.date[i] = i % 2 ? 19910105 : 19950314;
        data.ship[i] = 19950316;
        data.discount[i] = 100;
    }
    check(std::move(data));
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) return 1;
    unsigned seed = 0;
    try {
        limits();
        ties(quick ? 257 : 65537);
        check({{1}, {0, 0}, {19940312, 19940301}, {2, 1}, {0, 0, 0, 1},
               {19950316, 19950317, 19950318, 19950320}, {0, 12, 23, 0}, {5, 0, 2, 100}});
        if (!quick) check(generate(19, 33, 8192, 262145));
        for (; seed < (quick ? 2u : 1000u); ++seed) {
            check(generate(seed, 1 + seed % 31, 1 + seed % 417, (seed * 53) % 1543));
        }
    } catch (const std::exception& e) {
        std::cerr << "fast Q3 seed=" << seed << " failed: " << e.what() << '\n';
        return 1;
    }
}

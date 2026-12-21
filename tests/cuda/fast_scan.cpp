#include "../../src/cuda/analytics/prepared.hpp"

#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace warpdb;

struct Lines {
    std::vector<int> dates, prices, discounts, quantities;

    LineItems view() const {
        return {dates.size(), nullptr, dates.data(), prices.data(), discounts.data(), quantities.data()};
    }

    std::int64_t reference() const {
        // Read the source columns directly so a packing mistake cannot
        // reproduce itself in the expected answer.
        std::int64_t sum = 0;
        for (std::size_t i = 0; i < dates.size(); ++i) {
            if (dates[i] >= 19940101 && dates[i] < 19950101 &&
                discounts[i] >= 5 && discounts[i] <= 7 && quantities[i] < 24) {
                sum += static_cast<std::int64_t>(prices[i]) * discounts[i];
            }
        }
        return sum;
    }
};

void check(Lines lines, bool resident, int repeats = 1) {
    const auto expected = lines.reference();
    auto plan = analytics::prepare_fast_scan(lines.view(), resident);
    // Only the private snapshot may supply data to subsequent calls.
    lines = {};
    std::int64_t result = -1;
    for (int i = 0; i < repeats; ++i) {
        if (plan->execute(&result, sizeof(result)) != 1 || result != expected) {
            throw std::runtime_error("wrong fast scan sum");
        }
    }
}

void boundaries(bool resident) {
    Lines data{{19931231, 19940101, 19941231, 19950101, 19940501, 19940501, 19940501, 19920101, 20021231},
               {100, 262143, 4600000, 100, 100, 100, 240, 0, 63},
               {6, 5, 7, 6, 4, 8, 6, 0, 15}, {1, 1, 23, 1, 1, 1, 24, 1, 63}};
    check(data, resident, 3);
    auto plan = analytics::prepare_fast_scan(data.view(), resident);
    std::int64_t out = 0;
    if (execute_prepared(plan.get(), &out, sizeof(out) - 1) >= 0) {
        throw std::runtime_error("accepted short output");
    }
    auto reject = [resident](Lines invalid) {
        try {
            auto unused = analytics::prepare_fast_scan(invalid.view(), resident);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("accepted invalid fast scan line");
    };
    reject({});
    reject({{19940101}, {123}, {6}, {2}});
    reject({{19940101}, {262144}, {6}, {1}});
    reject({{19940101}, {10000050}, {6}, {50}});
    reject({{19940101}, {-1}, {6}, {1}});
    for (int date : {19911231, 19940031, 19940132, 19941301, 20030101}) {
        reject({{date}, {1}, {6}, {1}});
    }
    for (int qty : {-1, 0, 64}) reject({{19940101}, {0}, {6}, {qty}});
    for (int pct : {-1, 16}) reject({{19940101}, {1}, {pct}, {1}});
}

Lines generate(unsigned seed, unsigned n) {
    std::mt19937 rng(seed);
    Lines lines;
    for (unsigned i = 0; i < n; ++i) {
        const int qty = 1 + static_cast<int>(rng() % 50);
        const int year = 1992 + static_cast<int>(rng() % 7);
        lines.dates.push_back(year * 10000 + 100 + static_cast<int>(rng() % 28) + 1);
        lines.prices.push_back(qty * static_cast<int>(rng() % 200001));
        lines.discounts.push_back(static_cast<int>(rng() % 11));
        lines.quantities.push_back(qty);
    }
    return lines;
}

Lines wide(unsigned n) {
    return {std::vector<int>(n, 19941231), std::vector<int>(n, 4600000),
            std::vector<int>(n, 7), std::vector<int>(n, 23)};
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) return 1;
    unsigned seed = 0;
    try {
        for (bool resident : {false, true}) {
            boundaries(resident);
            check(wide(257), resident);
        }
        // Span both streams and reuse the first slot with a one-row tail.
        check(wide((1u << 20) + 1), false, quick ? 1 : 3);
        if (!quick) {
            check(generate(42, (1u << 21) - 1), false, 3);
            check(generate(42, (1u << 21) - 1), true, 3);
        }
        for (; seed < (quick ? 2u : 1000u); ++seed) {
            check(generate(seed, 1 + ((seed * 73) % 1025)), seed % 2 != 0);
        }
    } catch (const std::exception& error) {
        std::cerr << "fast scan seed=" << seed << " error=" << error.what() << '\n';
        return 1;
    }
}

#include "engine/market_once.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

using I32 = std::int32_t;
using I64 = std::int64_t;
using U64 = std::uint64_t;

extern "C" int warpdb_market_bulk(U64, const I32*, const I64*, const I64*, const I32*, U64*) noexcept;

namespace {
constexpr I64 noon = 43'200'000;

struct Trades {
    std::vector<I32> id, qty;
    std::vector<I64> ms, price;

    void append(I32 pair, I64 time, I64 value, I32 size) {
        id.push_back(pair);
        ms.push_back(time);
        price.push_back(value);
        qty.push_back(size);
    }

    void check(bool valid = true) const {
        std::array<U64, 25> actual{}, expected{};
        actual.fill(1234);
        expected = actual;
        if (valid) {
            std::fill_n(expected.begin(), 24, 0);
            for (std::size_t i = 0; i < id.size(); ++i) {
                if (ms[i] < noon) continue;
                const auto pair = static_cast<unsigned>(id[i]);
                expected[pair] += static_cast<U64>(price[i]) * static_cast<unsigned>(qty[i]);
                ++expected[pair + 12];
            }
        }
        for (auto run : {warpdb_market_gpu, warpdb_market_bulk}) {
            actual.fill(1234);
            const int rc = run(id.size(), id.data(), ms.data(), price.data(), qty.data(), actual.data());
            // Failure must leave even the first output untouched. The guard
            // after the counts also catches writes beyond the ABI's 24 slots.
            if (rc != (valid ? 12 : -1) || actual != expected)
                throw std::runtime_error("incorrect one-off GPU result");
        }
    }
};

void boundaries() {
    Trades rows;
    rows.check(false);
    rows.append(0, noon - 1, 1, 1);
    rows.check();
    rows.append(11, noon, 0, 0);
    rows.append(10, 2 * noon - 1, 1, 1024);
    rows.check();
    rows.ms[0] = 2 * noon;
    rows.check(false);
    rows.ms[0] = -1;
    rows.check(false);
    rows.ms[0] = 0;
    rows.price[0] = 1ll << 30;
    rows.check(false);
    rows.price[0] = 1;
    rows.id[2] = 12;
    rows.check(false);
    rows.id[2] = 0;
    rows.qty[2] = -1;
    rows.check(false);
}

void overflow() {
    Trades rows;
    for (unsigned i = 0; i < 4; ++i) rows.append(7, noon, (1ll << 30) - 1, INT32_MAX);
    rows.check();
    rows.append(7, noon, (1ll << 30) - 1, INT32_MAX);
    rows.check(false);
    // Include a warp-local overflow and force the mixed-order path to
    // reject an overflowing sum even when writes target many other keys.
    for (int i = 0; i < 300; ++i) rows.append(7, noon, 0, 0);
    rows.check(false);
    for (unsigned i = 6; i < 305; ++i) rows.id[i] = static_cast<int>(i % 12);
    rows.check(false);
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    boundaries();
    overflow();
    for (unsigned seed = 0; seed < (quick ? 3u : 1000u); ++seed) {
        std::mt19937 rng(seed);
        Trades rows;
        const auto n = 777 + rng() % 4096;
        for (unsigned i = 0; i < n; ++i) {
            const auto id = seed % 2 ? rng() % 12 : i * 12 / n;
            const I64 ts = seed % 2 ? rng() % (2 * noon) : noon - (i % 257 < 128);
            rows.append(static_cast<I32>(id), ts, rng() % 8000000, static_cast<I32>(rng() % 2000000));
        }
        rows.check();
    }
    if (!quick) {
        Trades large;
        for (unsigned i = 0; i < 3 * (1u << 20) + 1; ++i)
            large.append(11, noon, 3, 7);
        large.check();
    }
}

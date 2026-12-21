#include "engine/market_once.hpp"

#include <array>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Word = std::uint64_t;
using Result = std::array<Word, 24>;

struct Rows {
    std::vector<std::int32_t> ids, quantities;
    std::vector<std::int64_t> times, prices;

    explicit Rows(unsigned n) : ids(n, 11), quantities(n, 1), times(n, 43200000), prices(n, 1) {}

    void check(bool invalid = false) const {
        Result expected{};
        if (!invalid) {
            for (unsigned i = 0; i < ids.size(); ++i) {
                if (times[i] < 43200000) continue;
                const auto id = static_cast<unsigned>(ids[i]);
                expected[id] += static_cast<Word>(prices[i] * quantities[i]);
                ++expected[id + 12];
            }
        } else {
            // A late failure in another shard must leave every slot untouched.
            expected.fill(UINT64_MAX);
        }
        for (unsigned workers : {1u, 4u}) {
            Result out;
            out.fill(UINT64_MAX);
            const int code = warpdb_market_cpu(ids.size(), ids.data(), times.data(), prices.data(),
                                                quantities.data(), out.data(), workers);
            if (code != (invalid ? -1 : 12) || out != expected)
                throw std::runtime_error("incorrect one-shot market output");
        }
    }
};

void boundaries() {
    Rows rows(1024);
    rows.times[0] = 0;
    rows.times[1] = 43199999;
    rows.times[2] = 86399999;
    rows.quantities[3] = 0;
    rows.quantities[10] = (1 << 25) - 1;
    rows.prices[10] = (1 << 30) - 1;
    rows.quantities[323] = 1 << 25;
    rows.ids[750] = 0;
    rows.check();
    for (int error = 0; error < 7; ++error) {
        Rows broken(1025);
        broken.times[1019] = 0;
        if (error == 0) broken.ids[1019] = -1;
        if (error == 1) broken.ids[1019] = 12;
        if (error == 2) broken.quantities[1019] = -1;
        if (error == 3) broken.times[1019] = 86400000;
        if (error == 4) broken.times[1019] = -1;
        if (error == 5) broken.prices[1019] = -1;
        if (error == 6) broken.prices.back() = 1 << 30;
        broken.check(true);
    }
}

void overflow() {
    // Distribute INT64_MAX across shards. The final +1 exceeds the limit
    // only after merging, even though each individual price and size fits.
    Rows rows(1024);
    rows.quantities.assign(1024, 0);
    for (unsigned i = 0; i < 16; ++i) {
        rows.prices[i * 64] = 1 << 29;
        rows.quantities[i * 64] = 1 << 30;
    }
    --rows.prices[0];
    rows.quantities[1] = (1 << 30) - 1;
    rows.check();
    rows.quantities.back() = 1;
    rows.check(true);
}
} // namespace

int main() {
    boundaries();
    overflow();
    std::int32_t key = 0;
    std::int64_t time = 0;
    Result out{};
    if (warpdb_market_cpu(0, &key, &time, &time, &key, out.data(), 1) != -1 ||
        warpdb_market_cpu(UINT64_MAX, &key, &time, &time, &key, out.data(), 4) != -1 ||
        warpdb_market_cpu(1, &key, &time, &time, &key, out.data(), 5) != -1 ||
        warpdb_market_cpu(1, &key, nullptr, &time, &key, out.data(), 1) != -1 ||
        warpdb_market_cpu(1, &key, &time, &time, &key, nullptr, 4) != -1) return 1;

    for (unsigned seed = 0; seed < 1000; ++seed) {
        std::mt19937 rng(seed);
        Rows rows(1 + static_cast<unsigned>(rng() % 3000));
        for (unsigned i = 0; i < rows.ids.size(); ++i) {
            rows.ids[i] = static_cast<int>((seed % 2 ? rng() : i / 720) % 12);
            rows.times[i] = static_cast<int>(rng() % 86400000);
            rows.prices[i] = static_cast<int>(rng() % (1 << 30));
            rows.quantities[i] = static_cast<int>(rng() % 100000);
        }
        rows.check();
    }
}

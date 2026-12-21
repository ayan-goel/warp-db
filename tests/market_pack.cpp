#include "../src/cuda/analytics/market_pack.hpp"
#include "../src/cuda/analytics/host_rank.hpp"

#include <array>
#include <random>
#include <string_view>

namespace {
using namespace warpdb;
using namespace analytics::window;
using Row = std::array<unsigned, 4>;

Tape sample(unsigned seed, bool inactive = false) {
    Dataset data;
    auto& [t, l] = data;
    std::mt19937 rng(seed);
    for (int id = 0; id < 3; ++id) {
        l.symbol_id.push_back(id);
        l.portfolio_id.push_back(id);
    }
    for (unsigned i = 0; i < 750; ++i) {
        t.trade_id.push_back(i);
        t.symbol_id.push_back(i < 400 ? 0 : static_cast<int>(rng() % 3));
        t.ts.push_back(inactive ? 0 : (i < 400 ? 43200000 : rng() % 86400000));
        t.price_ticks.push_back(i < 400 ? 4000001 : 8000000 + rng() % 16);
        // Both word formats end on partial segments. A full wide segment
        // intentionally exceeds the 32-bit warp-reduction range.
        t.qty.push_back(i < 193 ? 1023 : i < 258 ? INT32_MAX : static_cast<int>(rng() % 2048));
    }
    t.ts.back() = inactive ? 43199999 : 86399999;
    t.qty.back() = 1024;
    t.price_ticks.back() = wide_flag - 1;
    return Tape(std::move(data), 3, 3);
}

Tape ordered(unsigned seed) {
    auto data = sample(seed).data();
    auto& t = data.trades;
    for (unsigned i = 0; i < t.size(); ++i) {
        t.symbol_id[i] = static_cast<int>(i / 250);
        t.ts[i] = i % 250 < 10 ? 0 : 43200000;
        t.price_ticks[i] = static_cast<int>(100000 + (i % 7) * 100);
        t.qty[i] = static_cast<int>((i * (seed + 1)) % 1300);
    }
    return Tape(std::move(data), 3, 3);
}

void check(const Tape& tape) {
    const auto& t = tape.data().trades;
    auto image = encode_market(tape);
    std::vector<Row> actual, expected;
    std::array<std::uint64_t, 6> sums{};
    for (unsigned i = 0; i < t.size(); ++i) {
        const auto id = static_cast<unsigned>(t.symbol_id[i]);
        expected.push_back({id, static_cast<unsigned>(t.ts[i]), static_cast<unsigned>(t.price_ticks[i]),
                            static_cast<unsigned>(t.qty[i])});
        if (t.ts[i] >= 43200000) {
            sums[id] += static_cast<std::uint64_t>(t.qty[i] * t.price_ticks[i]);
            ++sums[3 + id];
        }
    }
    for (unsigned b = 0; b < 2; ++b) {
        const auto& half = image.image.buckets[b];
        unsigned next = 0;
        for (auto seg : half.segments) {
            const unsigned slots = (seg.base & wide_flag) ? 2 : 6;
            for (unsigned i = 0; i < seg.rows; ++i) {
                auto word = half.words.at(seg.first + i / slots);
                unsigned qty = static_cast<unsigned>(word >> ((i % slots) * (slots == 2 ? 32 : 10)));
                unsigned ms;
                std::memcpy(&ms, &image.ticks[b].at(next), sizeof(ms));
                next += sizeof(ms);
                if (ms / 43200000 != b) throw std::runtime_error("wrong half day");
                actual.push_back({seg.symbol, ms, seg.base & 0x3fffffffu, slots == 2 ? qty : qty & 1023u});
            }
        }
    }
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    if (actual != expected) throw std::runtime_error("market round trip");
#ifdef MARKET_GPU
    for (bool resident : {false, true}) {
        auto plan = analytics::prepare_market_rank(tape, resident);
        for (int replay = 0; replay < 2; ++replay) {
            std::array<std::uint64_t, 6> out{};
            if (plan->execute(out.data(), sizeof(out)) != 3 || sums != out)
                throw std::runtime_error("market rank mismatch");
        }
    }
#endif
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    check(sample(0, true));
    for (unsigned seed : {1u, 2u, 7u, 19u}) {
        const auto input = ordered(seed);
        PriceImage output;
        if (!market::try_histogram(input, output)) return 1;
        check(input);
    }
    // A sparse final price or an inversion must discard the fast path
    // before it can append even the first pair to the fallback image.
    for (bool sparse : {false, true}) {
        auto data = ordered(7).data();
        if (sparse) data.trades.price_ticks.back() = wide_flag - 1;
        else data.trades.symbol_id.back() = 0;
        const Tape input(std::move(data), 3, 3);
        PriceImage output;
        if (market::try_histogram(input, output) || !output.image.buckets[0].words.empty()) return 1;
        check(input);
    }
    for (unsigned i = 0; i < (quick ? 3u : 1000u); ++i) check(sample(i));
    for (unsigned which = 0; which < 3; ++which) {
        auto data = sample(1).data();
        if (which == 0) data.trades.ts[0] = 86400000;
        if (which == 1) data.trades.price_ticks[0] = wide_flag;
        if (which == 2) data.labels.portfolio_id[0] = 1;
        try {
            encode_market(Tape(std::move(data), 3, 3));
            return 1;
        } catch (const std::invalid_argument&) {}
    }
}

#include "../../src/cuda/analytics/host_rank.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace warpdb;
using Word = std::uint64_t;
constexpr Word guard = 0xabc0123456789defull;

std::vector<Word> reference(const Tape& tape) {
    const auto& [t, l] = tape.data();
    const auto groups = tape.portfolios();
    std::vector<Word> result(2 * groups);
    // Expand the original rows against every physical label. This avoids
    // the device's regrouping by price without scanning unrelated labels.
    const auto fanout = l.size() / tape.symbols();
    for (unsigned i = 0; i < t.size(); ++i) {
        if (t.ts[i] < 100 || t.ts[i] >= 110) continue;
        const auto first = static_cast<unsigned>(t.symbol_id[i]) * fanout;
        for (auto j = first; j < first + fanout; ++j) {
            const auto id = static_cast<unsigned>(l.portfolio_id[j]);
            result[id] += static_cast<Word>(t.price_ticks[i] * t.qty[i]);
            ++result[groups + id];
        }
    }
    return result;
}

std::array<std::size_t, 2> sizes(const Tape& tape) {
    const auto& [t, l] = tape.data();
    struct Bin {
        unsigned count{};
        std::array<unsigned, 128> prices{};
    };
    // A seven-bit span makes low price bits unique within one run, even
    // when the price interval crosses a multiple of 128.
    std::vector<std::array<Bin, 4>> bins(tape.symbols());
    for (unsigned i = 0; i < t.size(); ++i) {
        auto& bin = bins[static_cast<unsigned>(t.symbol_id[i])][static_cast<unsigned>(t.ts[i] - 90) / 10];
        ++bin.count;
        ++bin.prices[static_cast<unsigned>(t.price_ticks[i]) % 128];
    }
    std::size_t full = 2 * l.size(), selected = full;
    for (unsigned bucket = 0; bucket < 4; ++bucket) {
        std::size_t bytes = 0, hot = 0;
        for (const auto& symbol : bins) {
            const auto& bin = symbol[bucket];
            if (bin.count < 4096) {
                bytes += 8 * ((bin.count + 2) / 3) + 16 * ((bin.count + 767) / 768);
            } else {
                hot += bin.count;
                for (const unsigned n : bin.prices)
                    bytes += 8 * ((n + 5) / 6) + 16 * ((n + 191) / 192);
            }
        }
        // Timestamp nibbles share one sidecar per bucket. Even the active
        // bucket leaves its sidecar behind when uploading the query input.
        full += bytes + (hot + 1) / 2;
        if (bucket == 1) selected += bytes;
    }
    return {full, selected};
}

void check(const Tape& tape, unsigned mode) {
    std::array<std::size_t, 2> lengths{};
    auto plan = analytics::prepare_price_rank(tape, mode & 1u, mode & 2u, lengths.data());
    if (sizes(tape) != lengths) throw std::runtime_error("wrong price layout sizes");
    auto expected = reference(tape);
    const auto bytes = expected.size() * sizeof(Word);
    expected.push_back(guard);
    std::vector<Word> out(expected.size(), guard);
    for (int n = 0; n < 2; ++n) {
        std::fill(out.begin(), out.end(), guard);
        const int groups = plan->execute(out.data(), bytes);
        if (groups != static_cast<int>(tape.portfolios()) || expected != out)
            throw std::runtime_error("wrong price rank totals or count");
    }
}

Tape boundaries(bool active) {
    Dataset data;
    auto& [t, l] = data;
    int symbol = 0;
    for (int rows : {1, 767, 768, 769, 4095, 4096, 4097, 4223, 4224, 4225, 24601}) {
        for (int i = 0; i < rows; ++i) {
            t.trade_id.push_back(i);
            t.symbol_id.push_back(symbol);
            t.ts.push_back((active ? 100 : 110) + i % 10);
            // The final hot symbol covers 128 prices. Single-price runs
            // straddle the 192-row and six-quantity packing boundaries.
            t.price_ticks.push_back(rows == 24601 ? 1048448 + i % 128 : 1048575);
            t.qty.push_back(rows == 4096 || i % 7 == 0 ? 0 : 1023);
        }
        for (int group : {256, symbol, 256, 0}) {
            l.symbol_id.push_back(symbol);
            l.portfolio_id.push_back(group);
        }
        ++symbol;
    }
    return Tape(std::move(data), static_cast<unsigned>(symbol), 257);
}

Tape sample(unsigned seed) {
    Dataset data;
    auto& [t, l] = data;
    std::mt19937 rng(seed);
    const auto fanout = 1 + rng() % 7;
    for (int id = 0; id < 4; ++id) {
        for (unsigned j = 0; j < fanout; ++j) {
            l.symbol_id.push_back(id);
            l.portfolio_id.push_back(static_cast<int>(rng() % 19));
        }
    }
    const auto span = 1 + rng() % 128;
    const auto rows = 5800 + rng() % 3000;
    for (unsigned i = 0; i < rows; ++i) {
        const int id = i % 5 == 0 ? static_cast<int>(rng() % 4) : 0;
        const int ts = i % 7 == 0 ? 90 + static_cast<int>(rng() % 40) : 100 + static_cast<int>(rng() % 10);
        t.trade_id.push_back(i);
        t.symbol_id.push_back(id);
        t.ts.push_back(ts);
        t.price_ticks.push_back(10003 * (ts / 10) + static_cast<int>(rng() % span));
        t.qty.push_back(static_cast<int>(rng() % 1024));
    }
    return Tape(std::move(data), 4, 19);
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc > 1 && !quick) return 1;
    unsigned seed = 0;
    try {
        const auto mixed = boundaries(true);
        const auto excluded = boundaries(false);
        for (unsigned mode = 0; mode < 4; ++mode) {
            check(mixed, mode);
            check(excluded, mode);
        }
        for (; seed < (quick ? 4u : 1000u); ++seed) check(sample(seed), seed % 4);
    } catch (const std::exception& e) {
        std::cerr << "price rank seed=" << seed << " " << e.what() << '\n';
        return 1;
    }
}

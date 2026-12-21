#include "../src/cuda/analytics/window_pack.hpp"

#include <limits>
#include <random>
#include <tuple>
#include <utility>

namespace {
using namespace warpdb;
using analytics::window::encode;

void require(bool ok) {
    if (!ok) throw std::runtime_error("window snapshot mismatch");
}

Dataset fixture(int symbols) {
    Dataset d;
    for (int i = 0; i < symbols; ++i) {
        d.labels.symbol_id.insert(d.labels.symbol_id.end(), {i, i, i});
        d.labels.portfolio_id.insert(d.labels.portfolio_id.end(), {65535, i, i});
    }
    return d;
}

void add(Dataset& d, int symbol, std::int64_t ts, std::int64_t price, int qty) {
    auto& t = d.trades;
    t.trade_id.push_back(static_cast<std::int64_t>(t.size()));
    t.symbol_id.push_back(symbol);
    t.ts.push_back(ts);
    t.price_ticks.push_back(price);
    t.qty.push_back(qty);
}

void compare(const Tape& tape) {
    const auto image = encode(tape);
    const auto& [t, l] = tape.data();
    require(image.labels.size() == l.size() && image.fanout == 3);
    for (std::size_t i = 0; i < l.size(); ++i) {
        require(i / image.fanout == static_cast<unsigned>(l.symbol_id[i]));
        require(image.labels[i] == l.portfolio_id[i]);
    }

    // Compare all projected input rows, including excluded buckets and
    // duplicate or zero-value rows invisible in a sum-only oracle.
    using Row = std::tuple<unsigned, std::int64_t, std::int64_t, unsigned>;
    std::vector<Row> expected, decoded;
    for (std::size_t i = 0; i < t.size(); ++i) {
        expected.emplace_back(t.symbol_id[i], t.ts[i], t.price_ticks[i], t.qty[i]);
    }
    for (unsigned b = 0; b < 4; ++b) {
        const auto& bucket = image.buckets[b];
        unsigned next = 0;
        for (const auto& segment : bucket.segments) {
            require(segment.first == next && segment.rows > 0 && segment.rows <= 768);
            for (unsigned i = 0; i < segment.rows; i += 3) {
                auto word = bucket.words.at(next++);
                for (unsigned j = 0; j < 3; ++j) {
                    if (i + j >= segment.rows) require(word == 0);
                    else decoded.emplace_back(segment.symbol, 90 + 10 * b + ((word >> 17) & 15),
                                              segment.base + ((word >> 10) & 127), word & 1023);
                    word >>= 21;
                }
                require(word == 0);
            }
        }
        require(next == bucket.words.size());
    }
    std::sort(expected.begin(), expected.end());
    std::sort(decoded.begin(), decoded.end());
    require(expected == decoded);
}

void reject(Dataset d) {
    const Tape input(std::move(d), 2, 65536);
    try {
        encode(input);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted a lossy window");
}

void boundaries() {
    auto d = fixture(2);
    add(d, 1, 90, 0, 0);
    add(d, 1, 99, 127, 1023);
    add(d, 1, 110, 1048575, 0);
    add(d, 1, 129, 32, 7);
    require(encode(Tape(d, 2, 65536)).buckets[1].words.empty());
    compare(Tape(d, 2, 65536));

    // The last row belongs to an unselected bucket. Its price still must
    // be representable because all four buckets are retained.
    auto wide = d;
    add(wide, 1, 99, 128, 1);
    reject(wide);
    wide = d;
    wide.trades.qty.back() = 1024;
    reject(wide);
    wide = d;
    wide.trades.price_ticks.back() = 1 << 20;
    reject(wide);
    for (std::int64_t ts : std::array<std::int64_t, 4>{INT64_MIN, 89, 130, INT64_MAX}) {
        wide = d;
        wide.trades.ts.back() = ts;
        reject(wide);
    }
    wide = d;
    std::swap(wide.labels.symbol_id.front(), wide.labels.symbol_id.back());
    reject(wide);
    d.labels.symbol_id.pop_back();
    d.labels.portfolio_id.pop_back();
    reject(d);
}
} // namespace

int main() {
    boundaries();
    std::mt19937 rng(42);
    auto d = fixture(16);
    for (int i = 0; i < 1538; ++i) {
        add(d, 0, 100 + i % 10, 32, 7);
        if (i < 768) add(d, 1, 109, 1048575, 1023);
        add(d, 2 + static_cast<int>(rng() % 14), 90 + static_cast<int>(rng() % 40),
            static_cast<int>(rng() % 128), static_cast<int>(rng() % 1024));
    }
    compare(Tape(std::move(d), 16, 65536));
}

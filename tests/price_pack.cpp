#include "../src/cuda/analytics/price_pack.hpp"

#include <tuple>

namespace {
using namespace warpdb;
using namespace analytics::window;
using Row = std::tuple<unsigned, unsigned, unsigned, unsigned>;

void require(bool ok) {
    if (!ok) throw std::runtime_error("price run mismatch");
}

void populate(Dataset& data, int id, unsigned count, unsigned bucket, unsigned span) {
    auto& t = data.trades;
    for (unsigned i = 0; i < count; ++i) {
        t.trade_id.push_back(static_cast<std::int64_t>(t.size()));
        t.symbol_id.push_back(id);
        t.ts.push_back(90 + bucket * 10 + i % 10);
        t.qty.push_back(i % 2 ? 1023 : 0);
        t.price_ticks.push_back(1048575 - (i * 17) % span);
    }
}

std::vector<Row> decode(const Bucket& bucket, const std::vector<unsigned char>& ticks,
                        unsigned epoch, const std::vector<unsigned>& counts) {
    unsigned cursor = 0, next = 0;
    std::vector<Row> result;
    for (const auto& segment : bucket.segments) {
        const bool hot = (segment.base & 0x80000000u) != 0;
        require(hot == (counts.at(segment.symbol) >= 4096));
        require(segment.first == next && segment.rows && segment.rows <= (hot ? 192 : 768));
        const unsigned slots = hot ? 6 : 3;
        for (unsigned offset = 0; offset < segment.rows; offset += slots) {
            auto word = bucket.words.at(next++);
            for (unsigned j = 0; j < slots && offset + j < segment.rows; ++j) {
                unsigned price = segment.base & 0x7fffffffu;
                unsigned tick = 0;
                if (hot) {
                    tick = (ticks.at(cursor / 2) >> (4 * (cursor % 2))) & 15;
                    ++cursor;
                } else {
                    price += (word >> 10) & 127;
                    tick = (word >> 17) & 15;
                }
                result.emplace_back(segment.symbol, epoch + tick, price, word & 1023);
                word >>= hot ? 10 : 21;
            }
            require(!word);
        }
    }
    require(next == bucket.words.size() && (cursor + 1) / 2 == ticks.size());
    if (cursor % 2) require(ticks.back() < 16);
    return result;
}

void compare(const Tape& tape) {
    const auto encoded = encode_prices(tape);
    const auto& [t, l] = tape.data();
    require(encoded.image.fanout == 2 && encoded.image.labels.size() == l.size());
    for (std::size_t i = 0; i < l.size(); ++i) require(encoded.image.labels[i] == l.portfolio_id[i]);
    for (unsigned b = 0; b < 4; ++b) {
        std::vector<Row> expected;
        std::vector<unsigned> counts(tape.symbols());
        for (std::size_t i = 0; i < t.size(); ++i) {
            if ((t.ts[i] - 90) / 10 != b) continue;
            expected.emplace_back(t.symbol_id[i], t.ts[i], t.price_ticks[i], t.qty[i]);
            ++counts[static_cast<unsigned>(t.symbol_id[i])];
        }
        // Stable sorting independently checks the association between
        // timestamp nibbles and quantities, even across odd-sized runs.
        std::stable_sort(expected.begin(), expected.end(), [&](const Row& a, const Row& c) {
            const auto id = std::get<0>(a);
            if (id != std::get<0>(c)) return id < std::get<0>(c);
            return counts[id] >= 4096 && std::get<2>(a) < std::get<2>(c);
        });
        require(expected == decode(encoded.image.buckets[b], encoded.ticks[b], 90 + b * 10, counts));
    }
}
} // namespace

int main() {
    Dataset d;
    for (int i = 0; i < 6; ++i) {
        d.labels.symbol_id.insert(d.labels.symbol_id.end(), {i, i});
        d.labels.portfolio_id.insert(d.labels.portfolio_id.end(), {i, i});
    }
    populate(d, 0, 4095, 0, 128);
    populate(d, 0, 4095, 1, 128);
    populate(d, 1, 4096, 1, 128);
    populate(d, 2, 4097, 1, 1);
    populate(d, 3, 1537, 1, 2);
    populate(d, 4, 4609, 1, 11);
    populate(d, 5, 4099, 1, 117);
    populate(d, 0, 4608, 3, 1);
    compare(Tape(std::move(d), 6, 6));
}

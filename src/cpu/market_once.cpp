#include "engine/market_once.hpp"

#include <algorithm>
#include <array>
#include <thread>

namespace {
using Word = std::uint64_t;
constexpr unsigned pairs = 12;
constexpr Word noon = 43'200'000;
constexpr Word price_limit = 1u << 30;
constexpr Word block = 256;
constexpr unsigned qty_limit = 1u << 25;

struct Columns {
    const std::int32_t* symbol;
    const std::int64_t* ms;
    const std::int64_t* price;
    const std::int32_t* qty;
};

// Separate cache lines keep unrelated workers from contending. Even the
// largest 31-bit row count times 61-bit products fits in 128 bits.
struct alignas(64) Partial {
    __uint128_t sums[pairs]{};
    Word counts[pairs]{};
    bool valid{};
};

bool scalar(const Columns& c, Word first, Word end, Partial& p) {
    for (Word i = first; i < end; ++i) {
        const auto id = static_cast<unsigned>(c.symbol[i]);
        const auto time = static_cast<Word>(c.ms[i]);
        const auto price = static_cast<Word>(c.price[i]);
        if (id >= pairs || time >= 2*noon || price >= price_limit || c.qty[i] < 0) return false;
        if (time >= noon) {
            p.sums[id] += price * static_cast<unsigned>(c.qty[i]);
            ++p.counts[id];
        }
    }
    return true;
}

bool scan(const Columns& c, Word first, Word end, Partial& p) {
    for (; first + block <= end; first += block) {
        const auto id = static_cast<unsigned>(c.symbol[first]);
        Word sum = 0, count = 0, unusual = 0;
        // A uniform block reduces without indexed writes, which permits
        // SIMD across trades. Mask operands so even a speculative sum fits
        // in 30 + 25 + 8 bits before checking the block's actual domain.
        for (Word i = first; i < first + block; ++i) {
            const auto time = static_cast<Word>(c.ms[i]);
            const auto price = static_cast<Word>(c.price[i]);
            const auto qty = static_cast<unsigned>(c.qty[i]);
            unusual |= static_cast<unsigned>(c.symbol[i]) ^ id;
            unusual |= time >= 2*noon;
            unusual |= price >> 30;
            unusual |= qty >> 25;
            const bool active = time >= noon;
            sum += active ? (price & (price_limit - 1)) * (qty & (qty_limit - 1)) : 0;
            count += active;
        }
        // The speculative partial must be discarded on any mixed key or
        // width exception. Replay all rows exactly, including large orders.
        if (unusual || id >= pairs) {
            if (!scalar(c, first, first + block, p)) return false;
        } else {
            p.sums[id] += sum;
            p.counts[id] += count;
        }
    }
    return scalar(c, first, end, p);
}
} // namespace

extern "C" int warpdb_market_cpu(Word n, const std::int32_t* symbol,
                                 const std::int64_t* ms, const std::int64_t* price,
                                 const std::int32_t* qty, Word* out, unsigned threads) noexcept {
    // Keep the tape's row domain and the measured four-core ceiling. The
    // caller covers one shard, so no thread pool needs to survive a query.
    if (!n || n > INT32_MAX || !symbol || !ms || !price || !qty || !out ||
        (threads != 1 && threads != 4)) return -1;
    const Columns columns{symbol, ms, price, qty};
    Partial partials[4]{};
    auto worker = [&](unsigned rank) {
        auto& p = partials[rank];
        p.valid = scan(columns, n * rank / threads, n * (rank + 1) / threads, p);
    };
    try {
        std::jthread peers[3];
        for (unsigned i = 1; i < threads; ++i) peers[i-1] = std::jthread(worker, i);
        worker(0);
    } catch (...) {
        return -1;
    }

    // Publish only after all workers have joined and every result is
    // representable in the signed 64-bit turnover column.
    std::array<Word, 2 * pairs> result{};
    for (unsigned i = 0; i < threads; ++i) {
        const auto& p = partials[i];
        if (!p.valid) return -1;
        for (unsigned j = 0; j < pairs; ++j) {
            const auto sum = p.sums[j] + result[j];
            if (sum > INT64_MAX) return -1;
            result[j] = static_cast<Word>(sum);
            result[pairs+j] += p.counts[j];
        }
    }
    std::copy(result.begin(), result.end(), out);
    return pairs;
}

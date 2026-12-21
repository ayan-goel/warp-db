#include "engine/host_certificate.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <functional>

namespace {
using Word = std::uint64_t;
constexpr unsigned groups = 4096, keep = 1024, limit = 10;
constexpr unsigned masks = groups / 64, header = masks + 1, stride = header + keep;
constexpr Word sum_mask = (Word{1} << 45) - 1;

Word key(Word sum, unsigned id) {
    // A unique key keeps the smaller ID when the cutoff splits equal sums.
    return (sum << 12) | (groups - 1 - id);
}

Word omitted_key(const Word* row) {
    // A 4 KiB histogram narrows selection to the bucket containing the
    // highest omitted key. Even a single populated bucket remains exact.
    constexpr unsigned shift = 34;
    std::array<std::uint16_t, 2048> bins{};
    Word bad = 0;
    for (unsigned i = 0; i < groups; ++i) {
        const Word value = row[i];
        bad |= (value >> 45) ? 0 : value;
        ++bins[(value & sum_mask) >> shift];
    }
    if (bad) return UINT64_MAX;
    unsigned bucket = bins.size() - 1, offset = keep;
    while (offset >= bins[bucket]) offset -= bins[bucket--];

    std::array<Word, groups> keys;
    unsigned size = 0;
    for (unsigned i = 0; i < groups; ++i) {
        const Word sum = row[i] & sum_mask;
        if ((sum >> shift) == bucket) keys[size++] = key(sum, i);
    }
    std::nth_element(keys.begin(), keys.begin() + offset, keys.begin() + size, std::greater<>{});
    return keys[offset];
}

struct Winners {
    std::array<warpdb::Group, limit> rows{};
    unsigned size{};

    void insert(unsigned id, Word sum, Word count) {
        const auto amount = static_cast<std::int64_t>(sum);
        // Ascending portfolio traversal already resolves ties.
        if (!count || (size == limit && amount <= rows.back().turnover)) return;
        unsigned pos = std::min(size, limit - 1);
        while (pos && amount > rows[pos - 1].turnover) {
            rows[pos] = rows[pos - 1];
            --pos;
        }
        rows[pos] = {static_cast<std::int32_t>(id), amount, count};
        if (size < limit) ++size;
    }
};
} // namespace

extern "C" int summarize_rank(const Word* row, std::size_t words, Word* out,
                              std::size_t capacity) noexcept {
    if (!row || !out || words != groups || capacity < stride) return -1;
    const auto cutoff = omitted_key(row);
    if (cutoff == UINT64_MAX) return -1;
    std::array<Word, stride> summary;
    summary[masks] = cutoff >> 12;
    unsigned cursor = header;
    for (unsigned m = 0; m < masks; ++m) {
        Word mask = 0;
        for (unsigned j = 0; j < 64; ++j) {
            const unsigned id = 64 * m + j;
            mask |= Word{key(row[id] & sum_mask, id) > cutoff} << j;
        }
        summary[m] = mask;
        for (; mask; mask &= mask - 1) {
            summary[cursor++] = row[m * 64 + static_cast<unsigned>(std::countr_zero(mask))];
        }
    }
    std::copy(summary.begin(), summary.end(), out);
    return stride;
}

extern "C" int certify_ranks(const Word* rows, std::size_t words, unsigned ranks,
                            warpdb::Group* out, std::size_t capacity) noexcept {
    // Eight 45-bit sums and eight 19-bit counts fit after widening.
    if (!rows || !out || ranks < 2 || ranks > 8 || words != ranks * stride || capacity < limit)
        return -1;
    std::array<unsigned, 8> cursor{};
    Word baseline = 0;
    for (unsigned r = 0; r < ranks; ++r) {
        const Word bound = rows[r * stride + masks];
        if (bound > sum_mask) return -1;
        baseline += bound;
    }

    Winners best;
    Word upper = 0;
    for (unsigned m = 0; m < masks; ++m) {
        std::array<Word, 64> sums, counts{};
        // Assume every missing contribution equals its rank bound, then
        // replace known terms. Only the mask intersection gives exact counts.
        sums.fill(baseline);
        Word complete = UINT64_MAX;
        for (unsigned r = 0; r < ranks; ++r) {
            const Word* frame = rows + r * stride;
            const Word bound = frame[masks];
            Word mask = frame[m];
            complete &= mask;
            if (cursor[r] + static_cast<unsigned>(std::popcount(mask)) > keep) return -1;
            for (; mask; mask &= mask - 1) {
                const auto j = static_cast<unsigned>(std::countr_zero(mask));
                const Word value = frame[header + cursor[r]++];
                const Word sum = value & sum_mask, count = value >> 45;
                if (sum < bound || (!count && sum)) return -1;
                sums[j] += sum - bound;
                counts[j] += count;
            }
        }
        for (unsigned j = 0; j < 64; ++j) {
            if ((complete >> j) & 1) best.insert(m * 64 + j, sums[j], counts[j]);
            else upper = std::max(upper, sums[j]);
        }
    }
    for (unsigned r = 0; r < ranks; ++r) {
        if (cursor[r] != keep) return -1;
    }
    // A tie with an incomplete group can change the order or match count.
    if (best.size < limit || upper >= static_cast<Word>(best.rows.back().turnover)) return 0;
    std::copy(best.rows.begin(), best.rows.end(), out);
    return limit;
}

#include "engine/host_merge.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace {
using Word = std::uint64_t;
constexpr unsigned limit = 10;
constexpr Word max_sum = std::numeric_limits<std::int64_t>::max();

template<unsigned bits>
int merge(const Word* rows, unsigned ranks, unsigned groups, warpdb::Group* out) noexcept {
    constexpr bool packed = bits != 0;
    constexpr Word sum_mask = (Word{1} << bits) - 1;
    std::array<warpdb::Group, limit> best{};
    unsigned size = 0;
    // Two 128-word arrays use 2 KiB of stack, keeping independent
    // additions contiguous for vectorization before ordered selection.
    constexpr unsigned chunk = 128;
    for (unsigned first = 0; first < groups; first += chunk) {
        std::array<Word, chunk> sums, counts;
        const unsigned n = std::min(chunk, groups - first);
        Word bad = 0;
        for (unsigned r = 0; r < ranks; ++r) {
            const Word* block = rows + first + r * groups * (packed ? 1 : 2);
            for (unsigned j = 0; j < n; ++j) {
                const Word sum = packed ? block[j] & sum_mask : block[j];
                const Word count = packed ? block[j] >> bits : block[groups + j];
                // A missing group must contribute nothing on every rank.
                bad |= count ? 0 : sum;
                const Word prior = r ? sums[j] : 0;
                const Word matches = r ? counts[j] : 0;
                // Eight packed contributions fit in 51 and 22 bits. A bad
                // dense addition invalidates the entire tile before selection.
                if constexpr (!packed) {
                    bad |= (sum > max_sum - prior) | (count > UINT64_MAX - matches);
                }
                sums[j] = prior + sum;
                counts[j] = matches + count;
            }
        }
        if (bad) return -1;
        for (unsigned j = 0; j < n; ++j) {
            const unsigned id = first + j;
            const Word matches = counts[j];
            const auto amount = static_cast<std::int64_t>(sums[j]);
            if (!matches || (size == limit && amount <= best.back().turnover)) continue;

            // Ascending IDs settle every tie. Limit only complete groups
            // because a global winner may miss every local top ten.
            unsigned pos = std::min(size, limit - 1);
            while (pos && amount > best[pos - 1].turnover) {
                best[pos] = best[pos - 1];
                --pos;
            }
            best[pos] = {static_cast<std::int32_t>(id), amount, matches};
            if (size < limit) ++size;
        }
    }
    std::copy_n(best.data(), size, out);
    return static_cast<int>(size);
}

} // namespace

extern "C" int merge_host_ranks(const Word* rows, std::size_t words, unsigned ranks,
                                unsigned groups, bool packed, warpdb::Group* out,
                                std::size_t capacity) noexcept {
    // INVARIANT: reject partial and overlong frames before reading a slot.
    // Team and key limits bound the input at 1,048,576 words.
    if (!rows || !out || capacity < limit || ranks == 0 || ranks > 8 ||
        groups == 0 || groups > 65536 || words != ranks * groups * (packed ? 1 : 2)) {
        return -1;
    }
    return packed ? merge<48>(rows, ranks, groups, out)
                  : merge<0>(rows, ranks, groups, out);
}

extern "C" int merge_block_ranks(const std::uint64_t* rows, std::size_t words, unsigned ranks,
                                 unsigned groups, bool packed, warpdb::Group* out,
                                 std::size_t capacity) noexcept {
    if (!packed) return merge_host_ranks(rows, words, ranks, groups, false, out, capacity);
    // The multi-block layout needs three more count bits per rank.
    if (!rows || !out || capacity < limit || ranks == 0 || ranks > 8 ||
        groups == 0 || groups > 65536 || words != ranks * groups) return -1;
    return merge<45>(rows, ranks, groups, out);
}

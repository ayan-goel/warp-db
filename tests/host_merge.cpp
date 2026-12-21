#include "engine/host_merge.hpp"

#include <algorithm>
#include <array>
#include <random>
#include <stdexcept>

namespace {
using Word = std::uint64_t;
using Result = std::array<warpdb::Group, 10>;
using Buffer = std::vector<Word>;
constexpr Word mask = (Word{1} << 48) - 1;

void require(bool ok) {
    if (!ok) throw std::runtime_error("incorrect host rank merge");
}

void compare(const Buffer& dense, unsigned ranks, unsigned groups) {
    Buffer packed(ranks * groups);
    std::vector<warpdb::Group> reference;
    for (unsigned i = 0; i < groups; ++i) {
        warpdb::Group row{static_cast<std::int32_t>(i), 0, 0};
        for (unsigned r = 0; r < ranks; ++r) {
            const auto sum = dense[2 * r * groups + i];
            const auto count = dense[(2 * r + 1) * groups + i];
            packed[r * groups + i] = (count << 48) | sum;
            row.turnover += static_cast<std::int64_t>(sum);
            row.matches += count;
        }
        if (row.matches) reference.push_back(row);
    }

    // Compare against a full sort, including ties at the cutoff and
    // nonempty zero sums that must outrank absent groups.
    std::sort(reference.begin(), reference.end(), [](auto a, auto b) {
        if (a.turnover != b.turnover) return a.turnover > b.turnover;
        return a.portfolio_id < b.portfolio_id;
    });
    reference.resize(std::min<std::size_t>(reference.size(), 10));
    for (bool narrow : {false, true}) {
        const auto& src = narrow ? packed : dense;
        Result out{};
        int n = merge_host_ranks(src.data(), src.size(), ranks, groups, narrow, out.data(), out.size());
        require(n == static_cast<int>(reference.size()));
        require(std::equal(reference.begin(), reference.end(), out.begin()));
    }
}

void examples() {
    compare(Buffer(16), 8, 1);
    compare(Buffer(16, 65535), 8, 1);
    Buffer largest(16, 65535);
    for (unsigned r = 0; r < 8; ++r) largest[r * 2] = mask;
    compare(largest, 8, 1);

    // ID 20 is eleventh on both ranks but first globally.
    Buffer input(84);
    for (unsigned r = 0; r < 2; ++r) {
        const auto start = 42 * r;
        for (unsigned i = 10 * r; i < 10 * (r + 1); ++i) {
            input[start + i] = 10;
            input[start + i + 21] = 1;
        }
        input[start + 20] = 9;
        input[start + 41] = 1;
    }
    compare(input, 2, 21);
}

void boundaries() {
    Result out{};
    Word valid[] = {INT64_MAX - 1, UINT64_MAX - 1, 1, 1};
    require(merge_host_ranks(valid, 4, 2, 1, false, out.data(), 10) == 1);
    require(out[0] == warpdb::Group{0, INT64_MAX, UINT64_MAX});
    const auto before = out;
    auto reject = [&](Buffer input, bool packed = false) {
        require(merge_host_ranks(input.data(), input.size(), 2, 1, packed, out.data(), 10) == -1);
        require(out == before);
    };
    reject({1, 0, 5, 2});
    reject({1, Word{1} << 48}, true);
    reject({UINT64_MAX, 1, 1, 1});
    reject({INT64_MAX, 1, 1, 1});
    reject({0, UINT64_MAX, 0, 1});
    reject({1, 1, 1});
    reject({1, 1, 1, 1, 1});
    require(merge_host_ranks(nullptr, 4, 2, 1, false, out.data(), 10) == -1);
    require(merge_host_ranks(valid, 4, 2, 1, false, nullptr, 10) == -1);
    require(merge_host_ranks(valid, 4, 2, 1, false, out.data(), 9) == -1);
    require(merge_host_ranks(valid, 0, 0, 1, false, out.data(), 10) == -1);
    require(merge_host_ranks(valid, 0, 1, 0, false, out.data(), 10) == -1);
    require(merge_host_ranks(valid, 9, 9, 1, true, out.data(), 10) == -1);
    require(merge_host_ranks(valid, 65537, 1, 65537, true, out.data(), 10) == -1);
    Buffer late(258, 1);
    late.back() = 0;
    require(merge_host_ranks(late.data(), late.size(), 1, 129, false, out.data(), 10) == -1);
    require(out == before);
}

void randomized() {
    std::mt19937_64 rng(42);
    constexpr unsigned sizes[] = {1, 9, 10, 11, 31, 32, 33, 127, 128, 129, 4096, 65536};
    for (unsigned ranks = 1; ranks <= 8; ++ranks) {
        for (unsigned groups : sizes) {
            Buffer input(2 * groups * ranks);
            for (unsigned i = 0; i < groups; ++i) {
                for (unsigned r = 0; r < ranks; ++r) {
                    const Word count = rng() % 4;
                    input[(2 * r + 1) * groups + i] = count;
                    input[2 * r * groups + i] = count ? rng() % 16 : 0;
                }
            }
            compare(input, ranks, groups);
        }
    }
}
} // namespace

int main() {
    examples();
    boundaries();
    randomized();
    // Widen both fields before combining the largest legal block partials.
    Buffer blocks(8, UINT64_MAX);
    Result out{};
    require(merge_block_ranks(blocks.data(), blocks.size(), 8, 1, true, out.data(), 10) == 1);
    require(out[0].turnover == 8 * ((1ll << 45) - 1) && out[0].matches == 8 * ((1u << 19) - 1));
    require(merge_block_ranks(blocks.data(), 7, 8, 1, true, out.data(), 10) == -1);
}

#include "engine/host_certificate.hpp"
#include "engine/host_merge.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Word = std::uint64_t;
using Rows = std::vector<Word>;
using Result = std::array<warpdb::Group, 10>;
constexpr unsigned groups = 4096, kept = 1024, words = 1089;
constexpr Word one = Word{1} << 45, mask = one - 1;

void require(bool ok) {
    if (!ok) throw std::runtime_error("incorrect host certificate");
}

void check_layout(const Word* row, const Word* wire) {
    // A full sort independent of the encoder checks the tie break, cutoff
    // and mask order even for entries that never reach the global top ten.
    std::array<unsigned, groups> ids{};
    std::iota(ids.begin(), ids.end(), 0u);
    std::stable_sort(ids.begin(), ids.end(), [row](unsigned a, unsigned b) {
        return (row[a] & mask) > (row[b] & mask);
    });
    require(wire[64] == (row[ids[kept]] & mask));
    std::sort(ids.begin(), ids.begin() + kept);
    std::array<Word, 64> selected{};
    for (unsigned i = 0; i < kept; ++i) {
        selected[ids[i] / 64] |= Word{1} << (ids[i] % 64);
        require(wire[65 + i] == row[ids[i]]);
    }
    require(std::equal(selected.begin(), selected.end(), wire));
}

void compare(const Rows& rows, unsigned ranks, int expected) {
    Rows wire(words * ranks);
    for (unsigned r = 0; r < ranks; ++r) {
        const auto* row = rows.data() + groups * r;
        auto* summary = wire.data() + words * r;
        require(summarize_rank(row, groups, summary, words) == words);
        check_layout(row, summary);
    }
    Result out{}, full{};
    out.back() = {42, 1, 1};
    const auto before = out;
    const int n = certify_ranks(wire.data(), wire.size(), ranks, out.data(), out.size());
    require(n == expected);
    if (!n) {
        require(out == before);
        return;
    }
    require(merge_block_ranks(rows.data(), rows.size(), ranks, groups, true, full.data(), full.size()) == n);
    require(out == full);
}

void adversarial() {
    compare(Rows(2 * groups), 2, 0);
    compare(Rows(2 * groups, one + 7), 2, 0);

    // ID 0 is absent on rank one. Its upper bound ties the tenth complete
    // result at 200, where its smaller ID wins. A one-unit margin suffices.
    Rows rows(2 * groups, one + 49);
    std::fill_n(rows.begin() + groups + 1, kept, one + 50);
    for (unsigned r : {0u, 1u}) std::fill_n(rows.begin() + r * groups + 1, 10, one + 100);
    rows[0] = one + 151;
    compare(rows, 2, 0);
    rows[0] = one + 152;
    compare(rows, 2, 0);
    rows[0] = one + 150;
    compare(rows, 2, 10);

    Rows maxima(8 * groups);
    for (unsigned r = 1; r <= 8; ++r) std::fill_n(maxima.begin() + r * groups - 11, 11, UINT64_MAX);
    compare(maxima, 8, 10);
}

void malformed() {
    Rows row(groups, one + 10), wire(2 * words);
    auto* data = wire.data();
    require(summarize_rank(nullptr, groups, data, words) == -1);
    require(summarize_rank(row.data(), groups, nullptr, words) == -1);
    require(summarize_rank(row.data(), groups, data, words - 1) == -1);
    require(summarize_rank(row.data(), groups - 1, data, words) == -1);
    row.back() = 1;
    require(summarize_rank(row.data(), groups, data, words) == -1);
    row.back() = 0;
    require(summarize_rank(row.data(), groups, data, words) == words);
    std::copy_n(data, words, data + words);
    Result out{};
    require(certify_ranks(nullptr, wire.size(), 2, out.data(), 10) == -1);
    require(certify_ranks(data, wire.size(), 2, nullptr, 10) == -1);
    require(certify_ranks(data, wire.size(), 2, out.data(), 9) == -1);
    require(certify_ranks(data, words, 1, out.data(), 10) == -1);
    require(certify_ranks(data, wire.size() - 1, 2, out.data(), 10) == -1);
    require(certify_ranks(data, wire.size() + 1, 2, out.data(), 10) == -1);
    auto reject = [&](unsigned index, Word value) {
        const auto saved = data[words + index];
        data[words + index] = value;
        require(certify_ranks(data, wire.size(), 2, out.data(), 10) == -1);
        data[words + index] = saved;
    };
    reject(0, 0);
    reject(63, 1);
    reject(64, one);
    reject(64, 11);
    reject(words - 1, 10);
}

void randomized() {
    std::mt19937_64 rng(42);
    for (unsigned ranks = 2; ranks <= 8; ++ranks) {
        for (unsigned iteration = 0; iteration < 6; ++iteration) {
            Rows rows(ranks * groups);
            const Word spread = iteration % 2 ? (one >> 1) : 32;
            for (auto& value : rows) value = (1 + rng() % 1000) * one + rng() % spread;
            // Plant a common high-turnover set. The remaining ties exercise
            // sparse masks without making certification depend on luck.
            for (unsigned r = 0; r < ranks; ++r) {
                for (unsigned i = 0; i < 16; ++i) rows[r * groups + i * 273] += one >> 1;
            }
            compare(rows, ranks, 10);
        }
    }
}
} // namespace

int main() {
    adversarial();
    malformed();
    randomized();
}

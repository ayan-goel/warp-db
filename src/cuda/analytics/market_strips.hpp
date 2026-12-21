#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>

namespace warpdb::analytics::strips {
using I32 = std::int32_t;
using I64 = std::int64_t;
using Word = unsigned long long;
constexpr unsigned pairs = 12, noon = 43'200'000;

struct Columns {
    const I32* id;
    const I64* time;
    const I64* price;
    const I32* qty;
};

struct Run {
    unsigned begin, end, id;
};

struct Strip {
    // Cap launch overhead on mixed inputs. A fragmented strip sends its
    // original columns for device filtering instead of one copy per match.
    std::array<Run, 32> runs{};
    unsigned size{};
    bool valid{true};
    std::atomic<bool> ready{false};

    void append(unsigned begin, unsigned end, unsigned id) {
        if (size > runs.size()) return;
        if (size && runs[size - 1].end == begin && runs[size - 1].id == id) {
            runs[size - 1].end = end;
        } else if (size == runs.size()) {
            ++size;
        } else {
            runs[size++] = {begin, end, id};
        }
    }

    void scan(Columns in, unsigned begin, unsigned end) {
        for (unsigned first = begin; first < end; first += 256) {
            const auto stop = std::min(first + 256, end);
            const auto id = static_cast<unsigned>(in.id[first]);
            const unsigned epoch = in.time[first] >= noon ? noon : 0;
            // A single vectorizable check establishes uniform pair and half
            // day along with operand bounds. Replay exceptions row by row.
            Word mixed = id >= pairs;
            for (unsigned i = first; i < stop; ++i) {
                mixed |= static_cast<unsigned>(in.id[i]) ^ id;
                mixed |= (static_cast<Word>(in.time[i]) - epoch) >= noon;
                mixed |= static_cast<Word>(in.price[i]) >> 30;
                mixed |= static_cast<unsigned>(in.qty[i]) >> 31;
            }
            if (!mixed) {
                if (epoch) append(first, stop, id);
                continue;
            }
            for (auto i = first; i < stop; ++i) {
                const auto pair = static_cast<unsigned>(in.id[i]);
                if (pair >= pairs || static_cast<Word>(in.time[i]) >= 2 * noon ||
                    static_cast<Word>(in.price[i]) >= (1ull << 30) || in.qty[i] < 0) {
                    valid = false;
                    return;
                }
                if (in.time[i] >= noon) append(i, i + 1, pair);
            }
        }
    }
};
} // namespace warpdb::analytics::strips

#include "resources.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <thread>

namespace {
using I32 = std::int32_t;
using I64 = std::int64_t;
using Word = unsigned long long;
using warpdb::cuda::check;
using warpdb::cuda::DeviceBuffer;
constexpr unsigned pairs = 12, noon = 43'200'000, tile = 1u << 20;
constexpr Word limit = 0x7fffffffffffffffull;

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

__device__ void publish(Word* totals, unsigned id, Word value, unsigned count) {
    // INVARIANT: no result is published to the caller after the first
    // unrepresentable addition, even if later atomic updates wrap.
    const Word old = atomicAdd(totals + id, value);
    if (value > limit || old > limit - value) atomicExch(totals + 2 * pairs, 1ull);
    atomicAdd(totals + pairs + id, static_cast<Word>(count));
}

__global__ void turnover(Columns data, unsigned n, unsigned pair, Word* totals) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair == pairs) {
        if (i < n && data.time[i] >= noon)
            publish(totals, static_cast<unsigned>(data.id[i]), static_cast<Word>(data.price[i]) * data.qty[i], 1);
        return;
    }
    // The host validated one pair and interval for this entire launch.
    // Reduce 32 products per atomic update, saturating at a failure marker.
    Word sum = i < n ? static_cast<Word>(data.price[i]) * data.qty[i] : 0;
    for (unsigned step = 16; step; step >>= 1) {
        const auto other = __shfl_down_sync(0xffffffffu, sum, step);
        sum = sum > limit || other > limit - sum ? limit + 1 : sum + other;
    }
    if ((threadIdx.x & 31u) == 0 && i < n) publish(totals, pair, sum, min(n - i, 32u));
}

template<class T>
const T* upload(T* dest, const T* src, unsigned n) {
    check(cudaMemcpy(dest, src, sizeof(T) * n, cudaMemcpyHostToDevice), "upload market strip");
    return dest;
}

void execute(Columns in, unsigned n, std::uint64_t* out) {
    // Three independent validators can run while the caller allocates the
    // bounded staging area. Each worker writes only its own run directory.
    constexpr unsigned workers = 3;
    std::array<Strip, workers> strips;
    std::array<std::jthread, workers> tasks;
    const unsigned width = (n + workers - 1) / workers;
    for (unsigned i = 0; i < workers; ++i) {
        tasks[i] = std::jthread([=, &strips] {
            strips[i].scan(in, i * width, std::min((i + 1) * width, n));
        });
    }

    std::array<Word, 2 * pairs + 1> result{};
    const unsigned capacity = std::min(tile, n);
    DeviceBuffer<Word> totals(result.size());
    DeviceBuffer<I64> values(2 * capacity);
    DeviceBuffer<I32> keys(2 * capacity);
    check(cudaMemset(totals.data(), 0, totals.bytes()), "reset market totals");
    auto submit = [&](Run run) {
        for (unsigned i = run.begin; i < run.end; i += tile) {
            const auto count = std::min(tile, run.end - i);
            Columns data{};
            data.price = upload(values.data(), in.price + i, count);
            data.qty = upload(keys.data(), in.qty + i, count);
            if (run.id == pairs) {
                data.time = upload(values.data() + capacity, in.time + i, count);
                data.id = upload(keys.data() + capacity, in.id + i, count);
            }
            turnover<<<(count + 255) / 256, 256>>>(data, count, run.id, totals.data());
            check(cudaGetLastError(), "launch market turnover");
        }
    };
    for (unsigned i = 0; i < workers; ++i) {
        tasks[i].join();
        const auto& strip = strips[i];
        if (!strip.valid) throw std::invalid_argument("market row out of bounds");
        if (strip.size > strip.runs.size()) {
            submit({i * width, std::min((i + 1) * width, n), pairs});
        } else {
            for (unsigned j = 0; j < strip.size; ++j) submit(strip.runs[j]);
        }
    }
    check(cudaMemcpy(result.data(), totals.data(), totals.bytes(), cudaMemcpyDeviceToHost), "read market totals");
    if (result.back()) throw std::overflow_error("market turnover overflow");
    std::copy_n(result.begin(), 2 * pairs, out);
}
} // namespace

extern "C" int warpdb_market_gpu(std::uint64_t n, const I32* symbol, const I64* ms,
                                 const I64* price, const I32* qty, std::uint64_t* out) noexcept {
    // The signed tape cap leaves space in unsigned tile indices for padding.
    if (!n || n > INT32_MAX || !symbol || !ms || !price || !qty || !out) return -1;
    try {
        execute({symbol, ms, price, qty}, static_cast<unsigned>(n), out);
        return pairs;
    } catch (...) {
        return -1;
    }
}

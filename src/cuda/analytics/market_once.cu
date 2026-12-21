#include "engine/market_once.hpp"
#include "resources.cuh"
#include "market_strips.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <thread>
#include <vector>

namespace {
using namespace warpdb::analytics::strips;
using warpdb::cuda::check;
using warpdb::cuda::DeviceBuffer;
constexpr unsigned tile = 1u << 20;
constexpr Word limit = 0x7fffffffffffffffull;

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

void execute(Columns in, unsigned n, std::uint64_t* out, bool stream) {
    // Three independent validators can run while the caller allocates the
    // bounded staging area. Each worker writes only its own run directory.
    constexpr unsigned workers = 3;
    const unsigned width = stream ? tile / 4 : (n + workers - 1) / workers;
    const unsigned chunks = (n + width - 1) / width;
    std::vector<Strip> strips(chunks);
    std::array<std::jthread, workers> tasks;
    for (unsigned lane = 0; lane < std::min(chunks, workers); ++lane) {
        tasks[lane] = std::jthread([=, &strips] {
            for (unsigned i = lane; i < chunks; i += workers) {
                strips[i].scan(in, i * width, std::min((i + 1) * width, n));
                // The submitter can upload this interval immediately. No
                // later validation can mutate the published directory.
                strips[i].ready.store(true, std::memory_order_release);
                strips[i].ready.notify_one();
            }
        });
    }

    std::array<Word, 2 * pairs + 1> result{};
    const unsigned capacity = std::min(tile, width);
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
    for (unsigned i = 0; i < chunks; ++i) {
        const auto& strip = strips[i];
        strip.ready.wait(false, std::memory_order_acquire);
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

static int reduce_market(bool stream, std::uint64_t n, const I32* symbol, const I64* ms,
                                 const I64* price, const I32* qty, std::uint64_t* out) noexcept {
    // The signed tape cap leaves space in unsigned tile indices for padding.
    if (!n || n > INT32_MAX || !symbol || !ms || !price || !qty || !out) return -1;
    try {
        execute({symbol, ms, price, qty}, static_cast<unsigned>(n), out, stream);
        return pairs;
    } catch (...) {
        return -1;
    }
}

extern "C" int warpdb_market_gpu(std::uint64_t n, const I32* symbol, const I64* ms,
                                 const I64* price, const I32* qty, std::uint64_t* out) noexcept {
    return reduce_market(true, n, symbol, ms, price, qty, out);
}

extern "C" int warpdb_market_bulk(std::uint64_t n, const I32* symbol, const I64* ms,
                                  const I64* price, const I32* qty, std::uint64_t* out) noexcept {
    return reduce_market(false, n, symbol, ms, price, qty, out);
}

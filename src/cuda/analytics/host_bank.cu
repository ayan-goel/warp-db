#include "host_bank.hpp"
#include "host_rank.hpp"
#include "rank_graph.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace warpdb::analytics {
namespace {

using Word = unsigned long long;
constexpr unsigned capacity = 8;
constexpr unsigned threads = 256;

struct Inputs {
    const Word* totals[capacity]{};
};

template<bool packed>
__global__ void combine(Inputs input, unsigned count, unsigned groups, Word* output) {
    constexpr Word max_sum = (1ull << (packed ? 45 : 63)) - 1;
    constexpr Word max_count = (1ull << (packed ? 19 : 63)) - 1;
    const unsigned id = blockIdx.x * threads + threadIdx.x;
    bool invalid = false;
    if (id < groups) {
        Word sum = 0, matches = 0;
        for (unsigned i = 0; i < count; ++i) {
            const Word value = input.totals[i][id];
            const Word n = input.totals[i][groups + id];
            // Registration checks one tape at a time. Guard both additions
            // here so cross-tape overflow cannot silently change the ranking.
            if (value > max_sum - sum || n > max_count - matches) {
                invalid = true;
                break;
            }
            sum += value;
            matches += n;
        }
        if constexpr (packed) {
            output[id] = (matches << 45) | sum;
        } else {
            output[id] = sum;
            output[groups + id] = matches;
        }
    }
    // Keep status local to the worker and include it in the payload download.
    const int failed = __syncthreads_or(invalid);
    if (threadIdx.x == 0) output[(packed ? groups : 2 * groups) + blockIdx.x] = failed;
}

struct FreeHost {
    void operator()(Word* ptr) const noexcept { cudaFreeHost(ptr); }
};

class Bank final : public Prepared {
public:
    Bank(Prepared* const* plans, unsigned n, bool compact)
        : count(n), packed(compact), groups(bank_source(plans[0]).groups),
          words(packed ? groups : 2 * groups), blocks((groups + threads - 1) / threads),
          result(words + blocks) {
        for (unsigned i = 0; i < count; ++i) {
            ranks[i] = bank_source(plans[i]);
            if (ranks[i].groups != groups || std::find(plans, plans + i, plans[i]) != plans + i) {
                throw std::invalid_argument("incompatible or duplicate bank rank");
            }
            input.totals[i] = ranks[i].tape->totals();
        }
        Word* ptr{};
        cuda::check(cudaMallocHost(&ptr, result.bytes()), "allocate bank output");
        staging.reset(ptr);
    }

    ~Bank() override {
        // A failed submission may interrupt the event join. Drain all sources
        // before releasing the result storage or returning the plans to callers.
        for (unsigned i = 0; i < count; ++i) cudaStreamSynchronize(ranks[i].tape->stream());
    }

    int execute(void* out, std::size_t bytes) override {
        if (!out || bytes < words * sizeof(Word)) throw std::invalid_argument("short bank output");
        const auto stream = ranks[0].tape->stream();
        for (unsigned i = 0; i < count; ++i) {
            ranks[i].graph->launch();
            if (i) done[i].record(ranks[i].tape->stream());
        }
        // Each graph owns its streams and scratch. Wait on the root stream
        // only after submitting all chunks, allowing independent local work.
        for (unsigned i = 1; i < count; ++i) {
            cuda::check(cudaStreamWaitEvent(stream, done[i].get(), 0), "join bank streams");
        }
        if (packed) combine<true><<<blocks, threads, 0, stream>>>(input, count, groups, result.data());
        else combine<false><<<blocks, threads, 0, stream>>>(input, count, groups, result.data());
        cuda::check(cudaGetLastError(), "combine bank totals");
        auto* data = staging.get();
        cuda::check(cudaMemcpyAsync(data, result.data(), result.bytes(), cudaMemcpyDeviceToHost, stream),
                    "download bank totals");
        cuda::check(cudaStreamSynchronize(stream), "wait for bank totals");
        if (std::any_of(data + words, data + words + blocks, [](Word flag) { return flag != 0; })) {
            throw std::overflow_error("portfolio exceeds bank output bounds");
        }
        std::memcpy(out, data, words * sizeof(Word));
        return static_cast<int>(groups);
    }

private:
    unsigned count;
    bool packed;
    unsigned groups, words, blocks;
    cuda::DeviceBuffer<Word> result;
    std::unique_ptr<Word, FreeHost> staging;
    std::array<BankSource, capacity> ranks{};
    std::array<cuda::Event, capacity> done;
    Inputs input;
};

} // namespace

Plan prepare_bank(Prepared* const* plans, unsigned count, bool packed) {
    // The kernel receives a fixed-size pointer table by value.
    if (!plans || !count || count > capacity) throw std::invalid_argument("invalid bank size");
    return std::make_unique<Bank>(plans, count, packed);
}
} // namespace warpdb::analytics

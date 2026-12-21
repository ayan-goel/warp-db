#include "host_rank.hpp"
#include "rank_graph.hpp"
#include "window_tape.hpp"

#include <algorithm>
#include <cstring>

namespace warpdb::analytics {
namespace {

using Word = unsigned long long;
constexpr unsigned block_size = 256;

__global__ void encode(const Word* totals, unsigned groups, Word* output) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    bool overflow = false;
    if (id < groups) {
        const Word sum = totals[id], count = totals[groups + id];
        overflow = sum >= (1ull << 48) || count >= (1ull << 16);
        output[id] = overflow ? 0 : (count << 48) | sum;
    }

    // Each block rewrites one status word on every call, avoiding a second
    // launch to clear a global flag. Tail lanes must join the vote.
    const int invalid = __syncthreads_or(overflow);
    if (threadIdx.x == 0) output[groups + blockIdx.x] = invalid;
}

struct FreeHost {
    void operator()(Word* ptr) const noexcept { cudaFreeHost(ptr); }
};

template<class Source>
class HostRank final : public Prepared {
public:
    template<class... Args>
    HostRank(const Tape& input, bool packed, Args... args)
        : tape(input, args...), graph(tape), groups(input.portfolios()),
          blocks(packed ? (groups + block_size - 1) / block_size : 0),
          words(packed ? groups : 2 * groups), encoded(packed ? groups + blocks : 0) {
        cuda::check(cudaGetDevice(&device), "identify host rank device");
        Word* ptr{};
        cuda::check(cudaMallocHost(&ptr, transfer_bytes()), "allocate host rank output");
        staging.reset(ptr);
    }

    ~HostRank() override {
        // A failed submission may leave a download in flight. Drain it
        // before releasing the page lock or the encoding scratch space.
        cudaStreamSynchronize(tape.stream());
    }

    BankSource borrow() {
        int current{};
        cuda::check(cudaGetDevice(&current), "identify bank device");
        if (blocks || current != device) {
            throw std::invalid_argument("expected a dense rank on the bank device");
        }
        return {tape.stream(), tape.totals(), &graph, groups};
    }

    int execute(void* out, std::size_t bytes) override {
        if (!out || bytes < words * sizeof(Word)) {
            throw std::invalid_argument("short host rank output");
        }
        const auto stream = tape.stream();
        graph.launch();
        const Word* source = tape.totals();
        if (blocks) {
            encode<<<blocks, block_size, 0, stream>>>(source, groups, encoded.data());
            cuda::check(cudaGetLastError(), "encode portfolio totals");
            source = encoded.data();
        }
        auto* data = staging.get();
        cuda::check(cudaMemcpyAsync(data, source, transfer_bytes(), cudaMemcpyDeviceToHost, stream),
                    "download host rank output");
        cuda::check(cudaStreamSynchronize(stream), "wait for host rank output");

        // INVARIANT: reject the entire fragment before publishing any bytes.
        // Truncation could silently change the global top ten.
        if (std::any_of(data + words, data + words + blocks, [](Word flag) { return flag != 0; })) {
            throw std::overflow_error("portfolio exceeds packed host rank limits");
        }
        std::memcpy(out, data, words * sizeof(Word));
        return static_cast<int>(groups);
    }

private:
    std::size_t transfer_bytes() const { return (words + blocks) * sizeof(Word); }

    Source tape;
    RankGraph graph;
    unsigned groups, blocks, words;
    int device{};
    cuda::DeviceBuffer<Word> encoded;
    std::unique_ptr<Word, FreeHost> staging;
};

} // namespace

BankSource bank_source(Prepared* plan) {
    if (auto* rank = dynamic_cast<HostRank<FastTape>*>(plan)) return rank->borrow();
    if (auto* rank = dynamic_cast<HostRank<WindowTape>*>(plan)) return rank->borrow();
    throw std::invalid_argument("expected a host rank");
}

Plan prepare_host_rank(const Tape& input, bool resident) {
    return std::make_unique<HostRank<FastTape>>(input, false, resident, resident);
}

Plan prepare_packed_rank(const Tape& input, bool resident) {
    return std::make_unique<HostRank<FastTape>>(input, true, resident, resident);
}

Plan prepare_window_rank(const Tape& input, bool resident, bool prune, bool direct, std::size_t* sizes) {
    return std::make_unique<HostRank<WindowTape>>(input, false, resident, prune, direct, sizes);
}

Plan prepare_price_rank(const Tape& input, bool resident, bool direct, std::size_t* sizes) {
    return std::make_unique<HostRank<WindowTape>>(input, false, resident, true, direct, sizes, WindowLayout::price);
}

Plan prepare_market_rank(const Tape& input, bool resident, std::size_t* sizes, bool force_sort) {
    auto layout = force_sort ? WindowLayout::sorted_market : WindowLayout::market;
    return std::make_unique<HostRank<WindowTape>>(input, false, resident, true, true, sizes, layout);
}

} // namespace warpdb::analytics

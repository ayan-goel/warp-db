#include "schedule.cuh"
#include "arena.cuh"

#include <limits>
#include <stdexcept>

namespace warpdb::cuda {
namespace {

template <bool dynamic>
__global__ void workers(Expansion work, unsigned width, std::uint64_t count,
                        unsigned long long* cursor) {
    __shared__ unsigned long long claim;
    std::uint64_t tile = blockIdx.x;
    for (;;) {
        if constexpr (dynamic) {
            if (threadIdx.x == 0) claim = atomicAdd(cursor, 1ULL);
            // A block must either enter expand_tile together or leave together.
            __syncthreads();
            tile = claim;
        }
        if (tile >= count) return;
        expand_tile(work, tile, width);
        // The next iteration reuses both claim and expand_tile's shared prefix.
        __syncthreads();
        if constexpr (!dynamic) tile += gridDim.x;
    }
}

unsigned default_workers(Mode mode, unsigned threads) {
    int device, sms, resident;
    check(cudaGetDevice(&device), "get expansion device");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "read SM count");
    const auto kernel = mode == Mode::Persistent ? workers<true> : workers<false>;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, static_cast<int>(threads), 0),
          "query expansion occupancy");
    // Size for one wave without requiring any two blocks to run concurrently.
    if (resident <= 0 || sms <= 0 || sms > std::numeric_limits<int>::max() / resident) {
        throw std::length_error("invalid expansion occupancy");
    }
    return static_cast<unsigned>(sms * resident);
}

cudaGraphExec_t capture(const Expansion& work, unsigned width, const Stream& stream, unsigned threads) {
    cudaGraph_t graph{};
    check(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal),
          "begin expansion capture");
    try {
        // Record only the tiled launch. Its arguments bind the original device addresses.
        expand_tiles(work, width, stream, threads);
    } catch (...) {
        // Even invalidated capture must end before the caller can reuse the stream.
        cudaStreamEndCapture(stream.get(), &graph);
        if (graph) cudaGraphDestroy(graph);
        throw;
    }
    check(cudaStreamEndCapture(stream.get(), &graph), "finish expansion capture");
    cudaGraphExec_t executable{};
    const auto status = cudaGraphInstantiateWithFlags(&executable, graph, 0);
    cudaGraphDestroy(graph);
    check(status, "instantiate expansion graph");
    return executable;
}

} // namespace

Schedule::Schedule(const Expansion& work, const GpuOptions& options, Arena& arena, const Stream& stream)
    : work_(work), mode_(options.mode), tile_size_(options.tile_size),
      workers_(options.workers), threads_(options.threads), stream_(stream.get()) {
    // Never silently ignore an invalid benchmark configuration, even on empty input.
    validate_expansion_threads(threads_);
    if (!tile_size_) throw std::invalid_argument("tile size must be positive");
    tiles_ = work.total / tile_size_ + (work.total % tile_size_ != 0);
    switch (mode_) {
    case Mode::Rows:
    case Mode::Tiles:
    case Mode::Graph:
        if (workers_) throw std::invalid_argument("this mode fixes its grid size");
        if (tiles_ && mode_ == Mode::Graph) graph_ = capture(work_, tile_size_, stream, threads_);
        break;
    case Mode::Persistent:
    case Mode::GridStride:
        if (workers_ > std::numeric_limits<int>::max()) {
            throw std::length_error("worker count exceeds CUDA grid capacity");
        }
        if (!tiles_) break;
        if (!workers_) workers_ = default_workers(mode_, threads_);
        // Each block makes one final out-of-range claim or stride. Wraparound
        // there would assign completed work again and prevent termination.
        if (tiles_ > std::numeric_limits<std::uint64_t>::max() - workers_) {
            throw std::overflow_error("expansion tile cursor would wrap");
        }
        if (mode_ == Mode::Persistent) cursor_ = arena.allocate<unsigned long long>(1);
        break;
    default:
        throw std::invalid_argument("unknown expansion mode");
    }
}

Schedule::~Schedule() {
    if (graph_) cudaGraphExecDestroy(graph_);
}

void Schedule::submit(const Stream& stream) {
    // A second stream could reset the shared cursor during a previous launch.
    if (stream.get() != stream_) throw std::invalid_argument("expansion stream changed");
    if (!tiles_) return;
    switch (mode_) {
    case Mode::Rows:
        expand_rows(work_, stream, threads_);
        break;
    case Mode::Tiles:
        expand_tiles(work_, tile_size_, stream, threads_);
        break;
    case Mode::Graph:
        check(cudaGraphLaunch(graph_, stream_), "replay expansion graph");
        break;
    case Mode::Persistent:
        check(cudaMemsetAsync(cursor_, 0, sizeof(*cursor_), stream_), "reset tile cursor");
        workers<true><<<workers_, threads_, 0, stream_>>>(work_, tile_size_, tiles_, cursor_);
        check(cudaGetLastError(), "launch persistent expansion");
        break;
    case Mode::GridStride:
        workers<false><<<workers_, threads_, 0, stream_>>>(work_, tile_size_, tiles_, nullptr);
        check(cudaGetLastError(), "launch grid-stride expansion");
        break;
    case Mode::Tasks:
        throw std::logic_error("task graphs require the task runtime");
    }
}

} // namespace warpdb::cuda

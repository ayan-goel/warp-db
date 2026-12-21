#include "task_state.cuh"
#include "resources.cuh"

#include <cuda/atomic>

namespace warpdb::cuda {
namespace {
using namespace ::cuda::std;
using Word = unsigned long long;
template<class T>
using Atomic = ::cuda::atomic_ref<T, ::cuda::thread_scope_device>;

struct Claim {
    unsigned task;
    Word tile;
    bool valid;
    bool exit;
};

__device__ void fail(GraphView graph, unsigned code) {
    unsigned clear = 0;
    Atomic<unsigned>(graph.counters->error).compare_exchange_strong(clear, code);
}

__device__ void hint(GraphView graph, unsigned id) {
    if (graph.options.counter) return;
    if (!graph.rings[id % graph.options.shards].push(id)) {
        atomicAdd(&graph.counters->stats.misses, 1ULL);
    }
}

__device__ bool reserve(GraphView graph, unsigned id, Claim& claim) {
    auto& task = graph.states[id];
    const auto range = graph.tasks[id];
    Atomic<unsigned> state(task.state);
    unsigned phase = state.load(memory_order_acquire);
    if (phase == Ready) {
        if (!state.compare_exchange_strong(phase, Running, memory_order_acquire)) return false;
        // Only the initial owner checks producer publication. Its release of
        // Split forwards those writes to all helpers before they read inputs.
        if (graph.options.audit) {
            for (auto i = graph.first_parent[id]; i < graph.first_parent[id + 1]; ++i) {
                if (graph.states[graph.parents[i]].marker != published_marker) fail(graph, 1);
            }
        }
        claim = {id, range.begin, true, false};
        if (range.end - range.begin > 1) {
            Atomic<Word>(task.next).store(range.begin + 1, memory_order_relaxed);
            state.store(Split, memory_order_release);
            hint(graph, id);
        }
        return true;
    }
    if (phase != Split) return false;
    // A stale hint must never wrap the cursor or decrement left. Failed
    // reservations return to the scan instead of waiting on the owner.
    Atomic<Word> next(task.next);
    auto tile = next.load(memory_order_relaxed);
    if (tile >= range.end || !next.compare_exchange_strong(tile, tile + 1, memory_order_relaxed)) {
        return false;
    }
    claim = {id, tile, true, false};
    return true;
}

__device__ Claim find_work(GraphView graph, unsigned& offset, Word& attempts) {
    Claim claim{};
    if (Atomic<unsigned>(graph.counters->error).load(memory_order_acquire) ||
        !Atomic<unsigned>(graph.counters->unfinished).load(memory_order_acquire)) {
        claim.exit = true;
        return claim;
    }
    const auto shards = graph.options.shards;
    const auto home = blockIdx.x % shards;
    if (graph.options.counter) {
        // A ticket proposes a task, never ownership. A parent may still be
        // waiting, so retain the readiness check and bounded fallback scan.
        const auto ticket = atomicAdd(&graph.counters->ticket, 1ULL);
        offset = static_cast<unsigned>(ticket % graph.count);
        ++attempts;
        if (reserve(graph, offset, claim)) return claim;
        if (++offset == graph.count) offset = 0;
    }
    for (unsigned i = 0; !graph.options.counter && i < (shards > 1 ? 2u : 1u); ++i) {
        unsigned id;
        const auto queue = i ? (home + 1 + offset % (shards - 1)) % shards : home;
        if (!graph.rings[queue].pop(id)) continue;
        ++attempts;
        if (reserve(graph, id, claim)) {
            if (i) atomicAdd(&graph.counters->stats.steals, 1ULL);
            return claim;
        }
    }
    // The graph is authoritative. Even a disabled or perpetually full hint
    // ring cannot hide a ready node, including an unfinished split parent.
    atomicAdd(&graph.counters->stats.scans, 1ULL);
    for (unsigned visited = 0; visited < graph.count; ++visited) {
        const auto id = offset;
        if (++offset == graph.count) offset = 0;
        ++attempts;
        if (reserve(graph, id, claim)) return claim;
    }
    return claim;
}

__device__ void complete(GraphView graph, Claim claim) {
    auto& task = graph.states[claim.task];
    if (claim.tile < graph.tasks[claim.task].end) atomicAdd(&graph.counters->stats.tiles, 1ULL);
    // The last decrement acquires every helper's writes after its block
    // barrier. Only that helper may publish Done and release outgoing edges.
    const auto old = Atomic<Word>(task.left).fetch_sub(1, memory_order_acq_rel);
    if (!old) fail(graph, 2);
    if (old != 1) return;
    if (graph.options.delay) {
        __nanosleep((claim.task * 2654435761u + blockIdx.x + 1) % graph.options.delay);
    }
    if (graph.options.audit) {
        if (atomicAdd(&task.completions, 1u)) fail(graph, 3);
        task.marker = published_marker;
    }
    Atomic<unsigned>(task.state).store(Done, memory_order_release);
    for (auto i = graph.first_edge[claim.task]; i < graph.first_edge[claim.task + 1]; ++i) {
        const auto child = graph.successors[i];
        auto& successor = graph.states[child];
        // Acquiring prior decrements carries all producer payloads through
        // the last edge into the single release that makes this task ready.
        const auto prior = Atomic<unsigned>(successor.pending).fetch_sub(1, memory_order_acq_rel);
        if (!prior) fail(graph, 4);
        if (prior == 1) {
            Atomic<unsigned>(successor.state).store(Ready, memory_order_release);
            hint(graph, child);
        }
    }
    atomicAdd(&graph.counters->stats.completed, 1ULL);
    Atomic<unsigned>(graph.counters->unfinished).fetch_sub(1, memory_order_acq_rel);
}

__global__ void execute_tasks(Expansion work, GraphView graph) {
    __shared__ Claim claim;
    unsigned offset = blockIdx.x % graph.count;
    Word attempts = 0;
    for (;;) {
        if (!threadIdx.x) claim = find_work(graph, offset, attempts);
        __syncthreads();
        if (claim.exit) {
            // Count attempted reservations locally so profiling does not add
            // a competing global atomic at every task-state probe.
            if (!threadIdx.x) atomicAdd(&graph.counters->stats.claims, attempts);
            return;
        }
        if (claim.valid && claim.tile < graph.tasks[claim.task].end) {
            expand_tile(work, claim.tile, graph.options.tile_size);
        }
        __syncthreads();
        if (!threadIdx.x) {
            if (claim.valid) complete(graph, claim);
            else __nanosleep(128);
        }
        // All lanes must finish using the old claim before the next broadcast.
        __syncthreads();
    }
}
} // namespace

unsigned graph_occupancy(unsigned threads) {
    validate_expansion_threads(threads);
    int device, sms, active;
    check(cudaGetDevice(&device), "get graph device");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "read graph SM count");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, execute_tasks,
          static_cast<int>(threads), 0), "query graph occupancy");
    if (sms <= 0 || active <= 0) throw std::runtime_error("no resident graph blocks");
    return static_cast<unsigned>(sms) * static_cast<unsigned>(active);
}

void launch_graph(const Expansion& work, GraphView graph, const Stream& stream) {
    execute_tasks<<<graph.options.workers, graph.options.threads, 0, stream.get()>>>(work, graph);
    check(cudaGetLastError(), "launch dependency workers");
}
} // namespace warpdb::cuda

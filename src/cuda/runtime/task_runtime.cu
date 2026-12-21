#include "task_state.cuh"
#include "arena.cuh"
#include "resources.cuh"

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

namespace warpdb::cuda {
namespace {

using Ids = std::vector<unsigned>;

void validate(const TaskGraph& graph, std::uint64_t tiles, const GraphOptions& options) {
    validate_expansion_threads(options.threads);
    if (options.counter && options.capacity) {
        throw std::invalid_argument("global counter must run with hints disabled");
    }
    // The grid must be launchable. Limit the number of ring descriptors
    // independently of their capacity, even when hints are disabled.
    if (!options.workers || !options.shards || options.shards > 1024) {
        throw std::invalid_argument("invalid graph worker or shard count");
    }
    if (options.workers > std::numeric_limits<int>::max()) {
        throw std::length_error("graph worker count exceeds CUDA grid capacity");
    }

    // TaskGraph is mutable. Check its offsets before following any edge,
    // then repeat the planner's ownership and cycle checks on those edges.
    const auto n = graph.tasks.size();
    const auto& offsets = graph.first_edge;
    if (n > std::numeric_limits<unsigned>::max() || offsets.size() != n + 1 ||
        offsets.front() != 0 || offsets.back() != graph.successors.size() ||
        !std::is_sorted(offsets.begin(), offsets.end())) {
        throw std::invalid_argument("invalid task graph offsets");
    }
    std::vector<std::pair<unsigned, unsigned>> edges;
    edges.reserve(graph.successors.size());
    for (unsigned from = 0; from < n; ++from) {
        for (unsigned e = offsets[from]; e < offsets[from + 1]; ++e) {
            edges.emplace_back(from, graph.successors[e]);
        }
    }
    const auto checked = make_graph(graph.tasks, edges, tiles);
    if (checked.indegree != graph.indegree || checked.successors != graph.successors ||
        checked.first_edge != offsets) {
        throw std::invalid_argument("inconsistent task graph adjacency or indegrees");
    }
}

void reverse_edges(const TaskGraph& graph, Ids& first, Ids& parents) {
    // Only audit runs pay for reverse edges. Each consumer can then inspect
    // its predecessors' publication markers after acquiring readiness.
    first.resize(graph.tasks.size() + 1);
    std::partial_sum(graph.indegree.begin(), graph.indegree.end(), first.begin() + 1);
    parents.resize(graph.successors.size());
    auto cursor = first;
    for (unsigned from = 0; from < graph.tasks.size(); ++from) {
        for (unsigned e = graph.first_edge[from]; e < graph.first_edge[from + 1]; ++e) {
            parents[cursor[graph.successors[e]]++] = from;
        }
    }
}

template <typename T>
T* upload(const std::vector<T>& values, Arena& arena, const Stream& stream) {
    if (values.empty()) return nullptr;
    auto* device = arena.allocate<T>(values.size());
    check(cudaMemcpyAsync(device, values.data(), values.size() * sizeof(T),
                          cudaMemcpyHostToDevice, stream.get()), "upload graph metadata");
    return device;
}

void check_completion(const Counters& result, const std::vector<TaskState>& states,
                      std::uint64_t tiles, bool audit) {
    // No partial aggregate may be consumed after an abort or a lost tile.
    if (result.error || result.unfinished || result.stats.completed != states.size() ||
        result.stats.tiles != tiles) {
        throw std::runtime_error("graph completion failed, error=" + std::to_string(result.error) +
                                 " unfinished=" + std::to_string(result.unfinished) +
                                 " completed=" + std::to_string(result.stats.completed) +
                                 " tiles=" + std::to_string(result.stats.tiles));
    }
    if (!audit) return;
    for (std::size_t i = 0; i < states.size(); ++i) {
        const auto& state = states[i];
        if (state.state != Done || state.completions != 1 || state.marker != published_marker) {
            throw std::runtime_error("invalid completion for task " + std::to_string(i));
        }
    }
}

} // namespace

GraphStats run_graph(const Expansion& work, const TaskGraph& graph, const GraphOptions& options,
                     Arena& arena, const Stream& stream, float* kernel_ms) {
    // A final partial tile still needs an owner. Avoid rounding by addition,
    // which can wrap for a terminal match count near UINT64_MAX.
    if (!options.tile_size) throw std::invalid_argument("tile size must be positive");
    const auto tiles = work.total / options.tile_size + (work.total % options.tile_size != 0);
    validate(graph, tiles, options);
    if (kernel_ms) *kernel_ms = 0;
    if (graph.tasks.empty()) return {};

    const auto count = static_cast<unsigned>(graph.tasks.size());
    std::vector<TaskState> states(count);
    for (unsigned i = 0; i < count; ++i) {
        const auto [begin, end] = graph.tasks[i];
        const auto pending = graph.indegree[i];
        // Roots start ready for the fallback scan. A zero-width barrier
        // still owes one completion to its successors.
        states[i] = {pending ? Waiting : Ready, pending, begin,
                     std::max<std::uint64_t>(1, end - begin), 0, 0};
    }
    Ids first_parent, parents;
    if (options.audit) reverse_edges(graph, first_parent, parents);
    std::vector<HintRing> rings;
    rings.reserve(options.shards);
    Counters result{{}, count, 0};
    try {
        for (unsigned i = 0; i < options.shards; ++i) {
            rings.push_back(make_ring(options.capacity, arena, stream));
        }
        GraphView view{options, count, upload(graph.tasks, arena, stream), upload(states, arena, stream),
                       upload(graph.first_edge, arena, stream), upload(graph.successors, arena, stream),
                       upload(first_parent, arena, stream), upload(parents, arena, stream),
                       upload(rings, arena, stream), arena.allocate<Counters>(1)};
        check(cudaMemcpyAsync(view.counters, &result, sizeof(result), cudaMemcpyHostToDevice,
                              stream.get()), "initialize graph counters");
        // The diagnostic interval excludes metadata uploads and counter reads.
        // Normal query launches allocate no timing events.
        std::optional<Event> start, stop;
        if (kernel_ms) {
            start.emplace();
            stop.emplace();
            start->record(stream);
        }
        launch_graph(work, view, stream);
        if (kernel_ms) stop->record(stream);
        check(cudaMemcpyAsync(&result, view.counters, sizeof(result), cudaMemcpyDeviceToHost,
                              stream.get()), "read graph counters");
        if (options.audit) {
            check(cudaMemcpyAsync(states.data(), view.states, states.size() * sizeof(TaskState),
                                  cudaMemcpyDeviceToHost, stream.get()), "read task completions");
        }
        stream.wait();
        if (kernel_ms) *kernel_ms = stop->elapsed_since(*start);
    } catch (...) {
        // Drain all pending reads and writes before the host vectors expire.
        cudaStreamSynchronize(stream.get());
        throw;
    }
    check_completion(result, states, tiles, options.audit);
    return result.stats;
}

} // namespace warpdb::cuda

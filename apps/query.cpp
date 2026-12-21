#include "options.hpp"
#include "rows.hpp"
#ifdef WARPDB_CUDA
#include "engine/gpu.hpp"
#endif

#include <fstream>

namespace {
using namespace warpdb;

#ifdef WARPDB_CUDA
struct Variant {
    Mode mode;
    std::string_view name;
};

std::vector<Variant> variants(const Options& options) {
    const auto backend = options.backend;
    const auto policy = options.policy.value_or("tiles");
    // Each override must affect a requested mode. In all-mode verification,
    // worker counts apply only to modes with adjustable grids.
    if (options.policy && backend != "direct") {
        throw std::invalid_argument("--policy requires --backend direct");
    }
    if (options.tile_size && (policy == "rows" || !*options.tile_size)) {
        throw std::invalid_argument("--tile-size requires tiled execution and a positive size");
    }
    const bool adjustable = backend == "persistent" || backend == "tasks" ||
                            backend == "all" || policy == "grid-stride";
    if (options.workers && (!*options.workers || !adjustable)) {
        throw std::invalid_argument("--workers requires a positive grid-stride, tasks or persistent count");
    }
    if (backend == "all") {
        if (!options.verify) throw std::invalid_argument("--backend all requires --verify");
        return {{Mode::Rows, "rows"}, {Mode::Tiles, "tiles"}, {Mode::GridStride, "grid-stride"},
                {Mode::Graph, "graph"}, {Mode::Persistent, "persistent"}, {Mode::Tasks, "tasks"}};
    }
    if (backend == "tasks") return {{Mode::Tasks, backend}};
    if (backend == "graph") return {{Mode::Graph, backend}};
    if (backend == "persistent") return {{Mode::Persistent, backend}};
    if (backend != "direct") throw std::invalid_argument("unknown backend " + std::string(backend));
    if (policy == "tiles") return {{Mode::Tiles, policy}};
    if (policy == "rows") return {{Mode::Rows, policy}};
    if (policy == "grid-stride") return {{Mode::GridStride, policy}};
    throw std::invalid_argument("unknown policy " + std::string(policy));
}
#endif

QueryResult run(const Dataset& data, const Options& options) {
    if (options.backend == "cpu") return execute(data, options.plan);
#ifdef WARPDB_CUDA
    const auto modes = variants(options);
    std::vector<Group> expected;
    QueryResult result;
    if (options.verify) expected = execute(data, options.plan).rows;
    for (const auto& [mode, name] : modes) {
        GpuOptions gpu;
        gpu.mode = mode;
        gpu.budget_bytes = options.budget_bytes.value_or(0);
        if (mode != Mode::Rows && options.tile_size) gpu.tile_size = *options.tile_size;
        if (mode == Mode::GridStride || mode == Mode::Persistent || mode == Mode::Tasks) {
            gpu.workers = options.workers.value_or(0);
        }
        result = options.stream ? execute_streamed(data, options.plan, gpu)
                                : execute_gpu(data, options.plan, gpu);
        if (options.verify && result.rows != expected) {
            throw std::runtime_error(std::string(name) + " disagrees with CPU reference");
        }
    }
    // Publish one GPU result only after every requested mode has passed.
    return result;
#else
    throw std::invalid_argument("only --backend cpu is available in this build");
#endif
}

void write_stats(const Dataset& data, const Options& options, const ExecutionStats& s) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(*options.stats);
    out << R"({"trades":)" << data.trades.size() << R"(,"labels":)" << data.labels.size()
        << R"(,"input_bytes":)" << 32 * data.trades.size() + 8 * data.labels.size()
        << R"(,"selected":)" << s.selected << R"(,"matches":)" << s.matches
        << R"(,"groups":)" << s.groups << R"(,"batches":)" << s.batches
        << R"(,"scratch_bytes":)" << s.scratch_bytes
        << R"(,"peak_bytes":)" << s.peak_bytes << R"(,"requested_bytes":)" << s.requested_bytes
        << R"(,"reserved_bytes":)" << s.reserved_bytes
        << R"(,"budget_bytes":)" << options.budget_bytes.value_or(0) << "}\n";
    out.close();
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        const auto data = options.fixture == "trades-small"
            ? trades_small()
            : join_skew(options.distribution.value_or(Distribution::Uniform), options.seed);
        const auto result = run(data, options);
        if (options.stats) write_stats(data, options, result.stats);
        print_rows(result.rows);
    } catch (const std::exception& error) {
        std::cerr << "query: " << error.what() << '\n';
        return 1;
    }
}

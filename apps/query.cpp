#include "engine/cpu.hpp"
#include "engine/fixtures.hpp"
#ifdef WARPDB_CUDA
#include "engine/gpu.hpp"
#endif

#include <charconv>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace {
using namespace warpdb;

struct Options {
    std::string_view fixture = "trades-small";
    std::optional<Distribution> distribution;
    std::optional<std::uint64_t> seed;
    TurnoverPlan plan;
    std::string_view backend = "cpu";
    std::optional<std::string_view> policy;
    std::optional<unsigned> workers;
    std::optional<unsigned> tile_size;
    std::optional<std::size_t> budget_bytes;
    bool verify = false;
};

template <typename T>
T number(std::string_view text) {
    T result;
    const auto end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, result);
    if (error != std::errc{} || ptr != end) {
        throw std::invalid_argument("expected unsigned integer, got " + std::string(text));
    }
    return result;
}

Distribution distribution(std::string_view text) {
    if (text == "uniform") return Distribution::Uniform;
    if (text == "concentrated") return Distribution::Concentrated;
    if (text == "single-key") return Distribution::SingleKey;
    throw std::invalid_argument("expected uniform, concentrated or single-key");
}

Options parse(int argc, char** argv) {
    Options options;
    std::set<std::string_view> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        // Do not let a later flag silently override a forced configuration.
        if (!seen.insert(key).second) {
            throw std::invalid_argument("duplicate option " + std::string(key));
        }
        if (key == "--verify") {
            options.verify = true;
            continue;
        }
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + std::string(key));
        const std::string_view value = argv[++i];
        if (key == "--fixture") options.fixture = value;
        else if (key == "--distribution") options.distribution = distribution(value);
        else if (key == "--shuffle-seed") options.seed = number<std::uint64_t>(value);
        else if (key == "--limit") options.plan.limit = number<std::uint64_t>(value);
        else if (key == "--backend") options.backend = value;
        else if (key == "--policy") options.policy = value;
        else if (key == "--workers") options.workers = number<unsigned>(value);
        else if (key == "--tile-size") options.tile_size = number<unsigned>(value);
        else if (key == "--device-budget-bytes") options.budget_bytes = number<std::size_t>(value);
        else throw std::invalid_argument("unknown option " + std::string(key));
    }
    if (options.fixture != "trades-small" && options.fixture != "join-skew") {
        throw std::invalid_argument("expected trades-small or join-skew");
    }
    if (options.fixture == "trades-small" && (options.seed || options.distribution)) {
        throw std::invalid_argument("distribution and shuffle seed require join-skew");
    }
    if (options.backend == "cpu" && (options.verify || options.budget_bytes || options.policy ||
                                     options.workers || options.tile_size)) {
        throw std::invalid_argument("verification and GPU settings require a GPU backend");
    }
    return options;
}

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

std::vector<Group> run(const Dataset& data, const Options& options) {
    if (options.backend == "cpu") return execute(data, options.plan).rows;
#ifdef WARPDB_CUDA
    const auto modes = variants(options);
    std::vector<Group> expected, rows;
    if (options.verify) expected = execute(data, options.plan).rows;
    for (const auto& [mode, name] : modes) {
        GpuOptions gpu;
        gpu.mode = mode;
        gpu.budget_bytes = options.budget_bytes.value_or(0);
        if (mode != Mode::Rows && options.tile_size) gpu.tile_size = *options.tile_size;
        if (mode == Mode::GridStride || mode == Mode::Persistent || mode == Mode::Tasks) {
            gpu.workers = options.workers.value_or(0);
        }
        rows = execute_gpu(data, options.plan, gpu).rows;
        if (options.verify && rows != expected) {
            throw std::runtime_error(std::string(name) + " disagrees with CPU reference");
        }
    }
    // Publish one GPU result only after every requested mode has passed.
    return rows;
#else
    throw std::invalid_argument("only --backend cpu is available in this build");
#endif
}

void print_rows(const std::vector<Group>& rows) {
    std::cout << '[';
    for (const auto& row : rows) {
        if (&row != &rows.front()) std::cout << ',';
        std::cout << R"({"portfolio_id":)" << row.portfolio_id
                  << R"(,"turnover":)" << row.turnover
                  << R"(,"matches":)" << row.matches << '}';
    }
    std::cout << "]\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        const auto data = options.fixture == "trades-small"
            ? trades_small()
            : join_skew(options.distribution.value_or(Distribution::Uniform), options.seed);
        print_rows(run(data, options));
    } catch (const std::exception& error) {
        std::cerr << "query: " << error.what() << '\n';
        return 1;
    }
}

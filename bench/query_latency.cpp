#include "engine/fixtures.hpp"
#include "engine/gpu.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using namespace warpdb;
using Clock = std::chrono::steady_clock;
constexpr unsigned seed = 42;
constexpr int warmups = 5;
constexpr int samples = 30;

struct Configuration {
    Mode mode;
    const char* name;
    const char* backend;
    const char* policy;
};

constexpr Configuration modes[] = {
    {Mode::Rows, "rows", "direct", "rows"},
    {Mode::Tiles, "tiles", "direct", "tiles"},
    {Mode::Graph, "graph", "graph", "tiles"},
    {Mode::GridStride, "grid-stride", "direct", "grid-stride"},
    {Mode::Persistent, "persistent", "persistent", "counter"},
    {Mode::Tasks, "tasks", "tasks", "hints"},
};

std::string checksum(const Dataset& data) {
    // FNV-1a covers row order as well as values. Encode each table length
    // and its columns in schema order, using fixed-width little-endian words.
    std::uint64_t hash = 14695981039346656037ULL;
    auto append = [&](auto value) {
        auto bits = static_cast<std::uint64_t>(value);
        for (std::size_t i = 0; i < sizeof(value); ++i) {
            hash = (hash ^ (bits & 255u)) * 1099511628211ULL;
            bits >>= 8;
        }
    };
    const auto& [trades, labels] = data;
    append(trades.size());
    for (auto value : trades.trade_id) append(value);
    for (auto value : trades.symbol_id) append(value);
    for (auto value : trades.ts) append(value);
    for (auto value : trades.price_ticks) append(value);
    for (auto value : trades.qty) append(value);
    append(labels.size());
    for (auto value : labels.symbol_id) append(value);
    for (auto value : labels.portfolio_id) append(value);
    std::ostringstream result;
    result << std::hex << std::setfill('0') << std::setw(16) << hash;
    return result.str();
}

struct Input {
    const char* distribution;
    bool shuffled;
    const Dataset& data;
    std::string digest;
    QueryResult reference;
};

void record(const Input& input, const Configuration& config, const char* phase,
            int iteration, double elapsed, bool verified) {
    std::cout << "{\"query_id\":\"E1\",\"distribution\":\"" << input.distribution
              << "\",\"shuffled\":" << input.shuffled << ",\"seed\":" << seed
              << ",\"input_checksum\":\"" << input.digest << "\",\"input_rows\":"
              << input.data.trades.size() << ",\"build_rows\":" << input.data.labels.size()
              << ",\"matches\":" << input.reference.offsets.back()
              << ",\"mode\":\"" << config.name << "\",\"backend\":\"" << config.backend
              << "\",\"policy\":\"" << config.policy << "\",\"phase\":\"" << phase
              << "\",\"iteration\":" << iteration << ",\"end_to_end_ms\":" << elapsed
              << ",\"verified\":" << verified << ",\"status\":\""
              << (verified ? "ok" : "failed") << "\"}\n";
}

void measure(const Input& input, const Configuration& config, const char* phase,
             int iteration, bool publish) {
    const GpuOptions options{.mode = config.mode, .tile_size = 4096};
    // The inputs already exist on the host. Include allocation, transfers, graph
    // setup and synchronization through host-readable rows. Verify after stopping.
    const auto begin = Clock::now();
    try {
        const auto result = execute_gpu(input.data, {}, options);
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - begin);
        if (result.rows != input.reference.rows) throw std::runtime_error("E1 result mismatch");
        if (publish) record(input, config, phase, iteration, elapsed.count(), true);
    } catch (...) {
        // Retain failures even during warmup so an incomplete run cannot look successful.
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - begin);
        record(input, config, phase, iteration, elapsed.count(), false);
        throw;
    }
}

void benchmark(Distribution distribution, const char* name, bool shuffled) {
    const auto data = join_skew(distribution, shuffled ? std::optional{seed} : std::nullopt);
    const Input input{name, shuffled, data, checksum(data), execute(data)};
    if (input.reference.offsets.back() != 1'048'576 || input.reference.rows.size() != 10) {
        throw std::runtime_error("unexpected E1 reference cardinality");
    }
    std::mt19937_64 random(seed);
    auto order = std::to_array(modes);
    auto round = [&](const char* phase, int iteration, bool publish) {
        std::shuffle(order.begin(), order.end(), random);
        for (const auto& config : order) measure(input, config, phase, iteration, publish);
    };
    // Cold means first call per configuration in this process. Five warmups
    // isolate first-use costs and interleaving spreads drift over all modes.
    round("cold", -1, true);
    for (int i = 0; i < warmups; ++i) round("warmup", i, false);
    for (int i = 0; i < samples; ++i) round("measured", i, true);
}
} // namespace

int main() {
    std::cout << std::boolalpha << std::setprecision(12);
    try {
        for (bool shuffled : {false, true}) {
            benchmark(Distribution::Uniform, "uniform", shuffled);
            benchmark(Distribution::Concentrated, "concentrated", shuffled);
            benchmark(Distribution::SingleKey, "single-key", shuffled);
        }
    } catch (const std::exception& error) {
        std::cerr << "device=0 query=E1 stage=latency error=" << error.what() << '\n';
        return 1;
    }
}

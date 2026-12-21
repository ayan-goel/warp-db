#include "arena.cuh"
#include "engine/fixtures.hpp"
#include "schedule.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace warpdb;
using namespace warpdb::cuda;
using Clock = std::chrono::steady_clock;

constexpr unsigned seed = 42;
constexpr std::size_t portfolios = 1024;
constexpr int warmups = 5;
constexpr int samples = 30;

struct Case {
    Distribution distribution;
    const char* name;
    std::uint64_t fanout;
};

struct Run {
    Mode mode;
    const char* name;
    std::optional<Schedule> schedule{};
    double setup_ms{};
};

Expansion prepare(const Dataset& data, const Case& input, Arena& arena, const Stream& stream) {
    data.validate();
    const auto selected = select_trades(data.trades, {}, arena, stream);
    const auto ranges = probe_labels(data, selected, arena, stream);
    const auto groups = prepare_groups(data.labels, arena, stream);
    if (selected.count != 65'536 || groups.size != portfolios) {
        throw std::runtime_error("unexpected E1 shape");
    }

    // The totals are identical across distributions. Check the actual fanout
    // before timing so a wrong join cannot masquerade as a faster workload.
    std::vector<std::uint64_t> offsets(selected.count + 1);
    std::array<std::int32_t, portfolios> keys;
    check(cudaMemcpyAsync(offsets.data(), ranges.offsets, offsets.size() * sizeof(offsets[0]),
                          cudaMemcpyDeviceToHost, stream.get()), "read E1 offsets");
    check(cudaMemcpyAsync(keys.data(), groups.keys, sizeof(keys), cudaMemcpyDeviceToHost,
                          stream.get()), "read E1 portfolio IDs");
    stream.wait();
    for (std::size_t i = 0; i < portfolios; ++i) {
        if (keys[i] != static_cast<std::int32_t>(i)) throw std::runtime_error("unexpected E1 portfolio");
    }
    std::uint64_t total = 0;
    for (std::size_t row = 0; row < selected.count; ++row) {
        if (offsets[row] != total) throw std::runtime_error("incorrect E1 fanout");
        const auto key = static_cast<std::uint64_t>(data.trades.symbol_id[row]);
        if (key < 1'048'576 / input.fanout) total += input.fanout;
    }
    if (total != 1'048'576 || offsets.back() != total) throw std::runtime_error("wrong total");
    return {selected, ranges, groups, total};
}

void verify(const Groups& groups, const Stream& stream) {
    // E1 has unit contributions. Validate every group, including the 1,014
    // hidden by the query limit, without allocating or sorting device scratch.
    std::array<unsigned long long, portfolios> sums, counts;
    check(cudaMemcpyAsync(sums.data(), groups.sums, sizeof(sums), cudaMemcpyDeviceToHost,
                          stream.get()), "read E1 sums");
    check(cudaMemcpyAsync(counts.data(), groups.matches, sizeof(counts), cudaMemcpyDeviceToHost,
                          stream.get()), "read E1 counts");
    stream.wait();
    for (std::size_t i = 0; i < portfolios; ++i) {
        if (counts[i] != 1024 || sums[i] != 1024) throw std::runtime_error("E1 result mismatch");
    }
}

void benchmark(const Case& input, bool shuffled) {
    const auto data = join_skew(input.distribution, shuffled ? std::optional{seed} : std::nullopt);
    Stream stream;
    std::size_t free, capacity;
    check(cudaMemGetInfo(&free, &capacity), "query E1 memory");
    // A 256 MiB cap leaves room for graph setup outside this fixed-size arena.
    Arena arena(std::min<std::size_t>(default_device_budget(free), 256u << 20));
    const auto work = prepare(data, input, arena, stream);
    Run runs[] = {{Mode::Rows, "rows"}, {Mode::Tiles, "tiles"}, {Mode::Graph, "graph"},
                  {Mode::GridStride, "grid-stride"}, {Mode::Persistent, "persistent"}};
    for (auto& run : runs) {
        const GpuOptions options{.mode = run.mode, .tile_size = 4096};
        const auto begin = Clock::now();
        run.schedule.emplace(work, options, arena, stream);
        run.setup_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }

    Event start, stop;
    std::mt19937_64 random(seed);
    std::array order{0u, 1u, 2u, 3u, 4u};
    // Five verified warmups absorb first-use costs. Shuffle within each round
    // to spread thermal drift across modes while keeping 30 matched samples.
    for (int iteration = -warmups; iteration < samples; ++iteration) {
        std::shuffle(order.begin(), order.end(), random);
        for (auto i : order) {
            auto& run = runs[i];
            for (auto* buffer : {work.groups.sums, work.groups.matches}) {
                check(cudaMemsetAsync(buffer, 0, portfolios * sizeof(*buffer), stream.get()),
                      "reset E1 aggregates");
            }
            // The interval includes the persistent cursor reset. Shared input
            // preparation, aggregate clearing and result transfers stay outside.
            start.record(stream);
            run.schedule->submit(stream);
            stop.record(stream);
            verify(work.groups, stream);
            if (iteration < 0) continue;
            const float ms = stop.elapsed_since(start);
            if (!std::isfinite(ms) || ms < 0) throw std::runtime_error("invalid expansion time");
            std::cout << "{\"distribution\":\"" << input.name << "\",\"shuffled\":" << shuffled
                      << ",\"seed\":" << seed << ",\"mode\":\"" << run.name
                      << "\",\"iteration\":" << iteration << ",\"device_ms\":" << ms
                      << ",\"setup_ms\":" << run.setup_ms << ",\"matches\":" << work.total
                      << ",\"peak_device_bytes\":" << arena.peak_bytes() << ",\"verified\":true}\n";
        }
    }
}
} // namespace

int main() {
    constexpr Case inputs[] = {{Distribution::Uniform, "uniform", 16},
                               {Distribution::Concentrated, "concentrated", 1024},
                               {Distribution::SingleKey, "single-key", 1'048'576}};
    std::cout << std::boolalpha << std::setprecision(9);
    for (const auto& input : inputs) {
        for (bool shuffled : {false, true}) {
            try {
                benchmark(input, shuffled);
            } catch (const std::exception& error) {
                std::cerr << "device=0 query=E1 stage=expansion distribution=" << input.name
                          << " shuffled=" << shuffled << " error=" << error.what() << '\n';
                return 1;
            }
        }
    }
}

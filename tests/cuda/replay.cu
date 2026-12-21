#include "arena.cuh"
#include "engine/fixtures.hpp"
#include "schedule.cuh"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace warpdb;
using namespace warpdb::cuda;

void check_limits(Arena& arena, const Stream& stream) {
    for (auto size : {0u, 64u, 129u, 512u}) {
        try {
            Schedule invalid({}, GpuOptions{.threads = size}, arena, stream);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("accepted invalid thread count");
    }
    for (auto mode : {Mode::Graph, Mode::Tiles, Mode::Rows}) {
        try {
            Schedule invalid({}, GpuOptions{.mode = mode, .workers = 1}, arena, stream);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("fixed grid ignored explicit worker count");
    }
    // A single worker still needs one terminal claim beyond the last valid tile.
    Expansion oversized{};
    oversized.total = std::numeric_limits<std::uint64_t>::max();
    const GpuOptions options{.mode = Mode::Persistent, .tile_size = 1, .workers = 1};
    try {
        Schedule invalid(oversized, options, arena, stream);
    } catch (const std::overflow_error&) {
        return;
    }
    throw std::runtime_error("accepted wrapping tile cursor");
}

void replay(const GpuOptions& options, unsigned repeats, Arena& arena, const Stream& stream) {
    arena.reset(stream);
    Schedule empty({}, options, arena, stream);
    empty.submit(stream);

    auto data = trades_small();
    // Cross a block boundary within a tile and split the same run across several tiles.
    data.labels.symbol_id.insert(data.labels.symbol_id.end(), 257, 10);
    data.labels.portfolio_id.insert(data.labels.portfolio_id.end(), 257, 7);
    const auto selected = select_trades(data.trades, {}, arena, stream);
    const auto ranges = probe_labels(data, selected, arena, stream);
    const auto groups = prepare_groups(data.labels, arena, stream);
    std::uint64_t total;
    check(cudaMemcpyAsync(&total, ranges.offsets + selected.count, sizeof(total),
                          cudaMemcpyDeviceToHost, stream.get()), "read expansion size");
    stream.wait();
    if (!total || total != execute(data).offsets.back()) throw std::runtime_error("match count");
    auto* pairs = arena.allocate<Pair>(total);
    Schedule schedule({selected, ranges, groups, total, pairs}, options, arena, stream);
    std::vector<Pair> actual(total);
    std::vector<std::int64_t> turnover(selected.count);
    for (unsigned pass = 0; pass < repeats; ++pass) {
        // Change only payload values. The captured pointers, counts and join keys stay fixed.
        data.trades.price_ticks[0] = 120 - 100 * static_cast<std::int64_t>(pass);
        const auto expected = execute(data, {}, JoinStrategy::NestedLoop, true);
        if (expected.selected.size() != selected.count) throw std::runtime_error("selected count");
        for (std::size_t i = 0; i < turnover.size(); ++i) {
            const auto row = expected.selected[i];
            turnover[i] = data.trades.price_ticks[row] * data.trades.qty[row];
        }
        check(cudaMemcpyAsync(selected.turnover, turnover.data(), turnover.size() * sizeof(turnover[0]),
                              cudaMemcpyHostToDevice, stream.get()), "replace turnover");

        // Poison every destination. Aggregates start at zero, while every pair slot
        // must be overwritten by expansion so a missing tile cannot reuse a prior pair.
        const auto bytes = groups.size * sizeof(*groups.sums);
        for (auto* buffer : {groups.sums, groups.matches}) {
            check(cudaMemsetAsync(buffer, 0xa5, bytes, stream.get()), "poison aggregate");
            check(cudaMemsetAsync(buffer, 0, bytes, stream.get()), "zero aggregate");
        }
        check(cudaMemsetAsync(pairs, 0xa5, total * sizeof(Pair), stream.get()), "poison pairs");
        schedule.submit(stream);
        check(cudaMemcpyAsync(actual.data(), pairs, total * sizeof(Pair),
                              cudaMemcpyDeviceToHost, stream.get()), "read replay pairs");
        stream.wait();
        if (actual != expected.pairs) throw std::runtime_error("replay pair mismatch");
        if (finish_groups(groups, 10, arena, stream) != expected.rows) {
            throw std::runtime_error("replay group mismatch");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) {
        std::cerr << "usage: " << argv[0] << " [--quick]\n";
        return 1;
    }
    GpuOptions options;
    try {
        Stream stream;
        Arena arena(64 << 20);
        check_limits(arena, stream);
        for (auto threads : {128u, 256u}) {
            options.threads = threads;
            options.tile_size = threads + 1;
            for (auto mode : {Mode::Rows, Mode::Tiles, Mode::Graph, Mode::GridStride, Mode::Persistent}) {
                options.mode = mode;
                for (auto blocks : {0u, 1u}) {
                    if (blocks && mode != Mode::GridStride && mode != Mode::Persistent) continue;
                    options.workers = blocks;
                    replay(options, quick ? 2 : 6, arena, stream);
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "device=0 query=replay stage=expansion mode=" << static_cast<int>(options.mode)
                  << " workers=" << options.workers << " threads=" << options.threads
                  << " error=" << e.what() << '\n';
        return 1;
    }
}

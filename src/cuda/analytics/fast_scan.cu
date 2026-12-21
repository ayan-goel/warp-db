#include "columns.cuh"
#include "fast_scan_codec.cuh"
#include "prepared.hpp"

#include <algorithm>
#include <cub/block/block_reduce.cuh>

namespace warpdb::analytics {
namespace {
using scan::Tile;
constexpr unsigned chunk_tiles = 2048;
constexpr unsigned chunk_rows = chunk_tiles * scan::width;

__global__ void scan_tiles(const Tile* tiles, unsigned count, Word* total) {
    Word sum = 0;
    const unsigned lane = threadIdx.x;
    for (unsigned t = blockIdx.x; t * scan::width + lane < count; t += gridDim.x) {
        const unsigned fields = tiles[t].fields[lane];
        const unsigned date = (tiles[t].year_month_day_high[lane] << 4) | (fields >> 28);
        const unsigned qty = (fields >> 18) & 63u;
        const unsigned pct = (fields >> 24) & 15u;
        // 1994 occupies the third fixed-width year. No qualifying rows
        // or contributions are selected during host encoding.
        if (date >= 2 * scan::days_per_year && date < 3 * scan::days_per_year &&
            qty < 24 && pct >= 5 && pct <= 7) {
            sum += (fields & 0x3ffffu) * qty * pct;
        }
    }
    using Block = cub::BlockReduce<Word, scan::width>;
    __shared__ Block::TempStorage temp;
    const auto subtotal = Block(temp).Sum(sum);
    if (lane == 0) atomicAdd(total, subtotal);
}

struct ReleasePinned {
    void operator()(Tile* p) const { cudaFreeHost(p); }
};

class FastScan final : public Prepared {
public:
    FastScan(LineItems lines, bool resident, unsigned tile_count, unsigned capacity)
        : rows_(static_cast<unsigned>(lines.size)), slots_(capacity), sums_(2) {
        const auto bytes = tile_count * sizeof(Tile);
        Tile* input{};
        check(cudaMallocHost(&input, bytes), "allocate fast scan input");
        host_.reset(input);
        scan::encode(lines, input, max_price);
        if (resident) {
            check(cudaMemcpyAsync(slots_.data(), input, bytes, cudaMemcpyHostToDevice,
                                  streams_[0].get()), "register fast scan input");
            streams_[0].wait();
            host_.reset();
        } else if (rows_ > chunk_rows) {
            check(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming), "create scan dependency");
        }
    }

    ~FastScan() override {
        if (done_) cudaEventDestroy(done_);
    }

    int execute(void* out, std::size_t bytes) override {
        if (!out || bytes < sizeof(std::int64_t)) throw std::invalid_argument("invalid scan output");
        Word partials[2]{};
        try {
            const unsigned step = host_ ? chunk_rows : rows_;
            unsigned slot = 0;
            for (unsigned start = 0; start < rows_; start += step) {
                submit(start, std::min(step, rows_ - start), slot);
                slot ^= 1u;
            }
            // Join both producers before the sole host read. Stream order
            // alone suffices when all work fits in the first slot.
            if (done_) {
                check(cudaEventRecord(done_, streams_[1].get()), "record second scan completion");
                check(cudaStreamWaitEvent(streams_[0].get(), done_, 0), "join scan streams");
            }
            check(cudaMemcpyAsync(partials, sums_.data(), (done_ ? 2 : 1) * sizeof(Word),
                                  cudaMemcpyDeviceToHost, streams_[0].get()), "read scan sum");
            streams_[0].wait();
        } catch (...) {
            // Neither the caller's stack nor a staging slot may be reused
            // while an earlier copy or kernel still references it.
            for (auto& stream : streams_) cudaStreamSynchronize(stream.get());
            throw;
        }
        *static_cast<std::int64_t*>(out) = static_cast<std::int64_t>(partials[0] + partials[1]);
        return 1;
    }

private:
    void submit(unsigned start, unsigned count, unsigned slot) {
        const auto stream = streams_[slot].get();
        auto* sum = sums_.data() + slot;
        if (start < 2 * chunk_rows) {
            check(cudaMemsetAsync(sum, 0, sizeof(Word), stream), "reset scan partial");
        }
        const unsigned tiles = (count + scan::width - 1) / scan::width;
        auto* dest = slots_.data() + slot * chunk_tiles;
        if (host_) {
            // Each nonblocking stream owns its slot. Its upload can overlap
            // the other slot's kernel without overwriting in-flight input.
            check(cudaMemcpyAsync(dest, host_.get() + start / scan::width, tiles * sizeof(Tile),
                                  cudaMemcpyHostToDevice, stream), "upload fast scan chunk");
        }
        // Grid-stride accumulation bounds global atomic traffic at one
        // update per block while keeping enough blocks for several T4 waves.
        scan_tiles<<<std::min(tiles, 1024u), scan::width, 0, stream>>>(dest, count, sum);
        check(cudaGetLastError(), "launch fast scan");
    }

    unsigned rows_;
    Stream streams_[2];
    cuda::DeviceBuffer<Tile> slots_;
    cuda::DeviceBuffer<Word> sums_;
    std::unique_ptr<Tile, ReleasePinned> host_;
    cudaEvent_t done_{};
};
} // namespace

Plan prepare_fast_scan(LineItems lines, bool resident) {
    validate(lines.size, {lines.ship_date, lines.price_cents, lines.discount_pct, lines.quantity});
    if (!lines.size) throw std::invalid_argument("empty fast scan input");
    const auto tiles = static_cast<unsigned>((lines.size + scan::width - 1) / scan::width);
    // Both paths stage the snapshot during preparation. Enforce the same
    // page-lock limit even when registration releases the host copy.
    if (tiles * sizeof(Tile) > (256ull << 20)) throw std::length_error("pinned scan exceeds 256 MiB");
    const auto capacity = resident ? tiles : std::min(tiles, 2 * chunk_tiles);
    budget(capacity * sizeof(Tile) + 2 * sizeof(Word), 0);
    return std::make_unique<FastScan>(lines, resident, tiles, capacity);
}
} // namespace warpdb::analytics

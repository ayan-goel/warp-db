#include "window_tape.hpp"
#include "market_pack.hpp"
#include "price_kernels.cuh"

#include <cstring>

namespace warpdb::analytics {
namespace {
using window::PriceImage;
using window::Segment;
using Word = unsigned long long;

struct FreeHost {
    void operator()(unsigned char* p) const noexcept { cudaFreeHost(p); }
};

std::size_t payload(const PriceImage& data) {
    const auto& image = data.image;
    std::size_t bytes = image.labels.size() * sizeof(std::uint16_t);
    for (const auto& b : image.buckets)
        bytes += b.words.size() * sizeof(Word) + b.segments.size() * sizeof(Segment);
    for (const auto& ticks : data.ticks) bytes += ticks.size();
    return bytes;
}

struct Tile {
    unsigned first, count;
    std::size_t end;
};
} // namespace

struct WindowTape::State {
    unsigned symbols, groups, fanout, n;
    bool direct, prices;
    cuda::Stream compute, uploads;
    cuda::Event free, ready;
    cuda::DeviceBuffer<unsigned char> buffer;
    cuda::DeviceBuffer<Word> sums;
    std::unique_ptr<unsigned char, FreeHost> host;
    std::vector<Tile> tiles;
    const Segment* segments;
    const Word* words;
    const std::uint16_t* labels;

    State(const Tape& tape, const PriceImage& data, bool resident, bool prune, bool fuse,
          std::size_t* sizes, bool by_price)
        : symbols(tape.symbols()), groups(tape.portfolios()), fanout(data.image.fanout),
          n(static_cast<unsigned>(data.image.buckets[1].segments.size())), direct(fuse), prices(by_price),
          buffer(payload(data)), sums(2 * (groups + (direct ? 0 : symbols))) {
        const auto& image = data.image;
        unsigned char* p{};
        cuda::check(cudaMallocHost(&p, buffer.bytes()), "allocate time partitions");
        host.reset(p);
        // Both formats store the entire snapshot. Bucket one holds the
        // selected interval and forms a transferable prefix with the labels.
        std::size_t cursor = 0;
        auto append = [&](const auto& values) {
            const auto start = cursor;
            const auto bytes = values.size() * sizeof(values.front());
            if (bytes) std::memcpy(p + cursor, values.data(), bytes);
            cursor += bytes;
            return buffer.data() + start;
        };
        const auto& active = image.buckets[1];
        segments = reinterpret_cast<const Segment*>(append(active.segments));
        words = reinterpret_cast<const Word*>(append(active.words));
        labels = reinterpret_cast<const std::uint16_t*>(append(image.labels));
        const auto prefix = cursor;
        for (const auto& b : image.buckets) {
            if (&b == &active) continue;
            append(b.segments);
            append(b.words);
        }
        // Exact ticks remain available in the snapshot. The bucket itself
        // determines membership, so its sidecar need not cross PCIe on replay.
        for (const auto& ticks : data.ticks) append(ticks);
        if (sizes) {
            sizes[0] = cursor;
            sizes[1] = prefix;
        }
        if (resident) {
            cuda::check(cudaMemcpy(buffer.data(), p, cursor, cudaMemcpyHostToDevice), "load time partitions");
            host.reset();
            return;
        }
        // Each split ends on a word boundary. Submit complete segments
        // together so a later upload can overlap the preceding reduction.
        const auto end = prune ? prefix : cursor;
        if (direct || !n) {
            tiles.push_back({0, n, end});
            return;
        }
        for (unsigned first = 0; first < n;) {
            unsigned next = first + 1;
            while (next < n && active.segments[next].first - active.segments[first].first < (1u << 18))
                ++next;
            const auto stop = next == n ? end : n * sizeof(Segment) + active.segments[next].first * sizeof(Word);
            tiles.push_back({first, next - first, stop});
            first = next;
        }
    }

    ~State() {
        cudaStreamSynchronize(compute.get());
        cudaStreamSynchronize(uploads.get());
    }
};

WindowTape::WindowTape(const Tape& tape, bool resident, bool prune, bool direct, std::size_t* sizes,
                       WindowLayout layout) {
    auto data = layout == WindowLayout::time ? PriceImage{window::encode(tape), {}}
              : layout == WindowLayout::price ? window::encode_prices(tape)
              : window::encode_market(tape, layout == WindowLayout::sorted_market);
    state_ = std::make_unique<State>(tape, data, resident, prune, direct, sizes, layout != WindowLayout::time);
}
WindowTape::~WindowTape() = default;
cudaStream_t WindowTape::stream() const { return state_->compute.get(); }
unsigned long long* WindowTape::totals() const { return state_->sums.data(); }

void WindowTape::enqueue() {
    auto& s = *state_;
    auto* scratch = totals() + 2 * s.groups;
    cuda::check(cudaMemsetAsync(totals(), 0, s.sums.bytes(), stream()), "clear time partition totals");
    const auto reduce = s.prices ? window::reduce_prices : window::reduce_segments;
    if (!s.host) {
        reduce(s.words, s.segments, s.n, s.labels, s.fanout, s.symbols, s.groups,
               scratch, totals(), stream(), s.direct);
        if (!s.direct && s.n)
            window::join_labels(s.labels, s.fanout, s.symbols, s.groups, scratch, totals(), stream());
        return;
    }
    // Join the auxiliary upload stream into the graph before capture ends.
    s.free.record(s.compute);
    cuda::check(cudaStreamWaitEvent(s.uploads.get(), s.free.get(), 0), "start window upload");
    std::size_t start = 0;
    for (const auto& tile : s.tiles) {
        cuda::check(cudaMemcpyAsync(s.buffer.data() + start, s.host.get() + start, tile.end - start,
                                    cudaMemcpyHostToDevice, s.uploads.get()), "upload time partition");
        s.ready.record(s.uploads);
        cuda::check(cudaStreamWaitEvent(stream(), s.ready.get(), 0), "wait for complete segments");
        reduce(s.words, s.segments + tile.first, tile.count, s.labels, s.fanout,
               s.symbols, s.groups, scratch, totals(), stream(), s.direct);
        start = tile.end;
    }
    if (!s.direct && s.n)
        window::join_labels(s.labels, s.fanout, s.symbols, s.groups, scratch, totals(), stream());
}
} // namespace warpdb::analytics

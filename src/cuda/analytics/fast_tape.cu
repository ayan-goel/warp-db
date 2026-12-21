#include "fast_tape.hpp"
#include "fast_tape_delta.cuh"
#include "fast_tape_grouped.cuh"
#include "arena_layout.hpp"

namespace warpdb::analytics {
namespace fast {
using cuda::check;

__global__ void by_symbol(const Word* trades, unsigned n, std::int64_t epoch,
                          Word* totals, unsigned symbols) {
    const unsigned i = blockIdx.x * width + threadIdx.x;
    if (i >= n) return;
    const auto row = trades[i];
    const auto ts = epoch + static_cast<std::int64_t>(row >> 48);
    if (ts < 100 || ts >= 110) return;
    const unsigned id = row & 65535;
    const unsigned qty = (row >> 16) & 4095;
    const unsigned price = (row >> 28) & 1048575;
    atomicAdd(totals + id, static_cast<Word>(price) * qty);
    atomicAdd(totals + symbols + id, 1ULL);
}

__global__ void by_portfolio(const unsigned* labels, unsigned n, const Word* source,
                             unsigned symbols, Word* out, unsigned groups) {
    const unsigned i = blockIdx.x * width + threadIdx.x;
    if (i >= n) return;
    const unsigned pair = labels[i], id = pair & 65535, group = pair >> 16;
    const auto count = source[symbols + id];
    if (!count) return;
    // Every physical label applies the complete symbol partial once.
    atomicAdd(out + group, source[id]);
    atomicAdd(out + groups + group, count);
}

struct Unlock {
    void operator()(void* p) const noexcept { cudaFreeHost(p); }
};

template<typename T>
std::unique_ptr<T, Unlock> pinned(std::size_t bytes) {
    T* p{};
    check(cudaMallocHost(&p, bytes), "allocate compact tape staging");
    return std::unique_ptr<T, Unlock>(p);
}

Shape admitted(const Tape& tape, bool resident, bool grouped) {
    if (grouped && !resident) throw std::invalid_argument("grouped trades require resident storage");
    const auto s = shape(tape);
    std::size_t remaining, total;
    check(cudaMemGetInfo(&remaining, &total), "compact tape capacity");
    const auto scratch = 2ull * (s.symbols + s.groups) * sizeof(Word)
                       + 2ull * top * blocks(s.groups) * sizeof(unsigned) + sizeof(Result);
    const auto directory = grouped ? segment_capacity(s) * sizeof(Segment) : 0;
    if (s.bytes() + scratch + directory > cuda::default_device_budget(remaining)) {
        throw std::length_error("compact tape exceeds device budget");
    }
    return s;
}
} // namespace fast

struct FastTape::State {
    using Word = fast::Word;
    fast::Shape s;
    unsigned fanout{};
    cuda::Stream compute, uploads;
    cuda::Event free, ready;
    cuda::DeviceBuffer<Word> trades, sums;
    cuda::DeviceBuffer<unsigned> labels, temp;
    cuda::DeviceBuffer<fast::Result> result{1};
    std::unique_ptr<Word, fast::Unlock> input;
    std::unique_ptr<fast::Result, fast::Unlock> output;

    std::unique_ptr<fast::Grouped> grouping;

    State(const Tape& tape, bool resident, bool grouped)
        : s(fast::admitted(tape, resident, grouped)), trades(s.trades),
          sums(2 * (s.symbols + s.groups)),
          labels(s.labels), temp(2 * fast::top * fast::blocks(s.groups)),
          input(fast::pinned<Word>(s.bytes())), output(fast::pinned<fast::Result>(result.bytes())) {
        if (!resident) fanout = fast::delta_pack(tape, s, input.get(), label_input());
        if (grouped) {
            grouping = std::make_unique<fast::Grouped>(
                fast::pack_grouped(tape, s, input.get(), label_input()), compute);
        } else if (!fanout) {
            fast::pack(tape, s, input.get(), label_input());
        }
        if (resident) {
            cuda::check(cudaMemcpy(trades.data(), input.get(), trades.bytes(), cudaMemcpyHostToDevice),
                        "load compact trades");
            cuda::check(cudaMemcpy(labels.data(), label_input(), labels.bytes(), cudaMemcpyHostToDevice),
                        "load compact labels");
            input.reset();
        }
    }

    ~State() {
        // Drain both streams before releasing pinned storage after an error
        // or a collective in which only the root downloads the final result.
        cudaStreamSynchronize(compute.get());
        cudaStreamSynchronize(uploads.get());
    }

    unsigned* label_input() { return reinterpret_cast<unsigned*>(input.get() + s.trades); }

    void upload(void* dest, const void* src, std::size_t bytes) {
        cuda::check(cudaMemcpyAsync(dest, src, bytes, cudaMemcpyHostToDevice, uploads.get()),
                    "upload compact batch");
        ready.record(uploads);
        cuda::check(cudaStreamWaitEvent(compute.get(), ready.get(), 0), "wait for compact batch");
    }
};

FastTape::FastTape(const Tape& tape, bool resident, bool grouped)
    : state_(std::make_unique<State>(tape, resident, grouped)) {}
FastTape::~FastTape() = default;
cudaStream_t FastTape::stream() const { return state_->compute.get(); }
unsigned long long* FastTape::totals() const { return state_->sums.data() + 2 * state_->s.symbols; }

void FastTape::enqueue() {
    auto& st = *state_;
    const auto s = st.s;
    if (st.input) {
        // Prevent a subsequent call overwriting columns still in use. Each
        // chunk's copy can overlap the preceding chunk's aggregation.
        st.free.record(st.compute);
        cuda::check(cudaStreamWaitEvent(st.uploads.get(), st.free.get(), 0), "wait for compact input");
    }
    cuda::check(cudaMemsetAsync(st.sums.data(), 0, st.sums.bytes(), stream()), "clear compact totals");
    if (st.fanout) return fast::enqueue_delta(st, totals());
    if (st.grouping) {
        st.grouping->enqueue(st.trades.data(), s, st.sums.data(), stream());
    } else {
        for (unsigned offset = 0; offset < s.trades;) {
            const auto n = st.input ? std::min(fast::batch, s.trades - offset) : s.trades;
            auto* chunk = st.trades.data() + offset;
            if (st.input) st.upload(chunk, st.input.get() + offset, n * sizeof(fast::Word));
            fast::by_symbol<<<fast::blocks(n), fast::width, 0, stream()>>>(
                chunk, n, s.epoch, st.sums.data(), s.symbols);
            cuda::check(cudaGetLastError(), "aggregate compact trades");
            offset += n;
        }
    }
    if (st.input) st.upload(st.labels.data(), st.label_input(), st.labels.bytes());
    fast::by_portfolio<<<fast::blocks(s.labels), fast::width, 0, stream()>>>(
        st.labels.data(), s.labels, st.sums.data(), s.symbols, totals(), s.groups);
    cuda::check(cudaGetLastError(), "aggregate compact labels");
}

int FastTape::finish(Group* out) {
    if (!out) throw std::invalid_argument("missing fast tape output");
    auto& st = *state_;
    fast::select(totals(), st.s.groups, st.temp.data(), st.result.data(), stream());
    cuda::check(cudaMemcpyAsync(st.output.get(), st.result.data(), st.result.bytes(),
                                cudaMemcpyDeviceToHost, stream()), "download compact winners");
    st.compute.wait();
    const auto& result = *st.output;
    int n = 0;
    while (n < static_cast<int>(fast::top) && result.ids[n] != fast::absent) {
        out[n] = {static_cast<std::int32_t>(result.ids[n]), static_cast<std::int64_t>(result.sums[n]),
                  result.counts[n]};
        ++n;
    }
    return n;
}

int FastTape::execute(void* output, std::size_t bytes) {
    if (!output || bytes < fast::top * sizeof(Group)) throw std::invalid_argument("short tape output");
    enqueue();
    return finish(static_cast<Group*>(output));
}

Plan prepare_fast_tape(const Tape& tape, bool resident) {
    return std::make_unique<FastTape>(tape, resident);
}

Plan prepare_grouped_tape(const Tape& tape, bool resident) {
    return std::make_unique<FastTape>(tape, resident, true);
}
} // namespace warpdb::analytics

#pragma once

#include "fast_tape_delta.hpp"
#include "fast_tape_top.cuh"

namespace warpdb::analytics::fast {
__global__ void aggregate_delta(const unsigned* base, const unsigned* fields,
                                unsigned n, std::int64_t epoch, Word* sums, unsigned symbols) {
    const unsigned i = blockIdx.x * width + threadIdx.x;
    if (i >= n) return;
    const auto row = fields[i];
    const auto ts = epoch + static_cast<std::int64_t>(row >> 26);
    if (ts < 100 || ts >= 110) return;
    const unsigned id = row & 65535;
    const unsigned qty = (row >> 16) & 1023;
    const auto* offsets = reinterpret_cast<const unsigned char*>(fields + n);
    const unsigned price = base[id] + offsets[i];
    atomicAdd(sums + id, static_cast<Word>(price) * qty);
    atomicAdd(sums + symbols + id, 1ULL);
}

__global__ void assign_delta(const std::uint16_t* portfolios, unsigned n, unsigned fanout,
                             const Word* source, unsigned symbols, Word* out, unsigned groups) {
    const unsigned i = blockIdx.x * width + threadIdx.x;
    if (i >= n) return;
    // The preparation check proves exactly fanout consecutive labels per
    // symbol. Each duplicate still adds the complete partial independently.
    const unsigned id = i / fanout;
    const auto count = source[symbols + id];
    if (!count) return;
    const unsigned group = portfolios[i];
    atomicAdd(out + group, source[id]);
    atomicAdd(out + groups + group, count);
}

template<class State>
void enqueue_delta(State& st, Word* totals) {
    const auto s = st.s;
    auto* device = reinterpret_cast<unsigned char*>(st.trades.data());
    auto* host = reinterpret_cast<unsigned char*>(st.input.get());
    const auto* base = reinterpret_cast<const unsigned*>(device);
    // Fold the minima into the first upload. Every call transfers all
    // dictionaries, all price offsets and every label in the snapshot.
    std::size_t start = 0, fields = sizeof(unsigned) * s.symbols;
    for (unsigned i = 0; i < s.trades; i += batch) {
        const auto n = std::min(batch, s.trades - i);
        const auto end = fields + 5ull * n;
        st.upload(device + start, host + start, end - start);
        aggregate_delta<<<blocks(n), width, 0, st.compute.get()>>>(
            base, reinterpret_cast<const unsigned*>(device + fields), n, s.epoch, st.sums.data(), s.symbols);
        cuda::check(cudaGetLastError(), "aggregate delta trades");
        start = fields = end;
    }
    st.upload(st.labels.data(), st.label_input(), sizeof(std::uint16_t) * s.labels);
    assign_delta<<<blocks(s.labels), width, 0, st.compute.get()>>>(
        reinterpret_cast<const std::uint16_t*>(st.labels.data()), s.labels, st.fanout,
        st.sums.data(), s.symbols, totals, s.groups);
    cuda::check(cudaGetLastError(), "aggregate delta labels");
}
} // namespace warpdb::analytics::fast

#include "prepared.hpp"
#include "fast_orders_rank.cuh"

#include <algorithm>
#include <array>

namespace warpdb::analytics::orders_fast {

__global__ void join_buyers(Packed input, State state, unsigned n) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto row = input.orders[i];
    state.eligible[i] = (row & date_mask) < cutoff && input.segments[row >> date_bits] == 1;
    state.totals[i] = 0;
    if (i == 0) *state.count = 0;
}

__global__ void add_lines(const Word* lines, State state, unsigned n) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Word row = lines[i];
    const unsigned id = row & order_mask;
    if ((row >> 51) <= cutoff || !state.eligible[id]) return;
    const Word price = (row >> order_bits) & 0xffffffu;
    const Word discount = (row >> 44) & 127u;
    const Word value = price * (100 - discount);

    // One marker bit distinguishes a matching zero from an empty sum.
    // The signed revenue bound leaves room in an unsigned 64-bit word.
    // Only the first zero-to-nonzero transition appends this order.
    auto* slot = state.totals + id;
    const Word prior = value ? atomicAdd(slot, value << 1) : atomicOr(slot, 1ull);
    if (!prior) state.live[atomicAdd(state.count, 1u)] = id;
}

struct FreePinned {
    void operator()(std::uint8_t* ptr) const { cudaFreeHost(ptr); }
};

class Query final : public Prepared {
public:
    Query(Customers customers, Orders orders, LineItems lines, bool resident)
        : shape(customers, orders, lines),
          priorities(orders.priority, orders.priority + orders.size),
          memory(budget(shape.bytes + 13ull * shape.orders + sizeof(unsigned)
                        + 2ull * blocks(shape.orders) * top * sizeof(Winner), 7)),
          input(memory.allocate<std::uint8_t>(shape.bytes), shape),
          state{memory.allocate<std::uint8_t>(shape.orders), memory.allocate<Word>(shape.orders),
                memory.allocate<unsigned>(shape.orders), memory.allocate<unsigned>(1)},
          a(memory.allocate<Winner>(blocks(shape.orders) * top)),
          b(memory.allocate<Winner>(blocks(shape.orders) * top)) {
        std::uint8_t* ptr{};
        check(cudaMallocHost(&ptr, shape.bytes), "allocate fast Q3 staging");
        staging.reset(ptr);
        Packed(ptr, shape).fill(shape, customers, orders, lines);
        if (resident) {
            check(cudaMemcpyAsync(input.data, ptr, shape.bytes, cudaMemcpyHostToDevice, copy.get()),
                  "register fast Q3 snapshot");
            copy.wait();
            staging.reset();
        }
    }

    ~Query() override {
        // Failure can interrupt a chunk sequence. Drain both streams before
        // releasing the host page locks or recycling any device storage.
        cudaStreamSynchronize(copy.get());
        cudaStreamSynchronize(compute.get());
    }

    int execute(void* output, std::size_t bytes) override {
        if (!output || bytes < top * sizeof(Revenue)) throw std::invalid_argument("short fast Q3 output");
        if (failed) throw std::runtime_error("failed fast Q3 handle");
        failed = true;
        if (staging) upload(0, shape.header);
        join_buyers<<<blocks(shape.orders), threads, 0, compute.get()>>>(input, state, shape.orders);
        check(cudaGetLastError(), "join fast Q3 buyers");

        // Independent destinations let upload of one 2 MiB slice overlap
        // the previous slice's aggregation. Resident data needs one launch.
        const unsigned chunk = staging ? 262144u : shape.lines;
        for (unsigned pos = 0; pos < shape.lines; pos += chunk) {
            const auto n = std::min(chunk, shape.lines - pos);
            if (staging) upload(shape.header + pos * sizeof(Word), n * sizeof(Word));
            add_lines<<<blocks(n), threads, 0, compute.get()>>>(input.lines + pos, state, n);
            check(cudaGetLastError(), "aggregate fast Q3 items");
        }

        auto* winners = rank(state, input, shape.orders, a, b, compute);
        std::array<Winner, top> rows{};
        check(cudaMemcpyAsync(rows.data(), winners, sizeof(rows), cudaMemcpyDeviceToHost, compute.get()),
              "return fast Q3 results");
        compute.wait();
        failed = false;
        auto* out = static_cast<Revenue*>(output);
        int count = 0;
        for (const auto& row : rows) {
            if (row.id == order_mask + 1) break;
            out[count++] = {static_cast<Key>(row.id), decode_date(row.date),
                            priorities.at(row.id), static_cast<std::int64_t>(row.amount)};
        }
        return count;
    }

private:
    void upload(std::size_t offset, std::size_t bytes) {
        check(cudaMemcpyAsync(input.data + offset, staging.get() + offset, bytes,
                              cudaMemcpyHostToDevice, copy.get()), "stream fast Q3 columns");
        ready.record(copy);
        check(cudaStreamWaitEvent(compute.get(), ready.get(), 0), "wait for fast Q3 input");
    }

    Shape shape;
    std::vector<Key> priorities;
    Stream compute, copy;
    cuda::Event ready;
    Arena memory;
    Packed input;
    State state;
    Winner *a, *b;
    std::unique_ptr<std::uint8_t, FreePinned> staging;
    bool failed{};
};
} // namespace warpdb::analytics::orders_fast

namespace warpdb::analytics {
Plan prepare_fast_orders(Customers c, Orders o, LineItems l, bool resident) {
    return std::make_unique<orders_fast::Query>(c, o, l, resident);
}
} // namespace warpdb::analytics

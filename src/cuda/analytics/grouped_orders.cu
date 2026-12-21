#include "prepared.hpp"
#include "grouped_orders_rank.cuh"

#include <array>

namespace warpdb::analytics::grouped {

struct FreePinned {
    void operator()(std::uint8_t* ptr) const { cudaFreeHost(ptr); }
};

class Query final : public Prepared {
public:
    Query(Customers c, Orders o, LineItems l, bool resident)
        : shape(c, o, l), priority(o.priority, o.priority + o.size),
          memory(budget(shape.bytes + 2ull * blocks(o.size) * top * sizeof(Candidate), 3)),
          input(memory.allocate<std::uint8_t>(shape.bytes), shape),
          a(memory.allocate<Candidate>(blocks(o.size) * top)),
          b(memory.allocate<Candidate>(blocks(o.size) * top)) {
        std::uint8_t* ptr{};
        check(cudaMallocHost(&ptr, shape.bytes), "allocate grouped Q3 staging");
        staging.reset(ptr);
        slices = pack(View(ptr, shape), shape, c, o, l);
        if (resident) {
            check(cudaMemcpyAsync(input.dims.data, ptr, shape.bytes, cudaMemcpyHostToDevice, copy.get()),
                  "register grouped Q3 snapshot");
            copy.wait();
            staging.reset();
            slices = {{0, shape.dims.orders, 0, 0}};
        }
    }

    ~Query() override {
        // A failed launch can leave outstanding reads of the host snapshot.
        cudaStreamSynchronize(copy.get());
        cudaStreamSynchronize(compute.get());
    }

    int execute(void* output, std::size_t bytes) override {
        if (!output || bytes < top * sizeof(Revenue)) throw std::invalid_argument("short Q3 output");
        // A failure between slices invalidates the scratch ownership until
        // destruction drains both streams. Refuse to reuse a partial run.
        if (failed) throw std::runtime_error("failed grouped Q3 handle");
        failed = true;
        for (const auto& part : slices) {
            if (part.bytes) upload(part);
            auto* out = a + (part.first / threads) * top;
            aggregate<<<blocks(part.count), threads, 0, compute.get()>>>(input, part.first, part.count, out);
            check(cudaGetLastError(), "aggregate grouped Q3");
        }
        // The last pass always runs, even with fewer than ten orders, to
        // sort the sparse candidates forwarded by the first stage.
        auto* src = a;
        unsigned n = blocks(shape.dims.orders) * top;
        do {
            auto* dst = src == a ? b : a;
            merge<<<blocks(n), threads, 0, compute.get()>>>(src, n, dst);
            check(cudaGetLastError(), "merge grouped Q3");
            src = dst;
            n = blocks(n) * top;
        } while (n > top);

        std::array<Candidate, top> rows{};
        check(cudaMemcpyAsync(rows.data(), src, sizeof(rows), cudaMemcpyDeviceToHost, compute.get()),
              "return grouped Q3 winners");
        compute.wait();
        failed = false;
        auto* out = static_cast<Revenue*>(output);
        int count = 0;
        for (const auto& row : rows) {
            if (row.id == ~0u) break;
            out[count++] = {static_cast<Key>(row.id), orders_fast::decode_date(row.date),
                            priority.at(row.id), static_cast<std::int64_t>(row.amount)};
        }
        return count;
    }

private:
    void upload(const Slice& part) {
        check(cudaMemcpyAsync(input.dims.data + part.offset, staging.get() + part.offset, part.bytes,
                              cudaMemcpyHostToDevice, copy.get()), "stream grouped Q3");
        ready.record(copy);
        check(cudaStreamWaitEvent(compute.get(), ready.get(), 0), "wait for grouped Q3 slice");
    }

    ShapeInfo shape;
    std::vector<Key> priority;
    Stream compute, copy;
    cuda::Event ready;
    Arena memory;
    View input;
    Candidate *a, *b;
    std::unique_ptr<std::uint8_t, FreePinned> staging;
    std::vector<Slice> slices;
    bool failed{};
};
} // namespace warpdb::analytics::grouped

namespace warpdb::analytics {
Plan prepare_grouped_orders(Customers c, Orders o, LineItems l, bool resident) {
    return std::make_unique<grouped::Query>(c, o, l, resident);
}
} // namespace warpdb::analytics

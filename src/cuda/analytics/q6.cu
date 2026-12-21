#include "snapshot.cuh"

#include <cub/block/block_reduce.cuh>

namespace warpdb {
namespace {
using namespace analytics;

struct Scalar {
    Word revenue;
    unsigned invalid;
};

__global__ void filter_reduce(LineItems lines, Scalar* result) {
    const Row i = Row{blockIdx.x} * threads + threadIdx.x;
    Word contribution = 0;
    if (i < lines.size) {
        const auto price = lines.price_cents[i];
        const auto pct = lines.discount_pct[i];
        const auto qty = lines.quantity[i];
        const auto date = lines.ship_date[i];
        if (!valid(price, pct) || qty < 0) {
            atomicExch(&result->invalid, 1u);
        } else if (date >= 19940101 && date < 19950101 && pct >= 5 && pct <= 7 && qty < 24) {
            contribution = static_cast<Word>(price) * pct;
        }
    }

    // Inactive tail lanes contribute zero so the block reduction can use
    // all lanes. One atomic update per block avoids a global selection buffer.
    using Reduce = cub::BlockReduce<Word, threads>;
    __shared__ Reduce::TempStorage scratch;
    const auto sum = Reduce(scratch).Sum(contribution);
    if (!threadIdx.x) atomicAdd(&result->revenue, sum);
}

std::int64_t reduce(LineItems input, Arena& arena, const Stream& stream) {
    auto* result = arena.allocate<Scalar>(1);
    Scalar host{};
    check(cudaMemsetAsync(result, 0, sizeof(Scalar), stream.get()), "clear Q6 result");
    filter_reduce<<<blocks(input.size), threads, 0, stream.get()>>>(input, result);
    check(cudaGetLastError(), "launch Q6 filter and reduction");
    check(cudaMemcpyAsync(&host, result, sizeof(host), cudaMemcpyDeviceToHost, stream.get()),
          "read Q6 result");
    stream.wait();
    if (host.invalid) throw std::invalid_argument("invalid Q6 price, discount or quantity");
    return static_cast<std::int64_t>(host.revenue);
}
} // namespace

std::int64_t q6(LineItems lines) {
    using namespace analytics;
    validate(lines.size, {lines.ship_date, lines.price_cents, lines.discount_pct, lines.quantity});
    if (!lines.size) return 0;
    Stream stream;
    Arena arena(budget(4 * sizeof(Key) * lines.size + sizeof(Scalar), 5));
    try {
        LineItems input{lines.size, nullptr, upload(lines.ship_date, lines.size, arena, stream),
                        upload(lines.price_cents, lines.size, arena, stream),
                        upload(lines.discount_pct, lines.size, arena, stream),
                        upload(lines.quantity, lines.size, arena, stream)};
        return reduce(input, arena, stream);
    } catch (...) {
        // Drain outstanding copies before borrowed Python buffers can be released.
        cudaStreamSynchronize(stream.get());
        throw;
    }
}

analytics::Plan analytics::prepare_q6(LineItems lines, bool resident) {
    validate(lines.size, {lines.ship_date, lines.price_cents, lines.discount_pct, lines.quantity});
    if (!lines.size) throw std::invalid_argument("empty scan snapshot");
    const auto n = lines.size;
    auto plan = std::make_unique<Snapshot>(4 * sizeof(Key) * n, sizeof(Scalar), resident);
    LineItems input{n, nullptr, plan->add(lines.ship_date, n), plan->add(lines.price_cents, n),
                    plan->add(lines.discount_pct, n), plan->add(lines.quantity, n)};
    plan->bind<std::int64_t>(1, [input](Arena& arena, const Stream& stream, std::int64_t* out) {
        *out = reduce(input, arena, stream);
        return 1;
    });
    return plan;
}
} // namespace warpdb

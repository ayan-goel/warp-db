#include "snapshot.cuh"

#include <cub/block/block_reduce.cuh>
#include <algorithm>

namespace warpdb {
namespace {
using namespace analytics;

struct Scalar {
    Word revenue;
    unsigned invalid;
};

struct PackedLines {
    Row size;
    const Word* rows;
    Key first_date;
};

struct Fields {
    Key price, pct, qty, date;
};

__device__ Fields read(LineItems lines, Row i) {
    return {lines.price_cents[i], lines.discount_pct[i], lines.quantity[i], lines.ship_date[i]};
}

__device__ Fields read(PackedLines lines, Row i) {
    const auto row = lines.rows[i];
    return {static_cast<Key>(row >> 32), static_cast<Key>((row >> 8) & 255),
            static_cast<Key>(row & 255), lines.first_date + static_cast<Key>((row >> 16) & 65535)};
}

template<class Input>
__global__ void filter_reduce(Input lines, Scalar* result) {
    const Row i = Row{blockIdx.x} * threads + threadIdx.x;
    Word contribution = 0;
    if (i < lines.size) {
        const auto [price, pct, qty, date] = read(lines, i);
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

template<class Input>
std::int64_t reduce(Input input, Arena& arena, const Stream& stream) {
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

analytics::Plan analytics::prepare_compact(LineItems lines) {
    validate(lines.size, {lines.ship_date, lines.price_cents, lines.discount_pct, lines.quantity});
    if (!lines.size) throw std::invalid_argument("empty compact snapshot");
    const auto first = *std::min_element(lines.ship_date, lines.ship_date + lines.size);
    auto plan = std::make_unique<Snapshot>(lines.size * sizeof(Word), sizeof(Scalar), false);
    const auto* packed = plan->encode<Word>(lines.size, [&](Row i) {
        // Preserve all four fields, including predicate failures. Calendar
        // codes use an exact integer offset, not a difference in days.
        const auto date = static_cast<std::int64_t>(lines.ship_date[i]) - first;
        const auto price = lines.price_cents[i], pct = lines.discount_pct[i], qty = lines.quantity[i];
        if (date > 65535 || qty < 0 || qty > 255 || price < 0 || price > max_price ||
            pct < 0 || pct > 100) {
            throw std::invalid_argument("line outside compact scan domain");
        }
        return (static_cast<Word>(price) << 32) | (static_cast<Word>(date) << 16)
             | (static_cast<Word>(pct) << 8) | static_cast<Word>(qty);
    });
    PackedLines input{lines.size, packed, first};
    plan->bind<std::int64_t>(1, [input](Arena& arena, const Stream& stream, std::int64_t* out) {
        *out = reduce(input, arena, stream);
        return 1;
    });
    return plan;
}
} // namespace warpdb

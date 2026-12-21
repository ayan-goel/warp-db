#include "columns.cuh"

#include <cub/block/block_reduce.cuh>

namespace warpdb {
namespace {
using namespace analytics;
constexpr unsigned limit = 10;

struct Account {
    Word revenue;
    unsigned eligible, zero_seen;
};

struct Candidate {
    std::int64_t revenue;
    Key date, order;
};

struct Answer {
    Candidate rows[limit];
    unsigned invalid;
};

__global__ void join_customers(Customers customers, Orders orders, Account* accounts, Answer* out) {
    const Row i = Row{blockIdx.x} * threads + threadIdx.x;
    if (i >= orders.size) return;
    const Key buyer = orders.customer_id[i];
    // Dense keys turn the join into a gather. Validate every key before
    // indexing, including keys excluded by the date predicate.
    if (buyer < 0 || static_cast<Row>(buyer) >= customers.size) {
        atomicExch(&out->invalid, 1u);
        accounts[i] = {};
        return;
    }
    const bool keep = orders.order_date[i] < 19950315 && customers.segment[buyer] == 1;
    accounts[i] = {0, static_cast<unsigned>(keep), 0};
}

__global__ void join_lines(LineItems lines, Row orders, Account* accounts, Answer* out) {
    const Row i = Row{blockIdx.x} * threads + threadIdx.x;
    if (i >= lines.size) return;
    const auto key = lines.order_id[i];
    const auto price = lines.price_cents[i];
    const auto pct = lines.discount_pct[i];
    if (key < 0 || static_cast<Row>(key) >= orders || !valid(price, pct)) {
        atomicExch(&out->invalid, 1u);
        return;
    }
    if (lines.ship_date[i] <= 19950315 || !accounts[key].eligible) return;

    // Revenue is nonnegative. Only zero contributions need an extra marker
    // to distinguish a legitimate zero-revenue order from an unmatched order.
    const auto amount = static_cast<Word>(price) * (100 - pct);
    if (amount) atomicAdd(&accounts[key].revenue, amount);
    else atomicExch(&accounts[key].zero_seen, 1u);
}

struct Better {
    __device__ Candidate operator()(Candidate a, Candidate b) const {
        if (a.revenue != b.revenue) return a.revenue > b.revenue ? a : b;
        if (a.date != b.date) return a.date < b.date ? a : b;
        return a.order < b.order ? a : b;
    }
};

__global__ void top_orders(const Account* accounts, const Key* dates, const Candidate* input,
                           Row count, Candidate* output) {
    const Row i = Row{blockIdx.x} * threads + threadIdx.x;
    constexpr Candidate empty{-1, 0, -1};
    Candidate candidate = empty;
    if (i < count) {
        if (input) {
            candidate = input[i];
        } else if (accounts[i].revenue || accounts[i].zero_seen) {
            candidate = {static_cast<std::int64_t>(accounts[i].revenue), dates[i], static_cast<Key>(i)};
        }
    }

    // Each order has one complete sum. An order outside its block's top ten
    // already has ten better competitors, so later passes may discard it.
    using Block = cub::BlockReduce<Candidate, threads>;
    __shared__ Block::TempStorage scratch;
    __shared__ Key winner;
    for (unsigned k = 0; k < limit; ++k) {
        const auto best = Block(scratch).Reduce(candidate, Better{});
        if (!threadIdx.x) {
            output[Row{blockIdx.x} * limit + k] = best;
            winner = best.order;
        }
        __syncthreads();
        if (candidate.order == winner) candidate = empty;
        // Every lane must finish reading winner before the next reduction.
        __syncthreads();
    }
}

void rank_orders(const Account* accounts, const Key* dates, Row count, Arena& arena,
                 Answer* answer, const Stream& stream) {
    // Alternate two disjoint buffers. Each pass reduces 256 entries to ten,
    // and the final pass writes directly into the bounded host result slot.
    const auto capacity = Row{blocks(count)} * limit;
    auto* first = arena.scratch<Candidate>(capacity);
    auto* second = arena.scratch<Candidate>(capacity);
    Candidate* input = nullptr;
    for (;;) {
        const auto grid = blocks(count);
        auto* output = grid == 1 ? answer->rows : (input == first ? second : first);
        top_orders<<<grid, threads, 0, stream.get()>>>(accounts, dates, input, count, output);
        check(cudaGetLastError(), "launch Q3 top ten");
        if (grid == 1) return;
        count = Row{grid} * limit;
        input = output;
    }
}
} // namespace

std::vector<Revenue> q3(Customers customers, Orders orders, LineItems lines) {
    using namespace analytics;
    validate(customers.size, {customers.segment});
    validate(orders.size, {orders.customer_id, orders.order_date, orders.priority});
    validate(lines.size, {lines.order_id, lines.ship_date, lines.price_cents, lines.discount_pct});
    if ((!customers.size && orders.size) || (!orders.size && lines.size)) {
        throw std::invalid_argument("Q3 foreign keys have no parent table");
    }
    if (!orders.size) return {};
    const auto columns = customers.size + 2 * orders.size + 4 * lines.size;
    const auto bytes = columns * sizeof(Key) + orders.size * sizeof(Account) + sizeof(Answer)
                     + 2 * Row{blocks(orders.size)} * limit * sizeof(Candidate);
    Stream stream;
    Arena arena(budget(bytes, 11));
    auto* accounts = arena.allocate<Account>(orders.size);
    auto* answer = arena.allocate<Answer>(1);
    Answer host{};
    try {
        check(cudaMemsetAsync(answer, 0, sizeof(Answer), stream.get()), "clear Q3 answer");
        Customers buyers{customers.size, upload(customers.segment, customers.size, arena, stream)};
        Orders purchases{orders.size, upload(orders.customer_id, orders.size, arena, stream),
                         upload(orders.order_date, orders.size, arena, stream), nullptr};
        join_customers<<<blocks(orders.size), threads, 0, stream.get()>>>(buyers, purchases, accounts, answer);
        check(cudaGetLastError(), "launch Q3 customer join");
        if (lines.size) {
            LineItems items{lines.size, upload(lines.order_id, lines.size, arena, stream),
                            upload(lines.ship_date, lines.size, arena, stream),
                            upload(lines.price_cents, lines.size, arena, stream),
                            upload(lines.discount_pct, lines.size, arena, stream), nullptr};
            join_lines<<<blocks(lines.size), threads, 0, stream.get()>>>(items, orders.size, accounts, answer);
            check(cudaGetLastError(), "launch Q3 line join");
        }
        rank_orders(accounts, purchases.order_date, orders.size, arena, answer, stream);
        check(cudaMemcpyAsync(&host, answer, sizeof(host), cudaMemcpyDeviceToHost, stream.get()),
              "read Q3 answer");
        stream.wait();
    } catch (...) {
        // Keep borrowed columns alive until their queued uploads finish.
        cudaStreamSynchronize(stream.get());
        throw;
    }
    if (host.invalid) throw std::invalid_argument("invalid Q3 foreign key, price or discount");

    // Priority is functionally determined by order ID. Gather at most ten
    // host values after ranking to avoid uploading a full unused column.
    std::vector<Revenue> rows;
    rows.reserve(limit);
    for (const auto& item : host.rows) {
        if (item.revenue < 0) break;
        if (static_cast<Row>(item.order) >= orders.size) throw std::runtime_error("invalid Q3 result ID");
        rows.push_back({item.order, item.date, orders.priority[item.order], item.revenue});
    }
    return rows;
}
} // namespace warpdb

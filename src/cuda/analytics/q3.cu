#include "snapshot.cuh"

#include "rank_orders.cuh"

#include <algorithm>

namespace warpdb {
namespace {
using namespace analytics;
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

void validate_join(Customers customers, Orders orders, LineItems lines) {
    validate(customers.size, {customers.segment});
    validate(orders.size, {orders.customer_id, orders.order_date, orders.priority});
    validate(lines.size, {lines.order_id, lines.ship_date, lines.price_cents, lines.discount_pct});
    if ((!customers.size && orders.size) || (!orders.size && lines.size)) {
        throw std::invalid_argument("Q3 foreign keys have no parent table");
    }
}

std::vector<Revenue> execute_join(Customers customers, Orders orders, LineItems lines,
                                  Arena& arena, const Stream& stream, bool borrowed) {
    auto* accounts = arena.allocate<Account>(orders.size);
    auto* answer = arena.allocate<Answer>(1);
    Answer host{};
    check(cudaMemsetAsync(answer, 0, sizeof(Answer), stream.get()), "clear Q3 answer");
    join_customers<<<blocks(orders.size), threads, 0, stream.get()>>>(customers, orders, accounts, answer);
    check(cudaGetLastError(), "launch Q3 customer join");
    if (lines.size) {
        if (borrowed) {
            lines = {lines.size, upload(lines.order_id, lines.size, arena, stream),
                     upload(lines.ship_date, lines.size, arena, stream),
                     upload(lines.price_cents, lines.size, arena, stream),
                     upload(lines.discount_pct, lines.size, arena, stream), nullptr};
        }
        join_lines<<<blocks(lines.size), threads, 0, stream.get()>>>(lines, orders.size, accounts, answer);
        check(cudaGetLastError(), "launch Q3 line join");
    }
    rank_orders(accounts, orders.order_date, orders.size, arena, answer, stream);
    check(cudaMemcpyAsync(&host, answer, sizeof(host), cudaMemcpyDeviceToHost, stream.get()),
          "read Q3 answer");
    stream.wait();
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
} // namespace

std::vector<Revenue> q3(Customers customers, Orders orders, LineItems lines) {
    using namespace analytics;
    validate_join(customers, orders, lines);
    if (!orders.size) return {};
    const auto columns = customers.size + 2 * orders.size + 4 * lines.size;
    const auto bytes = columns * sizeof(Key) + orders.size * sizeof(Account) + sizeof(Answer)
                     + 2 * Row{blocks(orders.size)} * limit * sizeof(Candidate);
    Stream stream;
    Arena arena(budget(bytes, 11));
    try {
        Customers buyers{customers.size, upload(customers.segment, customers.size, arena, stream)};
        Orders purchases{orders.size, upload(orders.customer_id, orders.size, arena, stream),
                         upload(orders.order_date, orders.size, arena, stream), orders.priority};
        return execute_join(buyers, purchases, lines, arena, stream, true);
    } catch (...) {
        // Keep borrowed columns alive until their queued uploads finish.
        cudaStreamSynchronize(stream.get());
        throw;
    }
}

analytics::Plan analytics::prepare_q3(Customers customers, Orders orders, LineItems lines, bool resident) {
    validate_join(customers, orders, lines);
    if (!orders.size) throw std::invalid_argument("empty order snapshot");
    const auto n = orders.size, m = lines.size;
    const auto bytes = (customers.size + 2 * n + 4 * m) * sizeof(Key);
    const auto scratch = n * sizeof(Account) + sizeof(Answer) + 2 * Row{blocks(n)} * limit * sizeof(Candidate);
    auto plan = std::make_unique<Snapshot>(bytes, budget(scratch, 4), resident);
    Customers buyers{customers.size, plan->add(customers.segment, customers.size)};
    Orders purchases{n, plan->add(orders.customer_id, n), plan->add(orders.order_date, n), nullptr};
    LineItems items{m, plan->add(lines.order_id, m), plan->add(lines.ship_date, m),
                    plan->add(lines.price_cents, m), plan->add(lines.discount_pct, m), nullptr};
    // The final gather uses host priority values. Own them even when the
    // original NumPy table has been released or modified by its caller.
    std::vector<Key> priority(orders.priority, orders.priority + n);
    plan->bind<Revenue>(limit, [buyers, purchases, items, priority = std::move(priority)]
                       (Arena& arena, const Stream& stream, Revenue* out) {
        auto view = purchases;
        view.priority = priority.data();
        const auto rows = execute_join(buyers, view, items, arena, stream, false);
        std::copy(rows.begin(), rows.end(), out);
        return static_cast<int>(rows.size());
    });
    return plan;
}
} // namespace warpdb

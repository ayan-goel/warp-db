#include "../../src/cuda/analytics/prepared.hpp"

#include <array>
#include <stdexcept>

namespace {
using namespace warpdb;

void require(bool ok) {
    if (!ok) throw std::runtime_error("prepared query mismatch");
}

void check_orders(bool resident) {
    int segment = 1, zero = 0, date = 19930304, priority = 3;
    int ship[] = {19940504, 19960302}, price[] = {100, 80};
    int discount[] = {6, 0}, ids[] = {0, 0}, qty[] = {2, 3};
    Customers customers{1, &segment};
    Orders orders{1, &zero, &date, &priority};
    LineItems lines{2, ids, ship, price, discount, qty};

    auto compact = analytics::prepare_compact(lines);
    auto scan = analytics::prepare_q6(lines, resident);
    auto join = analytics::prepare_q3(customers, orders, lines, resident);
    // A borrowed pointer surviving preparation would change both answers.
    priority = -1;
    price[0] = price[1] = segment = 0;
    std::array<Revenue, 10> rows{};
    std::int64_t sum{};
    require(execute_prepared(join.get(), rows.data(), sizeof(Revenue)) < 0);
    for (int i = 0; i < 3; ++i) {
        require(compact->execute(&sum, sizeof(sum)) == 1 && sum == 600);
        require(scan->execute(&sum, sizeof(sum)) == 1 && sum == 600);
        require(join->execute(rows.data(), sizeof(rows)) == 1);
        require(rows[0] == Revenue{0, date, 3, 8000});
    }
    analytics::Prepared* bad{};
    qty[1] = 256;
    require(prepare_compact_scan(lines, &bad) < 0 && !bad);
    qty[1] = 255;
    ship[1] = ship[0] + 65536;
    require(prepare_compact_scan(lines, &bad) < 0 && !bad);
    ship[1] = ship[0] + 65535;
    discount[0] = 101;
    require(prepare_compact_scan(lines, &bad) < 0 && !bad);
    auto invalid = analytics::prepare_q6(lines, resident);
    require(execute_prepared(invalid.get(), &sum, sizeof(sum)) < 0);
}

void check_tape(bool resident) {
    analytics::Plan plan, shard;
    {
        Dataset data;
        data.trades = {{0, 1, 2}, {0, 0, 1}, {100, 110, 109}, {7, 2, 0}, {2, 100, 1}};
        data.labels = {{0, 0, 1}, {1, 1, 0}};
        Tape tape(std::move(data), 2, 3);
        plan = analytics::prepare_tape(tape, resident);
        shard = analytics::prepare_partials(tape, resident, 0);
    }
    // The tape and its backing columns have already been destroyed.
    std::array<Group, 10> rows{};
    for (int i = 0; i < 3; ++i) {
        std::array<std::int64_t, 6> totals{};
        require(shard->execute(totals.data(), sizeof(totals)) == 3);
        require(totals == std::array<std::int64_t, 6>{0, 28, 0, 1, 2, 0});
        require(plan->execute(rows.data(), sizeof(rows)) == 2);
        require(rows[0] == Group{1, 28, 2} && rows[1] == Group{0, 0, 1});
    }
}
} // namespace

int main() {
    for (bool resident : {false, true}) {
        check_orders(resident);
        check_tape(resident);
    }
}

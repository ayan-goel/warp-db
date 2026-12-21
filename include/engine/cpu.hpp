#pragma once

#include "engine/columns.hpp"
#include "engine/profile.hpp"

namespace warpdb {

// The reference plan fixes the join and grouping keys. Only the half-open
// timestamp range and positive top-K vary before SQL binding arrives in R3.
struct TurnoverPlan {
    std::int64_t begin = 100;
    std::int64_t end = 110;
    std::uint64_t limit = 10;
};

enum class JoinStrategy { NestedLoop, Indexed };

struct Group {
    std::int32_t portfolio_id;
    std::int64_t turnover;
    std::uint64_t matches;
    bool operator==(const Group&) const = default;
};

struct Pair {
    std::uint64_t trade_row;
    std::uint64_t label_row;
    bool operator==(const Pair&) const = default;
};

struct QueryResult {
    std::vector<Group> rows;
    // These IDs are zero-based input positions, independent of trade_id values.
    std::vector<std::uint64_t> selected;
    std::vector<std::uint64_t> counts;
    std::vector<std::uint64_t> offsets;
    std::vector<Pair> pairs;
    ExecutionStats stats;
};

[[nodiscard]] QueryResult execute(const Dataset& data, const TurnoverPlan& plan = {},
                                  JoinStrategy strategy = JoinStrategy::Indexed,
                                  bool materialize_pairs = false);

} // namespace warpdb

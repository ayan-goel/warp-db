#pragma once

#include "engine/cpu.hpp"

namespace warpdb {

// The registered tape owns a validated, immutable snapshot. Each execution
// still uploads the source columns and recomputes all aggregate state.
class Tape {
public:
    Tape(Dataset data, unsigned symbols, unsigned portfolios);
    const Dataset& data() const { return data_; }
    unsigned symbols() const { return symbols_; }
    unsigned portfolios() const { return portfolios_; }

private:
    Dataset data_;
    unsigned symbols_;
    unsigned portfolios_;
};

[[nodiscard]] std::vector<Group> aggregate_tape(const Tape&, TurnoverPlan, int device = 0,
                                               bool combine_labels = false);
} // namespace warpdb

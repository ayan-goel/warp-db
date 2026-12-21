#pragma once

#include "engine/cpu.hpp"
#include <iostream>

inline void print_rows(const std::vector<warpdb::Group>& rows) {
    std::cout << '[';
    for (const auto& row : rows) {
        if (&row != &rows.front()) std::cout << ',';
        std::cout << R"({"portfolio_id":)" << row.portfolio_id
                  << R"(,"turnover":)" << row.turnover
                  << R"(,"matches":)" << row.matches << '}';
    }
    std::cout << "]\n";
}

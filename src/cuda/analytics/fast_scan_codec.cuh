#pragma once

#include "engine/analytics.hpp"

#include <cstdint>
#include <stdexcept>

namespace warpdb::analytics::scan {

// Separate aligned arrays let consecutive lanes load five bytes per line
// without misaligned word reads or the padding of a per-line struct.
constexpr unsigned width = 256;
constexpr unsigned days_per_year = 12 * 31;
struct Tile {
    std::uint32_t fields[width];
    std::uint8_t year_month_day_high[width];
};
static_assert(sizeof(Tile) == width * 5);

inline unsigned date_code(int date) {
    const int year = date / 10000, month = date / 100 % 100, day = date % 100;
    // Reserve 31 positions per month. Even short months keep their gaps,
    // preserving YYYYMMDD ordering and avoiding a calendar lookup table.
    if (year < 1992 || year > 2002 || month < 1 || month > 12 || day < 1 || day > 31) {
        throw std::invalid_argument("date outside fast scan domain");
    }
    return static_cast<unsigned>(year - 1992) * days_per_year
         + static_cast<unsigned>((month - 1) * 31 + day - 1);
}
static_assert(11 * days_per_year <= 1u << 12);

inline void encode(LineItems lines, Tile* tiles, int max_price) {
    // The last upload includes a whole tile. Initialize unused lanes so
    // padding cannot disclose bytes from another page-locked allocation.
    if (lines.size % width) tiles[lines.size / width] = {};
    for (std::uint64_t i = 0; i < lines.size; ++i) {
        const auto qty = lines.quantity[i], price = lines.price_cents[i], pct = lines.discount_pct[i];
        if (qty < 1 || qty > 63 || pct < 0 || pct > 15 || price < 0 || price > max_price) {
            throw std::invalid_argument("line outside fast scan domain");
        }
        // INVARIANT: multiplying the stored unit price by quantity must
        // reproduce the original cents exactly, including rejected lines.
        const auto unit = static_cast<unsigned>(price / qty);
        if (unit >= (1u << 18) || price % qty != 0) {
            throw std::invalid_argument("line requires the full price representation");
        }
        const auto date = date_code(lines.ship_date[i]);
        auto& tile = tiles[i / width];
        tile.fields[i % width] = unit | (static_cast<unsigned>(qty) << 18)
                               | (static_cast<unsigned>(pct) << 24) | ((date & 15u) << 28);
        tile.year_month_day_high[i % width] = static_cast<std::uint8_t>(date >> 4);
    }
}
} // namespace warpdb::analytics::scan

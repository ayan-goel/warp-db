#pragma once

#include "columns.cuh"

#include <cstring>
#include <vector>

namespace warpdb::analytics::orders_fast {

constexpr unsigned order_bits = 20;
constexpr unsigned order_mask = (1u << order_bits) - 1;
constexpr unsigned date_bits = 13;
constexpr unsigned date_mask = (1u << date_bits) - 1;
constexpr unsigned cutoff = (5u << 9) | (3u << 5) | 15u;
constexpr unsigned top = 10;

// Fixed-width year, month and day fields preserve integer date ordering.
// Reject values outside the encoded domain before narrowing any field.
inline unsigned encode_date(Key code) {
    const int year = code / 10000, month = code / 100 % 100, day = code % 100;
    if (year < 1990 || year > 2005 || month < 1 || month > 12 || day < 1 || day > 31) {
        throw std::invalid_argument("date outside fast Q3 layout");
    }
    return static_cast<unsigned>(((year - 1990) << 9) | (month << 5) | day);
}

inline Key decode_date(unsigned code) {
    return static_cast<Key>((1990 + (code >> 9)) * 10000 + ((code >> 5) & 15) * 100 + (code & 31));
}

struct Shape {
    unsigned customers, orders, lines;
    std::size_t header, bytes;

    Shape(Customers c, Orders o, LineItems l) {
        validate(c.size, {c.segment});
        validate(o.size, {o.customer_id, o.order_date, o.priority});
        validate(l.size, {l.order_id, l.ship_date, l.price_cents, l.discount_pct});
        // INVARIANT: the two dense row IDs must fit their packed bit fields.
        if (!c.size || !o.size || c.size > (1u << 19) || o.size > (1u << order_bits)) {
            throw std::invalid_argument("unsupported fast Q3 dimensions");
        }
        customers = static_cast<unsigned>(c.size);
        orders = static_cast<unsigned>(o.size);
        lines = static_cast<unsigned>(l.size);
        header = (o.size * sizeof(unsigned) + c.size + 7) & ~Row{7};
        bytes = header + l.size * sizeof(Word);
        if (bytes > (256ull << 20)) throw std::length_error("fast Q3 staging exceeds 256 MiB");
    }
};

struct Packed {
    std::uint8_t* data;
    unsigned* orders;
    std::uint8_t* segments;
    Word* lines;

    Packed(std::uint8_t* ptr, const Shape& shape)
        : data(ptr), orders(reinterpret_cast<unsigned*>(ptr)),
          segments(ptr + shape.orders * sizeof(unsigned)),
          lines(reinterpret_cast<Word*>(ptr + shape.header)) {}

    void fill(const Shape& shape, Customers c, Orders o, LineItems l) {
        std::memset(data, 0, shape.header);
        for (unsigned i = 0; i < shape.customers; ++i) {
            const auto segment = static_cast<unsigned>(c.segment[i]);
            if (segment > 255) throw std::invalid_argument("fast Q3 segment overflow");
            segments[i] = static_cast<std::uint8_t>(segment);
        }
        for (unsigned i = 0; i < shape.orders; ++i) {
            const auto buyer = static_cast<unsigned>(o.customer_id[i]);
            if (buyer >= shape.customers) throw std::invalid_argument("invalid customer ID");
            orders[i] = (buyer << date_bits) | encode_date(o.order_date[i]);
        }
        // Keep every physical line. Recompute the predicate, join and
        // unrounded price product on the GPU for each execution.
        for (unsigned i = 0; i < shape.lines; ++i) {
            const auto id = static_cast<unsigned>(l.order_id[i]);
            const auto price = static_cast<unsigned>(l.price_cents[i]);
            const auto discount = static_cast<unsigned>(l.discount_pct[i]);
            if (id >= shape.orders || price > max_price || discount > 100) {
                throw std::invalid_argument("invalid fast Q3 line");
            }
            lines[i] = (Word{encode_date(l.ship_date[i])} << 51) |
                       (Word{discount} << 44) | (Word{price} << order_bits) | id;
        }
    }
};

} // namespace warpdb::analytics::orders_fast

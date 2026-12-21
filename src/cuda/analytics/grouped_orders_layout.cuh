#pragma once

#include "fast_orders_layout.cuh"

#include <algorithm>
#include <numeric>

namespace warpdb::analytics::grouped {

using orders_fast::encode_date;
using orders_fast::Packed;
using orders_fast::Shape;

struct ShapeInfo {
    Shape dims;
    unsigned bases;
    std::size_t header, bytes;

    ShapeInfo(Customers c, Orders o, LineItems l)
        : dims(c, o, {}), bases((dims.orders + 31) / 32),
          header(dims.header + sizeof(unsigned) * bases + dims.orders), bytes(0) {
        validate(l.size, {l.order_id, l.ship_date, l.price_cents, l.discount_pct});
        bytes = header + l.size * 5;
        if (bytes > (256ull << 20)) throw std::length_error("grouped Q3 staging exceeds 256 MiB");
    }
};

struct View {
    Packed dims;
    unsigned* base;
    std::uint8_t *counts, *payload;

    View(std::uint8_t* ptr, const ShapeInfo& shape)
        : dims(ptr, shape.dims), base(reinterpret_cast<unsigned*>(ptr + shape.dims.header)),
          counts(ptr + shape.dims.header + sizeof(unsigned) * shape.bases),
          payload(ptr + shape.header) {}
};

struct Slice {
    unsigned first, count;
    std::size_t offset, bytes;
};

inline void encode_line(std::uint8_t* dst, LineItems l, unsigned i) {
    const auto price = static_cast<unsigned>(l.price_cents[i]);
    const auto pct = static_cast<unsigned>(l.discount_pct[i]);
    const auto date = encode_date(l.ship_date[i]) - (2u << 9);
    // The checked relative year keeps chronological order in 12 bits.
    // An earlier year underflows the unsigned subtraction and is rejected.
    if (price > max_price || pct > 15 || date > 4095) {
        throw std::invalid_argument("grouped Q3 line outside encoding range");
    }
    dst[0] = static_cast<std::uint8_t>(date);
    dst[1] = static_cast<std::uint8_t>((pct << 4) | (date >> 8));
    dst[2] = static_cast<std::uint8_t>(price);
    dst[3] = static_cast<std::uint8_t>(price >> 8);
    dst[4] = static_cast<std::uint8_t>(price >> 16);
}

inline std::vector<Slice> pack(View dst, const ShapeInfo& shape, Customers c, Orders o, LineItems l) {
    dst.dims.fill(shape.dims, c, o, {});
    const auto n = shape.dims.orders;
    std::vector<unsigned> offset(n + 1);
    for (unsigned i = 0; i < l.size; ++i) {
        const auto id = static_cast<unsigned>(l.order_id[i]);
        // INVARIANT: a truncated count would shift every later order in the warp.
        if (id >= n || ++offset[id + 1] > 255) throw std::invalid_argument("invalid grouped order");
    }
    for (unsigned i = 0; i < n; ++i) dst.counts[i] = static_cast<std::uint8_t>(offset[i + 1]);
    std::partial_sum(offset.begin(), offset.end(), offset.begin());
    for (unsigned i = 0; i < shape.bases; ++i) dst.base[i] = offset[i * 32];

    // Boundaries fall between complete orders. Include the dimensions in
    // the first copy, then upload only disjoint ranges of the line payload.
    constexpr unsigned batch = 65536;
    std::vector<Slice> slices;
    std::size_t begin = 0;
    for (unsigned first = 0; first < n; first += batch) {
        const auto count = std::min(batch, n - first);
        const auto end = shape.header + 5u * offset[first + count];
        slices.push_back({first, count, begin, end - begin});
        begin = end;
    }
    for (unsigned i = 0; i < l.size; ++i) {
        const auto id = static_cast<unsigned>(l.order_id[i]);
        encode_line(dst.payload + 5u * offset[id]++, l, i);
    }
    return slices;
}

} // namespace warpdb::analytics::grouped

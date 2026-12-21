#pragma once

#include "engine/columns.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace warpdb::rank_io {
using std::filesystem::path;

template <class T>
T little_endian(T value) {
    if constexpr (std::endian::native == std::endian::big) {
        auto bytes = std::bit_cast<std::array<char, sizeof(T)>>(value);
        std::reverse(bytes.begin(), bytes.end());
        return std::bit_cast<T>(bytes);
    }
    return value;
}

// Wire rows contain only the declared integer fields. A raw struct copy
// would transmit ABI padding between a symbol ID and a timestamp.
template <class... Fields>
void write_row(std::ostream& out, Fields... fields) {
    std::array<char, (sizeof(Fields) + ...)> bytes;
    auto* cursor = bytes.data();
    auto append = [&](auto value) {
        std::memcpy(cursor, &value, sizeof(value));
        cursor += sizeof(value);
    };
    (append(little_endian(fields)), ...);
    out.write(bytes.data(), bytes.size());
}

template <class... Fields>
bool read_row(std::istream& in, Fields&... fields) {
    std::array<char, (sizeof(Fields) + ...)> bytes;
    if (!in.read(bytes.data(), bytes.size())) {
        // A clean boundary permits empty ranks. A partial final row must fail
        // the attempt because silently dropping it changes join multiplicity.
        if (in.eof() && !in.bad() && in.gcount() == 0) return false;
        throw std::runtime_error("unreadable or incomplete shard row");
    }
    const auto* cursor = bytes.data();
    auto extract = [&](auto& value) {
        std::memcpy(&value, cursor, sizeof(value));
        value = little_endian(value);
        cursor += sizeof(value);
    };
    (extract(fields), ...);
    return true;
}

inline Dataset load(const path& directory) {
    std::ifstream trades(directory / "trades.bin", std::ios::binary);
    std::ifstream labels(directory / "labels.bin", std::ios::binary);
    if (!trades || !labels) throw std::runtime_error("cannot open both shard inputs");
    Dataset data;
    auto& [t, l] = data;
    std::int64_t id, ts, price;
    std::int32_t symbol, qty, portfolio;
    while (read_row(trades, id, symbol, ts, price, qty)) {
        t.trade_id.push_back(id);
        t.symbol_id.push_back(symbol);
        t.ts.push_back(ts);
        t.price_ticks.push_back(price);
        t.qty.push_back(qty);
    }
    while (read_row(labels, symbol, portfolio)) {
        l.symbol_id.push_back(symbol);
        l.portfolio_id.push_back(portfolio);
    }
    return data;
}

inline void save(const Dataset& data, const path& directory, const std::string& suffix,
                 unsigned first = 0, unsigned stride = 1) {
    data.validate();
    const auto& [t, l] = data;
    std::ofstream trades(directory / ("trades" + suffix), std::ios::binary);
    std::ofstream labels(directory / ("labels" + suffix), std::ios::binary);
    // Explicit close surfaces deferred write failures before the coordinator
    // accepts a shard as complete and schedules its consumers.
    trades.exceptions(std::ios::failbit | std::ios::badbit);
    labels.exceptions(std::ios::failbit | std::ios::badbit);
    for (std::uint64_t i = first; i < t.size(); i += stride) {
        write_row(trades, t.trade_id[i], t.symbol_id[i], t.ts[i], t.price_ticks[i], t.qty[i]);
    }
    for (std::uint64_t i = first; i < l.size(); i += stride) {
        write_row(labels, l.symbol_id[i], l.portfolio_id[i]);
    }
    trades.close();
    labels.close();
}

} // namespace warpdb::rank_io

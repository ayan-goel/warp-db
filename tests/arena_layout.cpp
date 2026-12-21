#include "../src/cuda/runtime/arena_layout.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace warpdb::cuda;
constexpr auto max_size = std::numeric_limits<std::size_t>::max();

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <typename Error>
void expect_error(auto operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("invalid arena request accepted");
}

void check_budget() {
    static_assert(default_device_budget(0) == 0);
    static_assert(default_device_budget(1) == 0);
    static_assert(default_device_budget(9) == 6);
    static_assert(default_device_budget(101) == 70);
    static_assert(default_device_budget(max_size) == 12'912'720'851'596'686'130ULL);
}

void check_alignment() {
    ArenaLayout arena(136);
    require(arena.reserve<char>(1) == 0, "first allocation");
    arena.reserve<std::uint64_t>(0);
    require(arena.used_bytes() == 1, "empty allocation added padding");
    require(arena.reserve<std::uint64_t>(1) == 128, "second allocation offset");
    require(arena.requested_bytes() == 9 && arena.used_bytes() == 136, "exact fit");
    expect_error<std::length_error>([&] { arena.reserve<char>(1); });
    arena.reset();
    require(arena.used_bytes() == 0 && arena.requested_bytes() == 0, "reset");
    require(arena.reserve<char>(128) == 0, "reset offset");
    require(arena.reserve<char>(1) == 128, "unnecessary padding");
    require(arena.peak_bytes() == 136, "high water mark lost during reset");
}

void check_boundaries() {
    ArenaLayout empty(0);
    empty.reserve<int>(0);
    expect_error<std::length_error>([&] { empty.reserve<char>(1); });

    ArenaLayout short_by_one(135);
    short_by_one.reserve<char>(1);
    expect_error<std::length_error>([&] { short_by_one.reserve<std::uint64_t>(1); });
    require(short_by_one.used_bytes() == 1 && short_by_one.peak_bytes() == 1 &&
                short_by_one.requested_bytes() == 1, "failed request altered state");
    require(short_by_one.reserve<char>(7) == 128, "cannot retry smaller allocation");

    // Exercise address arithmetic at the type limit without reserving physical memory.
    ArenaLayout full(max_size);
    expect_error<std::overflow_error>([&] { full.reserve<std::uint64_t>(max_size / 8 + 1); });
    full.reserve<char>(max_size - 1);
    expect_error<std::length_error>([&] { full.reserve<char>(1); });
    require(full.used_bytes() == max_size - 1, "padding wrapped the offset");
}
} // namespace

int main() {
    try {
        check_budget();
        check_alignment();
        check_boundaries();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

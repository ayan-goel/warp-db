#include "engine/cpu.hpp"
#include "engine/fixtures.hpp"

#include <charconv>
#include <iostream>
#include <string>
#include <string_view>

namespace {
using namespace warpdb;

struct Options {
    std::string_view fixture = "trades-small";
    std::optional<Distribution> distribution;
    std::optional<std::uint64_t> seed;
    TurnoverPlan plan;
};

std::uint64_t number(std::string_view text) {
    std::uint64_t result;
    const auto end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, result);
    if (error != std::errc{} || ptr != end) {
        throw std::invalid_argument("expected unsigned integer, got " + std::string(text));
    }
    return result;
}

Distribution distribution(std::string_view text) {
    if (text == "uniform") return Distribution::Uniform;
    if (text == "concentrated") return Distribution::Concentrated;
    if (text == "single-key") return Distribution::SingleKey;
    throw std::invalid_argument("expected uniform, concentrated or single-key");
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; i += 2) {
        const std::string_view key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + std::string(key));
        const std::string_view value = argv[i + 1];
        if (key == "--fixture") options.fixture = value;
        else if (key == "--distribution") options.distribution = distribution(value);
        else if (key == "--shuffle-seed") options.seed = number(value);
        else if (key == "--limit") options.plan.limit = number(value);
        else if (key == "--backend") {
            // Never silently substitute a CPU result for a requested GPU run.
            if (value != "cpu") throw std::invalid_argument("only --backend cpu is available");
        } else {
            throw std::invalid_argument("unknown option " + std::string(key));
        }
    }
    if (options.fixture != "trades-small" && options.fixture != "join-skew") {
        throw std::invalid_argument("expected trades-small or join-skew");
    }
    if (options.fixture == "trades-small" && (options.seed || options.distribution)) {
        throw std::invalid_argument("distribution and shuffle seed require join-skew");
    }
    return options;
}

void print_rows(const std::vector<Group>& rows) {
    std::cout << '[';
    for (const auto& row : rows) {
        if (&row != &rows.front()) std::cout << ',';
        std::cout << R"({"portfolio_id":)" << row.portfolio_id
                  << R"(,"turnover":)" << row.turnover
                  << R"(,"matches":)" << row.matches << '}';
    }
    std::cout << "]\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        const auto data = options.fixture == "trades-small"
            ? trades_small()
            : join_skew(options.distribution.value_or(Distribution::Uniform), options.seed);
        print_rows(execute(data, options.plan).rows);
    } catch (const std::exception& error) {
        std::cerr << "query: " << error.what() << '\n';
        return 1;
    }
}

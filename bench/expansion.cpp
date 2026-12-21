#include "common.hpp"

#include <iomanip>
#include <iostream>

int main() {
    using namespace warpdb;
    using namespace warpdb::bench;
    constexpr Run runs[] = {{Mode::Rows, "rows"}, {Mode::Tiles, "tiles"}, {Mode::Graph, "graph"},
                            {Mode::GridStride, "grid-stride"}, {Mode::Persistent, "persistent"}};
    constexpr Case inputs[] = {{Distribution::Uniform, "uniform", 16},
                               {Distribution::Concentrated, "concentrated", 1024},
                               {Distribution::SingleKey, "single-key", 1'048'576}};
    std::cout << std::boolalpha << std::setprecision(9);
    for (const auto& input : inputs) {
        for (bool shuffled : {false, true}) {
            try {
                benchmark(input, shuffled, runs, [&](const Sample& s) {
                    std::cout << "{\"distribution\":\"" << input.name << "\",\"shuffled\":" << shuffled
                              << ",\"seed\":" << seed << ",\"mode\":\"" << s.run.name
                              << "\",\"iteration\":" << s.iteration << ",\"device_ms\":" << s.device_ms
                              << ",\"setup_ms\":" << s.setup_ms << ",\"matches\":" << s.matches
                              << ",\"peak_device_bytes\":" << s.peak_bytes << ",\"verified\":true}\n";
                });
            } catch (const std::exception& error) {
                std::cerr << "device=0 query=E1 stage=expansion distribution=" << input.name
                          << " shuffled=" << shuffled << " error=" << error.what() << '\n';
                return 1;
            }
        }
    }
}

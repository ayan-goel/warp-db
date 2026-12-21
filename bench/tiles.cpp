#include "common.hpp"

#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    using namespace warpdb;
    using namespace warpdb::bench;
    constexpr Case inputs[] = {{Distribution::Uniform, "uniform", 16},
                               {Distribution::Concentrated, "concentrated", 1024}};
    std::vector<Run> runs;
    for (unsigned threads : {128u, 256u}) {
        for (unsigned width : {256u, 1024u, 4096u, 16384u}) {
            // Direct launches and replay use one block per tile. For reusable
            // workers, zero selects the kernel's occupancy-derived grid.
            runs.push_back({Mode::Tiles, "tiles", width, 0, threads});
            runs.push_back({Mode::Graph, "graph", width, 0, threads});
            for (unsigned workers : {1u, 0u}) {
                runs.push_back({Mode::GridStride, "grid-stride", width, workers, threads});
                runs.push_back({Mode::Persistent, "persistent", width, workers, threads});
            }
        }
    }

    std::cout << std::boolalpha << std::setprecision(9);
    for (const auto& input : inputs) {
        try {
            benchmark(input, false, runs, [&](const Sample& s) {
                std::cout << "{\"distribution\":\"" << input.name << "\",\"mode\":\"" << s.run.name
                          << "\",\"threads\":" << s.run.threads << ",\"tile_size\":" << s.run.tile_size
                          << ",\"workers\":" << s.run.workers
                          << ",\"iteration\":" << s.iteration << ",\"device_ms\":" << s.device_ms
                          << ",\"verified\":true}\n";
            });
        } catch (const std::exception& error) {
            std::cerr << "device=0 query=E2 stage=expansion distribution=" << input.name
                      << " error=" << error.what() << '\n';
            return 1;
        }
    }
}

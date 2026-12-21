#include "arena.cuh"
#include "resources.cuh"
#include "scan.cuh"

#include <cub/device/device_scan.cuh>

#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace warpdb::cuda;
using Word = std::uint64_t;
constexpr unsigned seed = 42017;

std::vector<Word> cub_offsets(const std::vector<Word>& input, const Stream& stream) {
    // Padding lets CUB produce the final total under the same exclusive convention.
    auto padded = input;
    padded.push_back(0);
    const auto length = static_cast<int>(padded.size());
    DeviceBuffer<Word> values(padded.size()), reference(padded.size());
    std::size_t bytes = 0;
    check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, values.data(), reference.data(),
                                        length, stream.get()), "size CUB scan");
    DeviceBuffer<std::byte> scratch(bytes ? bytes : 1);
    check(cudaMemcpyAsync(values.data(), padded.data(), values.bytes(), cudaMemcpyHostToDevice,
                          stream.get()), "upload CUB values");
    check(cub::DeviceScan::ExclusiveSum(scratch.data(), bytes, values.data(), reference.data(),
                                        length, stream.get()), "run CUB scan");

    std::vector<Word> baseline(padded.size());
    check(cudaMemcpyAsync(baseline.data(), reference.data(), reference.bytes(), cudaMemcpyDeviceToHost,
                          stream.get()), "read CUB offsets");
    stream.wait();
    return baseline;
}

void compare(const std::vector<Word>& input, const Stream& stream, bool quick) {
    // Keep the custom input unpadded so memcheck can detect even a one-word overread.
    DeviceBuffer<Word> values(input.size()), custom(input.size() + 1);
    Arena arena(scan_scratch_bytes(input.size()));
    if (!input.empty()) {
        check(cudaMemcpyAsync(values.data(), input.data(), values.bytes(), cudaMemcpyHostToDevice,
                              stream.get()), "upload scan values");
    }
    // Poison the sentinel so skipping the zero-length write cannot pass by accident.
    check(cudaMemsetAsync(custom.data(), 0xa5, custom.bytes(), stream.get()), "poison offsets");
    exclusive_scan(values.data(), custom.data(), input.size(), arena, stream);
    std::vector<Word> actual(input.size() + 1);
    check(cudaMemcpyAsync(actual.data(), custom.data(), custom.bytes(), cudaMemcpyDeviceToHost,
                          stream.get()), "read custom offsets");
    stream.wait();

    Word prefix = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != prefix) {
            throw std::runtime_error("offset=" + std::to_string(i) +
                                     " expected=" + std::to_string(prefix) +
                                     " actual=" + std::to_string(actual[i]));
        }
        if (i < input.size()) prefix += input[i];
    }
    // Sanitizer runs isolate our kernels. Regular runs include the independent CUB baseline.
    if (!quick && actual != cub_offsets(input, stream)) {
        throw std::runtime_error("CUB disagrees with CPU and custom scan");
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc != 1 && !quick) {
        std::cerr << "usage: " << argv[0] << " [--quick]\n";
        return 1;
    }
    std::size_t trial = 0;
    std::size_t count = 0;
    try {
        check(cudaSetDevice(0), "select device");
        Stream stream;
        auto run = [&](const std::vector<Word>& values) {
            count = values.size();
            compare(values, stream, quick);
            ++trial;
        };
        run({0, 2, 0, 0, 3, 0});
        run({std::numeric_limits<Word>::max() - 1, 0, 1});
        // Cross the first two hierarchy boundaries with totals above 32 bits.
        for (auto n : {0, 1, 31, 32, 33, 127, 128, 129, 16383, 16384, 16385}) {
            run(std::vector<Word>(n, Word{1} << 33));
        }
        if (quick) return 0;

        // Use raw engine draws to reproduce failures across standard libraries.
        std::mt19937 random(seed);
        for (int i = 0; i < 1000; ++i) {
            std::vector<Word> values(random() % 513);
            for (auto& value : values) value = random() % 41;
            run(values);
        }
    } catch (const std::exception& e) {
        std::cerr << "device=0 query=scan stage=exclusive seed=" << seed
                  << " trial=" << trial << " rows=" << count << " error=" << e.what() << '\n';
        return 1;
    }
}

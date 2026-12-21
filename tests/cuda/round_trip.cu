#include "resources.cuh"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace warpdb::cuda;

constexpr unsigned threads = 128;

// Modify the uploaded words so a stale host buffer cannot pass the check.
__global__ void invert(std::uint64_t* words, std::uint64_t count) {
    const auto row = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (row < count) words[row] = ~words[row];
}

void round_trip(unsigned count) {
    std::vector<std::uint64_t> host(count);
    Stream stream;
    DeviceBuffer<std::uint64_t> device(count);
    Event start;
    Event stop;
    if (!count) {
        if (device.data() || device.bytes()) throw std::runtime_error("nonempty zero allocation");
        return;
    }

    // Reuse the same allocation and events with different inputs. Transfers
    // stay outside the event interval, which is a timer check only.
    for (std::uint64_t pass = 1; pass <= 2; ++pass) {
        const auto base = pass << 48;
        for (unsigned i = 0; i < count; ++i) host[i] = base + i;
        check(cudaMemcpyAsync(device.data(), host.data(), device.bytes(),
                              cudaMemcpyHostToDevice, stream.get()), "upload");
        start.record(stream);
        invert<<<(count + threads - 1) / threads, threads, 0, stream.get()>>>(device.data(), count);
        check(cudaGetLastError(), "invert launch");
        stop.record(stream);
        check(cudaMemcpyAsync(host.data(), device.data(), device.bytes(),
                              cudaMemcpyDeviceToHost, stream.get()), "download");
        stream.wait();
        const float ms = stop.elapsed_since(start);
        if (!std::isfinite(ms) || ms < 0) throw std::runtime_error("invalid event time");
        for (unsigned i = 0; i < count; ++i) {
            if (host[i] != ~(base + i)) throw std::runtime_error("wrong row " + std::to_string(i));
        }
    }
}
} // namespace

int main() {
    unsigned count = 0;
    try {
        check(cudaSetDevice(0), "select device");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, 0), "read properties");
        std::size_t free_bytes, total_bytes;
        check(cudaMemGetInfo(&free_bytes, &total_bytes), "read memory");
        std::cout << properties.name << " SMs=" << properties.multiProcessorCount
                  << " free=" << free_bytes << " total=" << total_bytes << '\n';
        for (auto n : std::array{0u, 1u, 31u, 32u, 33u, 127u, 128u, 129u}) {
            count = n;
            round_trip(n);
        }
    } catch (const std::exception& e) {
        std::cerr << "device=0 query=round-trip stage=transfer rows=" << count
                  << " error=" << e.what() << '\n';
        return 1;
    }
}

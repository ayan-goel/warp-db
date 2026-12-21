#include "nccl_files.hpp"
#include "resources.cuh"

#include <nccl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

namespace warpdb::exchange {
namespace {

void check_nccl(ncclResult_t result, const char* operation) {
    if (result != ncclSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + ncclGetErrorString(result));
    }
}

ncclUniqueId rendezvous(const Options& options) {
    using namespace std::chrono_literals;
    ncclUniqueId id{};
    const auto path = options.directory / "nccl.id";
    if (options.rank == 0) {
        // Publish once per private attempt directory. Renaming after close
        // prevents the other rank from reading a partially written ID.
        const auto temp = options.directory / "nccl.id.tmp";
        if (fs::exists(path)) throw std::runtime_error("stale NCCL rendezvous");
        check_nccl(ncclGetUniqueId(&id), "create NCCL ID");
        std::ofstream output(temp, std::ios::binary);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.write(reinterpret_cast<const char*>(&id), sizeof(id));
        output.write(reinterpret_cast<const char*>(&options.chunk), sizeof(options.chunk));
        output.close();
        fs::rename(temp, path);
    } else {
        // Leave time for the supervisor to cancel a peer after a startup failure.
        const auto deadline = std::chrono::steady_clock::now() + 30s;
        while (!fs::exists(path)) {
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("NCCL rendezvous timeout");
            }
            std::this_thread::sleep_for(10ms);
        }
        std::ifstream input(path, std::ios::binary);
        input.exceptions(std::ios::badbit | std::ios::failbit);
        std::size_t chunk;
        input.read(reinterpret_cast<char*>(&id), sizeof(id));
        input.read(reinterpret_cast<char*>(&chunk), sizeof(chunk));
        if (chunk != options.chunk) throw std::runtime_error("mismatched NCCL chunk sizes");
    }
    return id;
}

void transfer(const Options& options, Files& files) {
    // Each process sees its assigned physical GPU as local device zero.
    cuda::check(cudaSetDevice(0), "select rank device");
    cuda::Stream stream;
    cuda::DeviceBuffer<char> outgoing(options.chunk), incoming(options.chunk);
    std::vector<char> send(options.chunk), receive(options.chunk);
    const auto id = rendezvous(options);
    const int peer = 1 - options.rank;
    ncclComm_t comm = nullptr;
    try {
        check_nccl(ncclCommInitRank(&comm, 2, id, options.rank), "initialize communicator");
        auto remaining_out = files.sent_bytes, remaining_in = files.received_bytes;
        for (std::uintmax_t round = 0; round < files.rounds; ++round) {
            const auto out = std::min<std::uintmax_t>(remaining_out, options.chunk);
            const auto in = std::min<std::uintmax_t>(remaining_in, options.chunk);
            if (out) {
                files.send.read(send.data(), static_cast<std::streamsize>(out));
                cuda::check(cudaMemcpyAsync(outgoing.data(), send.data(), out,
                            cudaMemcpyHostToDevice, stream.get()), "upload send chunk");
            }
            // INVARIANT: identical lengths on opposite endpoints imply identical
            // zero-length skips. Close the group before propagating any error
            // so both directions can make progress in the same round.
            check_nccl(ncclGroupStart(), "begin transfer group");
            const auto sent = out ? ncclSend(outgoing.data(), out, ncclUint8, peer, comm, stream.get())
                                  : ncclSuccess;
            const auto received = in ? ncclRecv(incoming.data(), in, ncclUint8, peer, comm, stream.get())
                                     : ncclSuccess;
            const auto grouped = ncclGroupEnd();
            check_nccl(sent, "send chunk");
            check_nccl(received, "receive chunk");
            check_nccl(grouped, "submit transfer group");

            // Exactly one chunk per direction can be in flight. Stream order
            // protects the GPU buffers until the host consumes the received bytes.
            if (in) {
                cuda::check(cudaMemcpyAsync(receive.data(), incoming.data(), in,
                            cudaMemcpyDeviceToHost, stream.get()), "download receive chunk");
            }
            stream.wait();
            ncclResult_t status;
            check_nccl(ncclCommGetAsyncError(comm, &status), "query communicator");
            check_nccl(status, "asynchronous transfer");
            if (in) files.receive.write(receive.data(), static_cast<std::streamsize>(in));
            remaining_out -= out;
            remaining_in -= in;
        }
        files.receive.close();
    } catch (...) {
        // An incomplete exchange cannot be resumed under the same attempt ID.
        if (comm) ncclCommAbort(comm);
        throw;
    }
    check_nccl(ncclCommDestroy(comm), "destroy communicator");
}
} // namespace
} // namespace warpdb::exchange

int main(int argc, char** argv) {
    using namespace warpdb::exchange;
    try {
        const auto options = parse(argc, argv);
        // Reserve the original stdout for the control-plane JSON response.
        // CUDA and NCCL may print diagnostics to stdout during initialization.
        const int metrics = dup(STDOUT_FILENO);
        if (metrics < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            throw std::runtime_error("cannot isolate NCCL diagnostics");
        }
        int version;
        check_nccl(ncclGetVersion(&version), "query NCCL version");
        Files files(options);
        transfer(options, files);
        std::ostringstream result;
        result << "{\"rank\":" << options.rank << ",\"rounds\":" << files.rounds
               << ",\"sent_bytes\":" << files.sent_bytes << ",\"received_bytes\":"
               << files.received_bytes << ",\"nccl_version\":" << version << "}\n";
        if (dprintf(metrics, "%s", result.str().c_str()) < 0 || close(metrics) < 0) {
            throw std::runtime_error("failed to publish exchange counters");
        }
    } catch (const std::exception& error) {
        std::cerr << "stage=nccl error=" << error.what() << '\n';
        return 1;
    }
}

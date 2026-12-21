#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace warpdb::exchange {
namespace fs = std::filesystem;

struct Options {
    int rank = -1;
    fs::path directory;
    std::size_t chunk = 0;

    fs::path file(const char* kind, int first, int second) const {
        return directory / (std::string(kind) + "-" + std::to_string(first) + "-" +
                            std::to_string(second) + ".bin");
    }
};

inline Options parse(int argc, char** argv) {
    Options options;
    bool two_ranks = false;
    if (argc != 9) throw std::invalid_argument("expected rank, world size, directory and chunk size");
    for (int i = 1; i < argc; i += 2) {
        const std::string_view key = argv[i], value = argv[i + 1];
        if (key == "--rank" && (value == "0" || value == "1")) {
            options.rank = value == "0" ? 0 : 1;
        } else if (key == "--world-size") {
            two_ranks = value == "2";
        } else if (key == "--directory") {
            options.directory = value;
        } else if (key == "--chunk-bytes") {
            const auto* end = value.data() + value.size();
            auto [next, error] = std::from_chars(value.data(), end, options.chunk);
            if (error != std::errc{} || next != end) throw std::invalid_argument("invalid chunk size");
        } else {
            throw std::invalid_argument("invalid NCCL option or rank");
        }
    }
    // Only one remote peer exists in the M8 protocol. Cap each staging
    // buffer at the same 256 KiB credit as the host transport.
    if (!two_ranks || options.rank < 0 || !fs::is_directory(options.directory) ||
        !options.chunk || options.chunk > 256 * 1024) {
        throw std::invalid_argument("invalid two-rank exchange configuration");
    }
    return options;
}

struct Files {
    std::ifstream send;
    std::ofstream receive;
    std::uintmax_t sent_bytes, received_bytes, rounds;

    explicit Files(const Options& options) {
        const int rank = options.rank, peer = 1 - rank;
        // The control-plane barrier freezes all four files before either rank
        // starts. Reading peer metadata alone makes the round count symmetric.
        const auto outgoing = options.file("send", rank, peer);
        const auto incoming = options.file("send", peer, rank);
        sent_bytes = fs::file_size(outgoing);
        received_bytes = fs::file_size(incoming);
        const auto largest = std::max(sent_bytes, received_bytes);
        rounds = largest / options.chunk + (largest % options.chunk != 0);
        send.exceptions(std::ios::badbit | std::ios::failbit);
        receive.exceptions(std::ios::badbit | std::ios::failbit);
        send.open(outgoing, std::ios::binary);
        receive.open(options.file("recv", rank, peer), std::ios::binary);
        // Only local records bypass NCCL. The supervisor discards the entire
        // attempt directory on failure, including any partial receive files.
        fs::copy_file(options.file("send", rank, rank), options.file("recv", rank, rank));
    }
};

} // namespace warpdb::exchange

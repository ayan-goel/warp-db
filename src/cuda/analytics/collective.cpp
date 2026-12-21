#include "fast_tape.hpp"
#include "prepared.hpp"
#include "rank_graph.hpp"
#include "team.hpp"
#include "symbol_shards.hpp"

#include <algorithm>
#include <vector>

namespace warpdb::analytics {
namespace {
void select(int rank) { cuda::check(cudaSetDevice(rank), "select collective GPU"); }

Tape slice(const Tape& input, unsigned rank, unsigned count) {
    const auto& [trades, labels] = input.data();
    const auto first = trades.size() * rank / count;
    const auto last = trades.size() * (rank + 1) / count;
    auto subset = [&](const auto& column) {
        using Vector = std::decay_t<decltype(column)>;
        return Vector(column.begin() + first, column.begin() + last);
    };
    Trades shard{subset(trades.trade_id), subset(trades.symbol_id), subset(trades.ts),
                 subset(trades.price_ticks), subset(trades.qty)};
    // The original whole-tape validation bounds the sum across all ranks.
    // Each trade has one owner. Every rank receives every label, including repeats.
    return Tape({std::move(shard), labels}, input.symbols(), input.portfolios());
}

struct Worker {
    int rank;
    cuda::Event start, end;
    FastTape tape;
    RankGraph graph{tape};
    Worker(int id, const Tape& input, bool resident, bool grouped) : rank(id), tape(input, resident, grouped) {}
    ~Worker() { cudaSetDevice(rank); }
};

class Collective final : public Prepared {
public:
    Collective(const Tape& input, int count, bool resident, bool grouped, bool partition)
        : team(team_for(count)), words(2ull * input.portfolios()) {
        if (input.data().trades.size() < static_cast<unsigned>(count)) {
            throw std::invalid_argument("empty trade shard");
        }
        // Partition both inputs once so repeated queries need no key exchange.
        // The ordinary path retains replicated labels and contiguous trade slices.
        auto shards = partition ? symbol_shards(input, count) : std::vector<Tape>{};
        for (int rank = 0; rank < count; ++rank) {
            select(rank);
            if (partition) workers.push_back(std::make_unique<Worker>(rank, shards[rank], resident, grouped));
            else workers.push_back(std::make_unique<Worker>(rank, slice(input, rank, count), resident, grouped));
        }
        select(0);
    }

    void replay(bool enabled) { use_graph = enabled; }

    int execute(void* out, std::size_t bytes) override {
        if (!out || bytes < 10 * sizeof(Group)) throw std::invalid_argument("missing output rows");
        dispatch(false);
        return workers.front()->tape.finish(static_cast<Group*>(out));
    }

    void audit(std::uint64_t* out, std::size_t n, float* durations, int count) {
        if (!out || !durations || words != n || count != team->size) {
            throw std::invalid_argument("bad collective audit buffers");
        }
        dispatch(true);
        auto& root = workers.front()->tape;
        cuda::check(cudaMemcpyAsync(out, root.totals(), words * sizeof(*out),
                                    cudaMemcpyDeviceToHost, root.stream()), "audit all groups");
        cuda::check(cudaStreamSynchronize(root.stream()), "wait for audit");
        for (auto& worker : workers) {
            select(worker->rank);
            cuda::check(cudaStreamSynchronize(worker->tape.stream()), "wait for rank interval");
            durations[worker->rank] = worker->end.elapsed_since(worker->start);
        }
        select(0);
    }

private:
    void dispatch(bool profile) {
        if (team->failed) throw std::runtime_error("failed collective requires a new team");
        for (auto& worker : workers) {
            select(worker->rank);
            if (profile) worker->start.record(worker->tape.stream());
            if (use_graph) worker->graph.launch();
            else worker->tape.enqueue();
            if (profile) worker->end.record(worker->tape.stream());
        }
        if (team->size == 1) return;

        // In-place reduction on rank zero keeps all totals on the devices.
        // Submit every peer in one group so no rank blocks waiting for a peer
        // whose work the same CPU thread has yet to submit.
        checked_nccl(ncclGroupStart());
        ncclResult_t status = ncclSuccess;
        for (auto& worker : workers) {
            auto& tape = worker->tape;
            const auto rc = ncclReduce(tape.totals(), tape.totals(), words, ncclUint64, ncclSum,
                                       0, team->comms[worker->rank], tape.stream());
            if (rc != ncclSuccess) status = rc;
        }
        const auto rc = ncclGroupEnd();
        if (status != ncclSuccess || rc != ncclSuccess) team->failed = true;
        checked_nccl(status);
        checked_nccl(rc);
        select(0);
    }

    bool use_graph{};
    std::shared_ptr<Team> team;
    std::size_t words;
    std::vector<std::unique_ptr<Worker>> workers;
};
} // namespace

Plan prepare_collective(const Tape& input, int ranks, bool resident, bool grouped, bool partition) {
    return std::make_unique<Collective>(input, ranks, resident, grouped, partition);
}

void replay_collective(Prepared& plan, bool enabled) {
    dynamic_cast<Collective&>(plan).replay(enabled);
}

void audit_collective(Prepared& plan, std::uint64_t* totals, std::size_t words, float* ms, int count) {
    dynamic_cast<Collective&>(plan).audit(totals, words, ms, count);
}
} // namespace warpdb::analytics

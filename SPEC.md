# WarpDB · GPU-resident runtime for a distributed analytical database

**Engineering specification · v0.1 · 21 December 2026**

**Status** M0–M5 correctness checks passed on a Modal T4. M6 has [expansion results](reports/e1/e1.md), [full-query measurements](reports/comparison/README.md) and [phase and CUPTI traces](reports/instrumented/README.md). M7–M9 passed their exit tests for [streaming SQL](reports/streaming.json), [two GPUs](reports/dual/README.md) and [two-host recovery](reports/recovery/README.md). [Nsight](docs/decisions/009-profiling.md) is deferred until before final release. The [E2 holdout](reports/e2/README.md) qualified neither persistent mode. Automatic routing stays disabled. [Three-engine results](reports/grouped/README.md) cover seven inputs and 77 configurations. [Single-host scaling](reports/symbols/README.md) compares one, two, four and eight GPUs with replicated and partitioned labels. [Multi-host measurements](reports/holdout/README.md) cover up to eight A10 hosts on a second trade snapshot. The [time and price layout](reports/price_local/README.md) cuts the per-query upload from 966 to 176.35 MiB for the aligned turnover query. This file is the source of truth for WarpDB. See the [progress log](docs/progress.md) for completed work and [design decisions](docs/decisions/) for the rationale behind changes.

**Target** C++23 on the host and CUDA C++20 on the device, targeting Linux with one NVIDIA GPU for R1. Use [Modal](https://modal.com/) for GPU testing.

Build a columnar query engine with three ways to run the same physical plan. Use ordinary CUDA launches, CUDA Graph replay, and a persistent CUDA kernel whose thread blocks claim work as it becomes ready. Extend the engine to partition queries across GPUs and machines once the local execution modes agree.

**The central experiment** is whether the GPU can redistribute uneven join work quickly enough to offset scheduling, synchronization, and occupancy costs. The headline result should be a chart showing where each execution mode wins, along with the query results and raw timings needed to reproduce it.

**First demo** Run the same join over two datasets with the same row counts and total matches. Distribute matches evenly in one dataset and concentrate them on a few probe rows in the other. Show how long the slowest workers stay busy, then change the work assignment without changing the answer.

The [CPU commands](#cpu-commands) are implemented. GPU execution supports the reference plan and [compiled analytics](#engine-comparisons). Two-rank execution supports CPU loopback, two GPUs on one host and separate Modal hosts. The successful recovery run used the queue relay. The [trade-query benchmarks](#cross-host-trade-query) used direct private IPv6 on up to eight A10 hosts.

## Contents

1. [Release boundaries](#1-release-boundaries)
2. [Reference query and exact answers](#2-reference-query-and-exact-answers)
3. [Execution architecture](#3-execution-architecture)
4. [Storage and memory ownership](#4-storage-and-memory-ownership)
5. [CUDA operators](#5-cuda-operators)
6. [Persistent execution protocol](#6-persistent-execution-protocol)
7. [Planning and execution modes](#7-planning-and-execution-modes)
8. [Distributed execution](#8-distributed-execution)
9. [Correctness and failure handling](#9-correctness-and-failure-handling)
10. [Experiments and profiling](#10-experiments-and-profiling)
11. [Repository and developer interface](#11-repository-and-developer-interface)
12. [Build sequence and release criteria](#12-build-sequence-and-release-criteria)
13. [Technical references](#13-technical-references)

## 1. Release boundaries

| Release | What ships | Hardware required |
|---|---|---|
| R0 · Reference | Typed physical plan, column batches, deterministic generator, independent SQL oracle | CPU |
| R1 · Conventional GPU | Filter, projection, partitioning, duplicate-preserving inner join, grouped aggregation, ordering and limit | One GPU |
| R2 · Persistent runtime | Bounded GPU task graph, cooperative worker blocks, adaptive splitting, queue experiments, comparable direct and graph modes | One GPU |
| R3 · Query engine | SQL subset, memory-aware planning, chunked input, out-of-core partitioning, explain output | One GPU plus host RAM |
| R4 · Distributed engine | Coordinator, one process per GPU, broadcast and repartition joins, partial aggregation, backpressure and whole-query retry | Two GPUs for intra-node validation, two GPU hosts for multi-node validation |

**R2 is the first portfolio release.** Ship it with a benchmark report even if replaying a CUDA Graph wins every test. Keep the distributed plan and wire layout stable enough to add R4 later.

### Constraints

- Use custom CUDA implementations for the core operators and scheduler. CUB or Thrust may bootstrap an operator and remain as named baselines. Record every library operator in the plan. Keep cuDF and DuckDB independent comparison engines.
- Keep the data path on the GPU within each resident stage. The host may plan, allocate, submit stages, handle network transfers, and read a bounded result. Count all intermediate host round trips.
- Support one read-only query per worker at first. Input tables are immutable for the duration of a query. Avoid transaction processing, indexes for point lookups, replication, a general SQL dialect, and arbitrary device-side user code.
- Design for commodity GPUs. Query the available memory, block limits and occupancy on startup. Make no assumptions about NVLink, GPUDirect RDMA, a specific SM count, or simultaneous residency of all blocks.
- The runtime executes compiled device functions selected by task type. It has no authority over hardware preemption or fixed placement of blocks on SMs.

## 2. Reference query and exact answers

Use a many-to-many relation between trades and labels. A symbol may belong to several portfolios, and repeated rows retain SQL bag semantics. The following is a self-contained fixture for the CPU oracle.

```sql
CREATE TABLE trades (
    trade_id BIGINT NOT NULL,
    symbol_id INTEGER NOT NULL,
    ts BIGINT NOT NULL,
    price_ticks BIGINT NOT NULL,
    qty INTEGER NOT NULL
);

CREATE TABLE labels (
    symbol_id INTEGER NOT NULL,
    portfolio_id INTEGER NOT NULL
);

INSERT INTO trades VALUES
    (1, 10, 100, 120, 2),
    (2, 10, 101, 100, 3),
    (3, 20, 102,  50, 4),
    (4, 30, 103, 999, 1),
    (5, 20,  99,  80, 2),
    (6, 20, 110,  70, 1);

INSERT INTO labels VALUES
    (10, 7), (10, 9), (20, 7), (20, 7), (40, 8);
```

```sql
SELECT l.portfolio_id,
       SUM(t.price_ticks * t.qty) AS turnover,
       COUNT(*) AS matches
FROM trades AS t
JOIN labels AS l ON t.symbol_id = l.symbol_id
WHERE t.ts >= 100 AND t.ts < 110
GROUP BY l.portfolio_id
ORDER BY turnover DESC, l.portfolio_id ASC
LIMIT 10;
```

| portfolio_id | turnover | matches |
|---:|---:|---:|
| 7 | 940 | 4 |
| 9 | 540 | 2 |

**Trace the first failing stage against these invariants.** The filter keeps trade IDs 1, 2, 3, 4. In that order the probe match counts are 2, 2, 2, 0. The exclusive offsets with terminal sentinel are 0, 2, 4, 6, 6. The two copies of label (20, 7) each add 200 ticks. No result row appears for portfolio 8.

### Semantics to freeze before optimization

- Accept non-null signed 32- and 64-bit integers for R0–R2. Timestamps are integer ticks in one declared unit. Quantities, prices and identifiers in the reference workload are nonnegative. Zero is a valid key. Comparisons on general integer keys are signed.
- Use 64-bit counts and row offsets throughout. Check multiplication, addition, allocation sizes, and prefix totals for overflow. For exact sums, use a conservative host-side bound from checked input statistics and maximum fanout, or wider checked accumulation. Fail explicitly if exactness cannot be guaranteed. Never accept wraparound.
- Projection preserves duplicates. A join emits one pair for every matching input pair. Empty grouped input produces zero groups. Global `COUNT(*)` on empty input returns zero. Defer nullable scalar aggregates and floating-point arithmetic.
- Without `ORDER BY` compare multisets including multiplicity. With ordering require deterministic tie breakers for benchmark queries. Require an explicit total order with `LIMIT` in the initial dialect.
- Reject unsupported constructs at binding with an operator name and source location. Make all CPU fallback explicit through the mode and plan report.

## 3. Execution architecture

The coordinator binds the query once and lowers it to a typed plan. A **stage** is a set of operations with bounded storage that one executor can submit without a host decision. A **task** is a finite piece of that stage that one CUDA thread block can finish independently once its inputs are ready.

| Layer | Receives | Produces | Owner |
|---|---|---|---|
| Binder and planner | SQL or typed builder, schemas, statistics | Physical operators and exchange boundaries | Coordinator |
| Stage builder | Physical operators and budgets | Buffer slots, task templates, dependencies, selected backend | Worker host |
| Executor | Stage and device views | Completed device buffers, counters, status | GPU |
| Exchange | Partitioned batches and rank map | Received batches by partition | Worker host and transport |
| Finalizer | Result partitions | Ordered rows and profile | Coordinator |

### Initial physical plan

1. Load only `symbol_id`, `ts`, `price_ticks`, `qty` and the two label columns. Preserve input row IDs for debugging.
2. Build a GPU index over labels. Independently filter trades and compute turnover per surviving row.
3. Probe the index to obtain a match range per surviving trade. Scan the counts into 64-bit output offsets.
4. Split the flattened match space into tiles. Workers map each tile to input pairs and update partial aggregates. In diagnostics mode, materialize pairs and compare them before aggregation.
5. Merge partial states, order by the two requested keys, and return at most ten rows.

Separate stages at global scans, host allocation decisions, external library calls, network exchange and spill boundaries. Launch the initial persistent scheduler only for step 4. Next let independent partitions pass through build, probe and aggregate tasks using the dependency protocol in section 6. Keep a conventional boundary for any collective requiring all blocks.

### Proposed host API

```cpp
enum class Backend { Cpu, Direct, Graph, Persistent, Auto };
enum class Policy { StaticRows, OutputTiles, SharedQueue, Steal };

struct Options {
    Backend backend = Backend::Direct;
    Policy policy = Policy::StaticRows;
    std::uint64_t device_budget_bytes = 0;  // 0 selects the startup default
    std::uint32_t threads_per_block = 128;
    std::uint32_t matches_per_tile = 4096;
    bool profile = false;
};

struct Executor {
    virtual ~Executor() = default;
    virtual Status prepare(const StagePlan&, ExecutionContext&) = 0;
    virtual Status submit(const StagePlan&, ExecutionContext&) = 0;
    virtual Result<StageStats> await(ExecutionContext&) = 0;
};
```

`prepare` validates resource bounds and allocates outside timed replay. `submit` enqueues work and returns a submission status. `await` synchronizes the completion event, checks CUDA errors and the device status, and exposes results only on success. The context owns all stream, event, graph and allocation lifetimes. Reject a second submission into a live context.

The CPU oracle should also accept the SQL text directly through DuckDB so a shared physical planning bug cannot make every implementation appear correct.

## 4. Storage and memory ownership

### Column layout

Use one contiguous array per fixed-width column plus a schema and 64-bit batch row count. A host batch owns the bytes. A device view borrows them. No host pointers cross the device or process boundary. Assign buffers by slot ID and offset, with alignment checked against the requested element type.

| Buffer | Representation | Lifetime |
|---|---|---|
| Input | Immutable numeric arrays, 128-byte aligned start where possible | Batch |
| Selection | Compacted row IDs or 32-bit masks per warp | Through probe |
| Build index | Unique key to first row and length, plus grouped payload IDs | Build partition |
| Probe ranges | First build index and count per selected row | Through expansion |
| Offsets | `N + 1` unsigned 64-bit integers | Through expansion |
| Aggregate state | Key, occupancy metadata, 64-bit sum and count | Through final merge |
| Runtime state | Descriptors, state words, ready hints, outstanding counters, error record | Stage |
| Transfer slots | Pinned host staging plus device send and receive buffers | Until both transfer and consumer completion |

Use row IDs instead of repeatedly moving wide payloads. Track whether an ID is relative to a batch or global. An exchange must either carry the projected payload or retain a valid way to retrieve it on the receiving worker.

### Memory budget

Set the initial device budget to 70% of free bytes measured once at startup, overridable by CLI. This is a conservative project default. Reserve space within it for scratch, descriptors, temporary library storage, output, and both copies of any double-buffered region. Query temporary storage requirements before admitting work.

For 10 million filtered trades, two 64-bit values per range consume 160,000,000 bytes. An offset array adds 80,000,008 bytes. Materializing 100 million pairs of 64-bit row IDs would add another 1,600,000,000 bytes. That last term motivates streaming directly into aggregation. These are component sizes, not peak query memory.

- Begin with a preallocated device arena, aligned bump allocation and stage reset. Reuse a region only after its last consumer's event completes on every relevant stream.
- Reserve bounded per-block scratch upfront. Add typed free lists only when profiles show a benefit. Do not allocate memory per matching pair.
- Recalculate the remaining budget after obtaining exact match totals. If the output exceeds it, tile the producer or spill stable partitions. Return a structured capacity error if neither path is legal.
- Record requested, reserved, live and peak bytes separately. Include pinned host memory, per-rank exchange buffers and spilled bytes in the report.

### Out-of-core mode

The [initial streaming path](docs/decisions/010-streaming-sql.md) holds source data and row IDs on the host. It filters before partitioning, uses a 192-byte per-row sizing heuristic and checks exact allocations in a fixed GPU arena. Split oversized partitions by successive hash bits, then by Cartesian tiles for one key. Rebuild batch-local indexes, execute serially and merge every group on the host. The budget covers the device arena. Host RAM, CUDA context and driver allocations are separate. Resident index reuse, disk spill and overlapping transfer slots remain targets.

Read columns from an in-memory fixture first. Add Arrow or Parquet ingestion at the host boundary later. Overlap chunk upload, compute, and result transfer with pinned buffers, independent streams and explicit events. Never overwrite an in-flight slot.

If the build relation fits, retain it and stream probe chunks. Otherwise hash-partition both sides with the same function, spill corresponding partitions to host memory or local files and process them in pairs. Repartition oversized partitions using additional hash bits. When every row has the same key, switch to a bounded Cartesian tile traversal. Rehashing that key cannot reduce the partition. Merge all partial aggregates before applying the final limit.

## 5. CUDA operators

Every operator needs a CPU implementation, a conventional CUDA path, randomized differential tests and a microbenchmark. The persistent path reuses device functions where practical. Preserve an independently optimized conventional version as a performance baseline.

### Filter and projection

1. Read consecutive rows with contiguous lanes. Mask the tail, including partial warps.
2. Evaluate the predicate and ballot across participating lanes. Use the population count of prior selected lanes for local rank.
3. Count the rows selected per block, exclusive-scan block totals and scatter into non-overlapping ranges in input order.
4. Fuse the price-times-quantity expression only for selected rows after proving the arithmetic bound. Compare copying the selected columns against retaining row IDs.

Implement a hierarchical scan with a block-local pass, a scan of block sums and an offset-add pass. Check `N = 0` before launching. Cross-check against CUB and include all passes in direct-versus-persistent comparisons.

### Partitioning and build index

- Start with radix partitioning over a deterministic unsigned hash of the key. Compute block histograms, scan counts and scatter. Verify that bucket sizes sum to the input size and every input row ID occurs once.
- Initially sort each build partition by key and record equal-key runs. A binary search over run keys provides a simple correct lookup. Replace the lookup with an open-addressed map from unique key to run ID when profiling warrants it.
- Keep occupancy metadata separate so every integer key is representable. Bound probe attempts by capacity. Begin at a target load factor of 0.65. On exhaustion, retry with a larger allocation if admitted or fall back to sorted lookup at the stage boundary.
- Publish a completed immutable index before probing. For the first implementation, build and probe use separate launches. A pipelined implementation may publish per-partition completion through a task edge.
- Test keys mapping to the same bucket, repeated keys, no matches, negative keys and the signed integer extremes.

### Join expansion and load balancing

For each selected probe row `i`, record the matching build run `[start[i], start[i] + count[i])`. Compute `offset[0] = 0` and `offset[i+1] = offset[i] + count[i]`. The terminal value `M` is total matched pairs.

For a flattened output position `p < M`, the owning probe row is `upper_bound(offset, p) - 1`. The matching build row is `start[i] + p - offset[i]` in the grouped build layout. Upper bound deliberately skips empty runs. A diagnostic implementation can binary search per pair. The optimized path locates the first run in a tile and walks intersecting ranges cooperatively.

| Policy | Granularity | Purpose |
|---|---|---|
| Static rows | Fixed group of probe rows | Expose fanout imbalance |
| Static output tiles | Fixed number of matched pairs per block | Isolate the value of partitioning alone |
| Dynamic output tiles | Persistent workers reserve tile IDs atomically | Measure dynamic assignment cost |
| Hybrid split | Keep short runs local, divide heavy runs into bounded ranges | Reduce scan and scheduling overhead for sparse joins |

For the hybrid policy, classify each row once. A short row is processed by its owner. A long row is processed only by split tasks. Precompute the required descriptor count or use a bounded pool with inline execution on exhaustion. Write each materialized pair to its predetermined slot. For aggregate-only queries, emit a contribution per match without allocating the pair array.

**Optimization guardrail.** On some queries duplicate rows can be combined before expansion. Include a preaggregated build variant that groups identical `(symbol_id, portfolio_id)` pairs with multiplicity and multiplies their contribution. Compare against this legal alternative and report logical matches separately from pairs actually visited. [Decision 017](docs/decisions/017-label-multiplicity.md) defines a forced warp-local variant that weights repeated pairs on the three trade tapes. The [matched comparison](reports/labels/README.md) reduced hot-tape portfolio updates from 136,480 to 88,566. Median latency fell 5.1% there but p95 rose 21.1%. Keep this policy opt-in.

### Grouping and ordering

Start with a dense accumulator for validated small group domains. Zero-initialize counts, use atomic updates for integer sums and counts, and emit groups with nonzero counts. For arbitrary keys add a bounded hash table or radix-sort and segmented reduction. Keep key publication separate from aggregate updates, for example by building the group dictionary first. A consumer must never observe a claimed slot with uninitialized payload.

Measure contention on hot keys. Try warp combination of identical keys, then per-block partials and a second merge. Account for temporary storage and extra launches. Use exact integer merges so completion order cannot affect the result. If adding `AVG`, carry the sum and count through every merge.

Order by a composite comparator with signed descending turnover and ascending portfolio ID. Avoid negating the most negative integer. Begin with a complete GPU sort and truncation. Only enable local top-K after each group is complete on one owner.

## 6. Persistent execution protocol

### 6.1 First implementation

Launch a finite grid for one stage. Start with 128 threads per block and a grid derived from the compiled kernel's occupancy and device SM count. The number of blocks is a tuning input. Correctness must hold if only one block runs at a time.

For independent output tiles, one lane per block increments a shared device counter, broadcasts the claimed ID through shared memory and a block barrier, and exits the block uniformly if the ID exceeds the tile count. Every participating lane executes the tile routine, including tail handling, then reaches a common barrier before the next claim. This version needs no waiting on dependencies, task creation, or global queue.

Start here. Measure the overhead per empty tile, then replace the empty task with join expansion. Compare against a direct grid with the same tile geometry and a grid-stride loop. A simple counter may be the best scheduler for this case.

### 6.2 General task graph

In the second implementation the host constructs a validated acyclic graph per stage. A descriptor describes work and references immutable tables of buffer views and successor IDs. Keep frequently modified words separate from descriptors.

```cpp
enum class Op : std::uint32_t {
    FilterTile, BuildPartition, ProbeTile, ExpandRange, ReduceTile, Merge
};

struct alignas(16) TaskDesc {
    std::uint64_t begin, end;       // half-open logical range
    std::uint32_t op, partition;
    std::uint32_t input_slot, output_slot;
    std::uint32_t first_edge, edge_count;
    std::uint32_t params_id, reserved;
};
static_assert(sizeof(TaskDesc) == 48);
```

Use 32-bit IDs only after checking descriptor and edge counts. Payloads, row counts and offsets remain 64-bit. Reject out-of-range slots, invalid ranges, duplicate edges, cycles, unsatisfied inputs, conflicting non-atomic writes and scratch requirements larger than the selected kernel supports. Describe flat tiles by formula instead of allocating a descriptor per row.

A task moves through `WAITING → READY → RUNNING → DONE`. Initialize the remaining predecessor count to the indegree. Mark roots ready before launch. Initialize `unfinished` to the number of tasks. Zero tasks complete without a kernel launch.

### 6.3 Publication, progress and termination

Use CUDA C++ device-scope atomics for state shared by blocks. Ordinary block synchronization is local to one block. The following pseudocode describes leader actions around cooperative block work.

```text
repeat uniformly per block
    leader checks abort status
    leader tries ready hints, then a rotating scan of task state
    leader claims READY -> RUNNING with acquire CAS
    broadcast decision to every lane
    if abort or unfinished == 0 with no claim: leave uniformly
    if no claim: bounded backoff and retry
    run one bounded task cooperatively
    block barrier
    leader publishes DONE with release ordering
    for each successor s, leader performs
        old = remaining[s].fetch_sub(1, acq_rel)
        if old == 1:
            store READY to state[s] with release ordering
            optionally enqueue a hint for s
    leader decrements unfinished with acq_rel ordering
    block barrier before recycling shared state
```

- Earlier producer writes must reach the block leader through the completion barrier. Each atomic predecessor decrement acquires previous decrements and releases the accumulated writes. The last producer publishes readiness. The consumer leader acquires the claim and synchronizes its block before any lane reads inputs.
- Fallback scanning checks atomic task state. Use rotating start offsets and bounded hint attempts to avoid starvation. Stale or duplicate hints are harmless because only a successful state transition owns the task.
- A worker never waits while holding unfinished work for an unscheduled block to make progress. No task contains a grid barrier, spins on a child, or blocks on queue capacity. An empty queue alone never implies completion.
- All lanes reach every required block barrier, including error and tail cases. Publish the first error once, converge at a safe boundary, stop claims and invalidate the whole output. Observe completion from the host with a CUDA event.
- For debugging, count task completions, predecessor underflows, invalid transitions and stalled scans. A wall-clock timeout belongs in a supervising process. A host timeout alone does not stop a device kernel.

### 6.4 Queues, stealing and dynamic splitting

Add scheduling policies one at a time after the scan-based implementation passes stress tests.

1. Add a bounded global ready-hint ring with a per-slot sequence number and device-scope release/acquire publication. Never advance a position for a failed reservation. Fall back to scanning on full or empty.
2. Shard ready hints by partition or worker group. Prefer local work, then sample another shard, then scan. Count steals, probes and queue failures. Do not infer a fixed SM from a block ID.
3. For dynamic long runs, keep the parent as the sole DAG node and expose an atomic next-subrange cursor and outstanding chunk count. Initialize both before publishing a splittable state. The owner also acts as a helper. Make splittable parents discoverable by the fallback scan even if no hint is available. Each helper atomically reserves a unique chunk, writes its disjoint output or atomic aggregate, synchronizes, then decrements the count with acquire-release semantics. Only the last completion finalizes the parent and releases successors. Skip zero-length parents explicitly.
4. Keep descriptors alive through stage completion. Late helpers with an out-of-range claim produce no output and never decrement a completion counter. Bound cursor arithmetic or use a saturating CAS loop.

Keep persistent workers out of inter-rank waits. End a compute stage before a dependent communication stage unless progress has been demonstrated with concurrent resource use. Large combined kernels may raise register pressure for every operation. Compare separate worker kernels per operator family with a combined dispatch kernel.

## 7. Planning and execution modes

### SQL surface

The [binder](tools/sql_bind.py) uses DuckDB 2.0.1 to parse one statement and checks the full tree against the reference shape. The typed plan fixes the build relation to labels for the controlled experiments. Estimates use fixture statistics. `--explain` executes the query to obtain actual counts. A general cost-based join optimizer remains future work.

R0–R2 use a typed plan builder and store equivalent SQL alongside each fixture. In R3, use an existing parser for syntax, bind names against a small catalog, and lower to a project-owned intermediate representation. The first SQL milestone accepts the exact query in section 2 and equivalent changes to aliases, bounds and limits.

| Supported initially | Explicitly deferred |
|---|---|
| Scan of immutable registered tables, column references, aliases, integer literals | DDL, updates, persistent catalog recovery |
| Comparisons, `AND`, integer multiplication with checked bounds | Arbitrary functions and implicit type coercion |
| One inner equality join, one grouping key, `SUM` and `COUNT(*)` | Outer joins, correlated subqueries, windows and nullable expressions |
| Result ordering and constant positive limit | Locale-specific collation and nondeterministic order |

Use statistics for row counts, widths, min/max, estimated distinct counts and a small heavy-key sample. Push filters and projections down, choose the smaller projected build side when legal, estimate intermediate sizes, and record reasons for each decision. Expand join ordering after multiple joins are supported.

### Modes and comparisons

| Mode | Launch strategy | Required behavior |
|---|---|---|
| `cpu` | Simple scalar loops | Inspectable reference intermediates |
| `direct` | Ordinary CUDA kernels and stream events | Optimized baseline including tiled and fused variants |
| `graph` | Replay fixed stages with stable device buffer bindings | Time construction separately, rebuild on incompatible layout changes |
| `persistent` | One finite worker kernel per eligible stage | Report every stage that still uses another backend |
| `auto` | Pick a mode per stage using measured costs | Disabled until forced modes are correct and reproducible |

For graph replay, start with preallocated capacities, device-side counts and bounds checks. Reset all writable counters and output buffers on every replay. Key a cached plan by device, operator variants, launch shapes, capacities and pointer bindings or update bindings explicitly. If dependencies or capacity change, rebuild outside the steady-state interval and include that cost in end-to-end time.

`EXPLAIN` prints operator order, estimated and actual cardinalities when available, chosen backend, tile sizes, exchanges, scratch sizes and fallback reasons. Keep a machine-readable JSON variant. The planner may propose an alternative after sampling. It may never silently change a forced benchmark configuration.

### Automatic policy

Calibrate per GPU using measured fixed launch costs, per-tile dispatch overhead, throughput by operator and observed fanout distribution. Estimate whether recoverable idle time exceeds additional queue and resource costs. Favor the fastest verified conventional backend when evidence is inconclusive. Evaluate the policy on seeds and query shapes withheld from calibration. Report the gap from the best measured forced mode on each case.

## 8. Distributed execution

### Topology and control plane

The [two-rank implementation](docs/decisions/011-rank-exchange.md) uses deterministic even/odd fixture shards, GPU histogram and scatter for shuffle, and host-side partial reduction. A private TCP relay authenticates versioned frames, including local spans, with at most one 256 KiB payload in flight. All table counts are negotiated before transfer. Restart both ranks once on connection loss and compare the immutable shard digests. The current injection exits the rank process after count negotiation. Host loss and adaptive replication of hot keys are outside this test.

Run one worker process per GPU. A CPU coordinator owns the query plan and selects a consistent input snapshot, rank ordering and attempt ID. Start with a local process transport and a deterministic two-rank CPU simulator, then add one-host multi-GPU execution, then workers on separate Linux hosts.

Use a small control protocol over TCP or gRPC for registration, memory reports, plan submission, acknowledgements, cancellation and errors. Use NCCL for GPU data transfers where available. Keep a host-staged transfer implementation for testing and as an explicit comparison. No control-plane message contains a raw GPU address.

Each message carries protocol version, query ID, attempt ID, stage ID, exchange ID, source and destination ranks, batch sequence, schema fingerprint, row count and byte lengths. Specify little-endian encoding for metadata, validate bounds before allocating and reject stale attempts. Use identical hash, seed and partition count on all ranks.

### Exchange algorithms

| Strategy | Use when | Correctness rule |
|---|---|---|
| Broadcast build | All projected build rows and scratch fit on every worker | Each probe row is owned by exactly one rank |
| Hash shuffle | Both sides are large or initially incompatible | Route each row to `hash(key, seed) % ranks` on both sides |
| Local join | Input partitioning matches | Prove compatible key, hash, seed and rank map |
| Partial reduce | Aggregate state is mergeable | Route partials by group key and finalize once per group |
| Gather | Final result is bounded | Apply final ordering and limit after global merge |

**Walkthrough for the reference query.** Split trades across workers. Broadcast the full labels table once. Filter and join independently, then aggregate by portfolio locally. Shuffle the partial sum and count for each portfolio to its owner and merge. Each owner now has complete disjoint groups, so it can send its best ten to the coordinator. The coordinator applies the same total order and global limit. Rerun with both inputs hash-shuffled by symbol and verify identical output.

### Shuffle protocol

1. Produce a per-destination histogram on the GPU. Exchange counts, including zeros, then validate lengths and receive capacity.
2. Compute offsets and scatter projected columns into contiguous send regions. Use bounded rounds for oversized transfers. Negotiate a common round count and a deterministic per-peer byte budget before posting operations.
3. Wait for the producing compute event on the transfer stream. Group matching NCCL sends and receives across peers with identical element counts and types. Handle local partitions by retaining or copying local spans. Derive zero-length skips identically at both endpoints.
4. Record receive completion before scheduling consumers. Release credit only after the consuming event. Bound in-flight bytes by the reserved buffers. No peer should require another data-plane buffer to return credit.
5. Verify row conservation, partition ownership, sequence uniqueness and the absence of missing batches. Profile packing, waiting, transfer and unpacking separately.

For a single hot key, repartitioning by the same key cannot spread work. Replicate the smaller hot-key run on a chosen worker subset and divide the other run into disjoint slices. Exclude those rows from the regular shuffle. Verify each matching pair has exactly one owner and account for replication traffic.

### Recovery contract

Use fail-fast whole-query recovery first. On a failed rank or collective, mark the attempt failed, cancel peers, discard partial results, tear down the failed communication context and restart against the same immutable snapshot under a new attempt ID. Only the coordinator may publish a completed attempt. A late packet or result from an earlier attempt cannot be merged into the new one. If recovery resources are unavailable, return an error. Mid-stage checkpoint recovery is deferred.

## 9. Correctness and failure handling

### Test matrix

| Test | Cases | Required observation |
|---|---|---|
| Tail and alignment | 0, 1, 31, 32, 33, 127, 128, 129 rows and tile boundaries ±1 | No invalid reads, missing rows or barrier divergence |
| Join semantics | Empty side, unmatched keys, duplicate keys on both sides, identical payloads | Match multiplicity equals the sum of per-key products |
| Sparse offsets | Counts `[0,2,0,0,3,0]` | Output owners `[1,1,4,4,4]` |
| Grouping | All unique, all equal, heavy collision, legitimate zero sum | Exact counts, sums and group presence |
| Scheduler | Chains, diamonds, disconnected roots, high fan-in, random DAGs | Every task finishes once after its predecessors |
| Progress | One worker, tiny queues, no hints, full queues, repeated steals | Completion without reliance on sibling residency |
| Replay | Same plan with different inputs, graph invalidation, repeated launches | No stale data or leaked state |
| Capacity | Exact fit, one byte short, table saturation, output beyond budget | Bounded fallback or explicit error |
| Distribution | Empty rank, all rows on one rank, duplicate keys across ranks, uneven final batch | Same answer as single GPU |
| Faults | Missing batch, duplicate sequence, peer exit, bad attempt ID | No incomplete result visible to the caller |

### Independent validation

- For tiny cases compare the full materialized pair multiset against a nested-loop CPU join. Compare final results with DuckDB executing the SQL fixture. Validate both public results and intermediate invariants.
- Run at least 1,000 deterministic small randomized cases per operator and 100 complete randomized plans per backend for release. Store the seed, schema, input generator parameters and minimized failing example.
- For the scheduler, assign each task a completion slot written exactly once. Record predecessor checks, duplicate claims and unmatched completions. Include stress tests with randomized finite delays between producer writes and readiness publication.
- Run Compute Sanitizer's `memcheck`, `initcheck`, `racecheck` and `synccheck` on small cases. Racecheck primarily checks shared-memory hazards. Review the global-memory publication protocol separately and test it under contention.
- CUDA API errors and launch errors must include device, query, stage and operation. Check asynchronous errors at the event boundary. On failure, preserve diagnostics and withhold result buffers.

### First diagnostic ladder

| Symptom | First comparison |
|---|---|
| Wrong count with correct group IDs | Run the duplicate fixture and inspect the probe offsets |
| Correct direct output, wrong persistent output | Disable ready hints, use one worker and audit dependency publication |
| Hangs only on large inputs | Force a one-slot queue and inspect task ownership, parent completion and blocking paths |
| Fast kernel but slow query | Separate graph setup, transfers, memory reset, synchronization and output copying |
| More GPUs reduce throughput | Inspect peer bytes, skew, host staging and slowest-rank elapsed time |

## 10. Experiments and profiling

### E1 · Isolate load imbalance

Use a generator with a fixed seed, `N = 65,536` distinct probe symbols and `F = 16`. Give every trade `ts = 100`, `price_ticks = 1` and `qty = 1`. Generate exactly `M = N × F = 1,048,576` build rows. For build index `j`, set `portfolio_id = j % 1024`. The number of distinct portfolio IDs, total matches and final answer stay fixed.

| Dataset | Symbol of build row j | Effect |
|---|---|---|
| Uniform | `j / F` with integer division | Every probe has 16 matches |
| Concentrated | `j / (64 × F)` with integer division | First 1,024 probes have 1,024 matches each |
| Single key | `0` | One probe owns all matches |

Probe symbols are integers from 0 through `N - 1`. All three cases have 1,024 groups of 1,024 matches and 1,024 turnover each before the limit. The ordered top ten are portfolio IDs 0 through 9. Repeat with shuffled probe order to distinguish physical clustering from skew. Report build, probe, expansion and grouping separately because the number of distinct build keys changes.

Force labels as the build side and disable preaggregation in this controlled experiment. Reuse identical precomputed match ranges across policies for expansion-only timings. Run the full query again with legal planner optimizations enabled. Do not claim a scheduling speedup from a change in join direction or reduced arithmetic.

### E2 · Separate partitioning from runtime effects

[Decision 013](docs/decisions/013-runtime-comparisons.md) defines the controlled scheduler and pipeline matrices. The [six comparisons](reports/e2/README.md) include a [full query holdout](reports/e2/holdout.md) and [stage statistics](reports/e2/ablations.csv). Use a fixed 128-thread, 4,096-match configuration across held-out probe orders and powers of two. Measure task setup separately from device execution. Run `.venv/bin/modal run -m tools.modal_perf --suite e2 --output /tmp/warpdb-e2` from a clean commit with a fresh output directory.

| Comparison | Question |
|---|---|
| Static probe rows vs static output tiles | How much does splitting fix on its own? |
| Direct output tiles vs graph replay of those tiles | How much host launch overhead remains? |
| Grid-stride output tiles vs persistent atomic claims | Is reserving work dynamically worth the cost? |
| Global counter vs hints vs stealing on the same DAG | Does queue locality outweigh metadata traffic? |
| Separate stages vs persistent multi-operator dispatch | Are saved launches worth register and occupancy costs? |
| Materialized join vs fused grouping on both backends | How much improvement comes from avoided writes? |

Sweep 128 and 256 threads per block and 256, 1,024, 4,096 and 16,384 matches per tile. Include one worker, occupancy-derived launch sizes and a conventional overprovisioned grid. Use a held-out test set for the reported defaults. Begin at the reference size, then scale by powers of two within the device budget.

### E3 · Realistic analytics and distribution

[Decision 014](docs/decisions/014-analytics.md) defines dense symbol preaggregation and compiled integer Q6 and Q3 derivatives. Prices use cents with whole discount points and a checked 64-bit sum. Execution starts from borrowed or registered host columns and returns scalar or ordered host rows. CPU-only builds do not require the shared CUDA library. The comparison image uses Python 3.12, NumPy 2.2.6, DuckDB 2.0.1, pandas 2.3.3 and cuDF 25.10.0 for CUDA 12.

- Generate a trade tape with configurable timestamp selectivity, symbol skew, group cardinality and build-side duplication. Generate and publish inputs without requiring proprietary market data.
- Use typed plans for a TPC-H Q6-derived integer filter and reduction and a Q3-derived join pipeline. Document every schema, arithmetic and query change. Label these as derived workloads. Reserve official query names for unchanged semantics and make no audited TPC-H claims.
- [Compare with DuckDB](reports/engines/README.md) using four CPU threads and with cuDF using equivalent operations. Compare each engine's full elapsed time and separately disclose any preloaded or GPU-resident runs.
- Measure strong scaling at fixed total rows and weak scaling at fixed rows per GPU. Report `speedup(p) = T1 / Tp` and `efficiency(p) = speedup(p) / p` for strong scaling only when the same workload fits on one GPU. Include network topology, skew and the slowest worker. Preserve failed topology probes in the manifest when physical links are hidden.

### Engine comparisons

[Decision 015](docs/decisions/015-engine-comparison.md) fixes the data distributions, the host-to-host comparison, the separately reported resident cuDF run and the coordinated scaling boundary. The workload shapes are [turnover](queries/turnover.sql), [preaggregated turnover](queries/turnover_preaggregate.sql), [Q6-derived](queries/q6_derived.sql) and [Q3-derived](queries/q3_derived.sql). They do not require external data. The generators and runner live in [bench/engines](bench/engines/).

Use Python 3.12 with NumPy 2.2.6 and DuckDB 2.0.1 for local input reproduction. Install them with `.venv/bin/python -m pip install -r requirements-test.txt numpy==2.2.6`. Use the authenticated Modal environment for GPU execution. Choose new output directories to retain prior evidence.

```sh
.venv/bin/python -m unittest discover -s tests -p engines_test.py
.venv/bin/python -m unittest discover -s tests -p partials_test.py
.venv/bin/python -m unittest discover -s tests -p evidence_test.py
.venv/bin/python -m bench.engines.verify reports/engines
.venv/bin/python -m bench.engines.datasets tape /tmp/tape.npz --rows 1048576 --skew 0.8
.venv/bin/python -m bench.engines.datasets commerce /tmp/orders.npz --rows 4194304
.venv/bin/modal run -m tools.modal_perf --suite engines --output /tmp/warpdb-engines
.venv/bin/modal run -m tools.modal_perf --suite scale --output /tmp/warpdb-scale
.venv/bin/modal run -m tools.modal_perf --suite labels --output /tmp/warpdb-labels
```

Report median, p95, mean and spread per engine and plan. The primary table chooses each engine's lower observed median for the two join rewrites on each tape. Keep first calls separate and exclude resident cuDF from this comparison. A correctness failure invalidates the run. Scaling uses a separate host coordinator over prepartitioned trades, with all groups returned and merged before limiting. The [tuple baseline](reports/scale/scale.md) measured 0.936× strong scaling. In the [paired experiment](reports/scale-dense/scale.md), dense exchange took 7.410 ms with two T4s and 9.703 ms with one. The two-T4 tuple control took 14.295 ms on the same allocation. Compare it with dense totals by interleaving both layouts within the same run per [decision 016](docs/decisions/016-portfolio-exchange.md).

### Prepared analytics

[Decision 018](docs/decisions/018-prepared.md) defines explicit prepared handles for repeated turnover, Q3-derived and Q6-derived queries. Both paths allocate the working arena once. Pinned input incurs a full upload on every execution. Resident input incurs the upload during preparation. Each query recomputes the result. [The bindings](bench/engines/prepared.py) use a private snapshot on the current GPU and require explicit close before switching devices. Recreate the plan to change its input. Pinned snapshots are limited to 256 MiB per handle.

Run `.venv/bin/modal run -m tools.modal_perf --suite reuse --output /tmp/warpdb-reuse` on a clean commit. Include preparation costs, first calls, median, p95 and matched controls. Keep the separate timing boundaries visible. The [54-configuration comparison](reports/reuse/README.md) measured 1.35× to 2.11× lower median query time with pinned uploads and resource reuse across seven inputs.

### Compact scan

[Decision 020](docs/decisions/020-compact-scan.md) defines a lossless eight-byte Q6 input row for bounded dates and quantities. All filtering and arithmetic stay on the GPU. Compare both pinned representations with `.venv/bin/modal run -m tools.modal_perf --suite compact --output /tmp/warpdb-compact`. Use compact Q6 on both sizes in that chart. Retain the full seven-input matrix and all setup costs. The [56-configuration benchmark](reports/compact/README.md) measured 1.86× and 1.88× median speedups against ordinary pinned scans at 1× and 4×. Setup is separate. The larger scan had a higher p95 than DuckDB.

### Prepared rank output

The [direct partials experiment](docs/decisions/019-direct-partials.md) bypasses local sorting for the bounded portfolio domain. Compare the original dense exchange, pinned input and resident input on the same pair of T4s with `.venv/bin/modal run -m tools.modal_perf --suite shards --output /tmp/warpdb-shards`. Check every rank's sums and counts before measuring, then verify the global answer after every call. The [measured comparison](reports/shards/README.md) achieved a 1.615× speedup with pinned input and 0.955× with resident input. A one-host scaling measurement cannot establish cross-host speedup.

### Pipelined analytics

Use the narrow, explicit prepared layouts for [trades](docs/decisions/021-fast-tape.md), [orders](docs/decisions/022-fast-orders.md) and the [scan](docs/decisions/023-fast-scan.md) only when the host columns fit. Layout conversion is timed separately. Each invocation recomputes the complete query. The upload and compute streams use borrowed CUDA event handles for their dependencies. Run `.venv/bin/modal run -m tools.modal_perf --suite fast --output /tmp/warpdb-fast` from a clean checkout. Interleave the old and new paths and both competitors on the same T4. Use the new pinned path on every chart row regardless of the observed winner. Keep resident timings separate.

[Device reduction](docs/decisions/024-device-reduction.md) uses one process with reusable NCCL communicators and checks the complete global portfolio array before timed comparisons. It is an additional single-host execution path. Retain the process-based backends for distributed recovery.

Run `.venv/bin/modal run -m tools.modal_perf --suite team8 --output /tmp/warpdb-team8` to compare one, two, four and eight devices on a shared allocation. The `team4` and `team2` suites use smaller maxima. Each requests T4s with L4 as an alternative for four or eight. The eight-device allocation also accepts A100 or H100. Verify the published configuration matrix, input hashes and ordered winners offline with `.venv/bin/python -m bench.engines.verify_teams reports/team8`. Time fixed inputs of 1,048,576 and 8,388,608 trades and a weak scaling series with 1,048,576 trades per GPU. Rerun the process control on the same worker. Record CUDA events directly on each rank's compute stream in separate diagnostic calls to measure rank intervals.

The [eight-byte trade run](reports/pipeline/README.md) measured 1.60–2.78× pinned speedups across seven inputs against the prior paths on the same T4. The initial direct-launch runs measured 3.34× with [four T4s](reports/team4/README.md) and 3.91× with [eight A100s](reports/team8-direct/README.md) on 8,388,608 trades with host input, each relative to a single device on its own worker.

Use [per-symbol price offsets](docs/decisions/025-delta-tape.md) on eligible pinned snapshots. Fall back to the checked eight-byte representation when the row, dictionary or fanout constraints fail. For each device count, interleave [rank-local graph replay](docs/decisions/026-rank-graphs.md) with direct launches using identical allocations. Report both methods and use replay consistently in the scaling table. Preserve the earlier raw results with their original revisions.

The [price-offset T4 run](reports/fast/README.md) reduced the default pinned median from 4.905 to 1.278 ms versus the original prepared path on that worker. The [graph replay comparison](reports/team8/README.md) measured 3.60× pinned and 3.46× resident speedups at eight A100s for the large input versus one A100. On the smaller input four GPUs had lower latency than eight in both placements.

The [engine chart](reports/grouped/comparison.png) labels the timing boundary in its subtitle. Keep CPU allocation, repetition count and timing interpretation in the [comparison text](README.md#what-the-timer-includes).

### Grouped snapshots

Test [line items grouped by order](docs/decisions/027-grouped-orders.md) in pinned and resident placement and [resident trades grouped by symbol](docs/decisions/028-grouped-trades.md). Charge physical reordering to setup. Preserve every line, trade and label. No predicates, query aggregates or ranking may be materialized during preparation. Compare all qualifying plans to the same exact oracle and publish the ungrouped controls.

Install `requirements-plots.txt` alongside `requirements-modal.txt` locally. Use `.venv/bin/modal run -m tools.modal_perf --suite grouped --output /tmp/warpdb-grouped` for the single T4 and `.venv/bin/modal run -m tools.modal_perf --suite rank8 --output /tmp/warpdb-rank8` for the one-host scaling matrix. Use pinned price offsets for trades, grouped orders for Q3 and the five-byte Q6 scan in the comparison chart. Use [Matplotlib](docs/decisions/029-benchmark-publication.md) for README figures and retain the raw samples and executable benchmark harness.

The [single-device comparison](reports/grouped/README.md) recorded 4.4363 ms pinned and 0.1984 ms resident on the 4× grouped order plan. On the selective tape, grouping resident trades took 0.2261 ms versus 0.1757 ms with ordinary compact rows.

The [grouped rank run](reports/rank8/README.md) measured 0.1311 ms for 8,388,608 trades grouped on one A100, compared with 0.7339 ms on the compact resident layout on that A100. The grouped median reached 0.1198 ms at four GPUs. To test whether replicating labels limits scaling, interleave [symbol partitioning](docs/decisions/030-symbol-shards.md) and replicated labels in `.venv/bin/modal run -m tools.modal_perf --suite symbols --output /tmp/warpdb-symbols`. The symbol partition benchmark includes partitioning in setup and replays local graphs on the same worker as the controls.

On the [H100 allocation](reports/symbols/README.md), the lowest measured median for 8,388,608 trades was 0.0693 ms for four devices with grouped resident trades and partitioned labels. The same layout on eight took 0.1041 ms. With pinned input, eight devices with replicated labels led at 0.3937 ms against 0.9257 ms on one. Keep placements explicit. A prepartitioned snapshot trades setup time for lower repeated-query latency and does not establish cross-host throughput.

The second README plot retains the GPU model under the title. Keep the trade count and timing details in the surrounding text. The [Matplotlib source](bench/engines/figures.py) renders the README from validated timings. Rebuild with `.venv/bin/python -m bench.engines.fast_report reports/grouped` and `.venv/bin/python -m bench.engines.team_report reports/symbols`. Ratios in the [engine table](reports/grouped/README.md#speedup-of-the-plans-above) use the original prepared paths on that run and preserve the prior eight-byte pinned Q6 control.

### Timing and reporting protocol

1. Record commit, build flags, Modal image identifier, toolkit, driver, CPU, GPU model, SM count, available memory, clock policy, interconnect, seed, plan, actual backends and input checksum.
2. Verify the result before measuring. Record Modal worker startup and query cold start separately. Warm up five times. Collect at least 30 measured repetitions per configuration for single-node runs and disclose smaller distributed samples. Interleave competing modes in seeded random order.
3. Use CUDA events for GPU work. For multiple streams, order a common start and join every completion event before the stop marker. Use a monotonic host clock for complete queries from input availability to host-readable results. Include materialization and synchronization. Record parsing, capture and upload separately.
4. Report median, p95, mean and spread, plus raw samples. Compute the speedup as baseline median divided by candidate median. Compare to the fastest correct conventional baseline under identical inclusion rules. Disclose regressions and cases with overlapping uncertainty.
5. Record device rows/s, logical matches/s, actual pairs visited, peak bytes, scheduler claim attempts, steals, queue misses, worker active time and completion-time distribution. Count bytes consistently. Keep logical bytes separate from measured DRAM traffic.
6. Collect host and CUDA-event intervals per phase, arena high water marks, task counters and a separate CUPTI Activity trace where available. Event intervals include stream idle time. Defer Nsight until before final release. Use Nsight Systems to inspect gaps, launch sequences and transfer overlap. Use Nsight Compute to inspect registers, occupancy, warp stalls, atomics and memory behavior. Collect detailed instrumentation in separate runs to avoid contaminating headline timings.

**Required figures** are a latency-versus-skew plot with all baselines, a per-worker finish-time distribution before and after splitting, a breakdown of end-to-end latency, and a scale-out plot for R4. Store the raw data and chart script beside the report.

**Decision rule.** Enable a persistent policy by default for a workload class only if it improves held-out median end-to-end latency by at least 10% against the best applicable conventional baseline, with no more than 5% p95 regression and all correctness gates passed. These are proposed routing thresholds. Publication of a correct negative result still completes the project.

## 11. Repository and developer interface

### Keeping the specification current

Update `SPEC.md` and [the progress log](docs/progress.md) together with every project change. Reflect the current contract in the relevant section and keep implementation status accurate. Record each new or revised design choice in [docs/decisions/](docs/decisions/), including its rationale and tradeoffs. Follow [AGENTS.md](AGENTS.md) for the workflow.

### Suggested structure

| Path | Responsibility |
|---|---|
| `CMakeLists.txt`, `CMakePresets.json` | CPU-only, CUDA release, CUDA diagnostics, optional distributed builds |
| `include/engine/` | Public types, status, plan, context and executor interfaces |
| `src/column/` | Column ownership, schema, fixture readers, optional Arrow adapter |
| `src/plan/` | Binder, statistics, physical plans, stage packing and explain |
| `src/cpu/` | Simple independent reference algorithms |
| `src/cuda/primitives/` | Scan, scatter, histogram, radix passes, reductions |
| `src/cuda/operators/` | Join, filter, aggregate and ordering device code |
| `src/cuda/runtime/` | Arena, graph cache, task state, queues, workers and tracing |
| `cluster/`, `apps/rank_engine.cpp` | Rank management, exchange, coordinator, retries |
| `apps/` | Query runner, data generator, benchmarks, coordinator and worker |
| `tests/` | CPU, GPU, sanitizer, randomized and multi-rank tests |
| `bench/`, `reports/` | Reproducible inputs, scripts, raw JSONL and figures |

### Test environments

Keep CUDA headers out of the public SQL and CPU interfaces. Build and run CPU-only tests locally without a CUDA toolkit.

Use [Modal for GPU testing](docs/decisions/002-modal-gpu-testing.md). Run CUDA correctness and integration tests, Compute Sanitizer, profiling and benchmarks on Linux workers with NVIDIA GPUs. Pin the tested compiler, CUDA toolkit, driver and GPU architecture list in the first benchmark manifest. Record unavailable checks as unverified. The [M9 topology](reports/recovery/validation.json) records the two distinct GPU hosts required by section 1.

### CPU commands

The [M0 implementation](docs/decisions/003-cpu-reference.md) runs the typed turnover plan in `include/engine/cpu.hpp`. Its defaults match section 2. The CPU command emits an ordered JSON array. It defaults to `--fixture trades-small --backend cpu --limit 10`. For `join-skew`, choose `uniform` (default), `concentrated`, or `single-key`. Omit `--shuffle-seed` for ordered probes. An explicit unsigned 64-bit seed, including zero, shuffles probes only.

Install the [test dependencies](README.md#run-locally) first. Use the `cpu-sanitize` preset in place of `cpu` for AddressSanitizer and UndefinedBehaviorSanitizer.

```bash
cmake --preset cpu
cmake --build --preset cpu
ctest --preset cpu --output-on-failure

./build/cpu/query --fixture trades-small --backend cpu
./build/cpu/query --fixture join-skew --distribution single-key --shuffle-seed 42 --limit 1024
```

### SQL and bounded execution

```bash
.venv/bin/python tools/sql.py --sql-file queries/turnover.sql --explain
# Inside the Modal worker
python tools/sql.py --sql-file queries/turnover.sql --query build/cuda-release/query --fixture join-skew --distribution concentrated --backend direct --verify --stream --device-budget-bytes 8388608 --explain json
```

The [recorded run](reports/streaming.json) used 32 batches for 10 MiB of input. The 8 MiB arena peaked at 2,201,600 bytes live. Scratch includes CUB temporary storage and scan workspace. The `--stream` path requires a positive budget and one forced GPU mode. The standalone binary also accepts `--begin`, `--end`, `--limit` and `--stats-json PATH`.

### GPU validation

The [Modal launcher](tools/modal_smoke.py) requests one T4. Keep local benchmark experiments and notebook checkpoints out of the upload even when Git ignores them. Run it with `.venv/bin/modal run tools/modal_smoke.py` after [environment setup](README.md#reproduce-the-gpu-measurements). The [smoke test](docs/decisions/004-cuda-smoke.md) checks zero-length handling, transfers, kernel execution, and event reuse across warp and block boundaries. It runs alongside the CPU suites. A successful run also requires Compute Sanitizer memcheck to pass. The [M1 suite](docs/decisions/005-selection.md) also checks arena capacity, stable selection, signed projection and a hierarchical scan against CUB. It runs the four section 9 sanitizer tools on short scan and selection cases.

```bash
# Build and test inside the Modal worker
cmake --preset cuda-release
cmake --build --preset cuda-release
ctest --preset cuda-release --output-on-failure

compute-sanitizer --tool memcheck --error-exitcode 1 --leak-check full ./build/cuda-release/gpu_tests
```

### GPU query commands

The [five initial expansion configurations](docs/decisions/006-expansion.md) share direct selection, sorted-run probe, and finalization. Use `--backend direct` with `--policy rows|tiles|grid-stride`, or `--backend graph|persistent`. The default tile size is 4,096. Set `--workers` for grid-stride or persistent execution. The default derives from occupancy. Add `--verify` for a CPU comparison. Use `--device-budget-bytes` to override the default arena reservation. The default reserves up to 8 MiB plus 256 bytes per input row under the 70% ceiling. Unsupported sizes and unprovable sums fail explicitly.

```bash
./build/cuda-release/query --fixture trades-small --backend all --verify
./build/cuda-release/query --fixture join-skew --distribution concentrated --backend persistent --workers 1 --verify
```

The [task-graph backend](docs/decisions/007-task-graph.md) is selected with `--backend tasks`. It schedules groups of eight output tiles and a fan-in barrier, using four hint shards of eight slots each. The worker count defaults to 32 and can be set with `--workers`. These experimental settings apply to the expansion stage only. The CLI also includes this backend in `--backend all --verify`.

### Initial E1 comparison

Run `.venv/bin/modal run tools/modal_smoke.py --output reports/e1` from a clean commit with a new output directory. This runs CTest and the expansion-only experiment. The normal invocation without `--output` runs the sanitizer suite. The [benchmark](bench/expansion.cpp) keeps inputs resident and verifies all 1,024 portfolios after each launch. It records schedule construction separately. The [report generator](bench/report.py) validates 900 measured samples. End-to-end, worker traces, policy sweeps and the routing decision remain separate requirements.

### E1 and E2 measurements

Use `.venv/bin/modal run tools/modal_smoke.py --suite comparison --output reports/comparison` with a new directory. The [measurement design](docs/decisions/008-measurement.md) separates complete queries, the 128/256-thread expansion sweep, and instrumented worker intervals. The original full-query task graph uses 128 threads. The separate [scheduler sweep](reports/e2/ablations.md) tests both 128 and 256 threads. A first call per configuration shares process state with other modes. It does not measure Modal startup.

### Profiling

Run `.venv/bin/modal run tools/modal_smoke.py --suite profile --output reports/instrumented` with a fresh output directory. The [phase diagnostic](bench/phases.cpp) checks ordered concentrated E1 on four modes before and during instrumentation. A [separate process](bench/cupti.cpp) attempts CUPTI Activity capture with CUDA 12.8. Keep the exit code, errors and any partial traces. The [activity timeline](reports/instrumented/timeline.svg) displays intervals relative to the first CUDA activity. These diagnostic samples do not enter latency rankings.

Before final release, run `.venv/bin/modal run tools/modal_profile.py --output reports/profile` with a new directory for [standalone Nsight captures](tools/modal_profile.py) on the verified concentrated query. Collect the CUDA timeline separately from the persistent kernel counters. Retain both logs and capture status even if one tool fails. A missing Nsight capture leaves the final release requirement open. Build with CUDA 12.8 and invoke the CUDA 13.2 profiling tools separately to test compatibility with the worker driver.

### Proposed benchmark and diagnostic commands

```bash
# Run the controlled experiment
./build/cuda-release/bench --workload join-skew --rows 65536 --fanout 16 \
  --distribution uniform,concentrated,single-key --seed 42 \
  --backend direct,graph,persistent --warmup 5 --repeats 30 \
  --verify --output reports/skew.jsonl

# Isolate a small concurrency test
compute-sanitizer --tool synccheck ./build/cuda-release/gpu_tests --case diamond
```

`--backend all` is a verification convenience. Timing runs enumerate explicit modes. Reject an unknown option, unsupported backend or invalid policy pairing. Return a nonzero exit status on incorrect results, skipped mandatory hardware coverage or execution errors. Keep machine-readable results on standard output and diagnostics on standard error.

### GPU exchange checks

From a clean checkout with the Modal environment active, choose fresh output directories. Run `.venv/bin/modal run -m tools.modal_cluster --hosts 1 --output reports/dual` first. Check both strategies and all four fixtures against a verified single-device execution. The [optional NCCL path](docs/decisions/012-gpu-transport.md) uses grouped sends and receives between two devices on the same host and host staging between operators. When compiled, repeat the entire matrix with that transport. The private TCP relay is always exercised. Run `.venv/bin/python bench/verify_cluster.py reports/dual/validation.json` to recheck the matrix, counts and final answers against a local CPU build.

Run `.venv/bin/modal run -m tools.modal_cluster --hosts 2 --output reports/recovery` for the separate-host topology. A [launcher](tools/modal_cluster.py) checks disjoint Linux workers, drives rank startup and records the topology and attempt traces. Each invocation requests two GPUs total. Private workers request the same Modal region without pinning a cloud provider. Wait for an A10, L4 or L40S before requesting the T4 to limit idle GPU time. Probe private IPv6 before building. If it is unavailable, relay the same authenticated frames and ordered disconnects via an ephemeral Modal queue between local sockets. Report the route explicitly.

The [verified run](reports/recovery/README.md) used a Tesla T4 and an NVIDIA A10. After rank 1 exited, both workers restarted with the same shard digests and the coordinator published attempt 2. Validate both saved matrices without a GPU using `.venv/bin/python bench/verify_cluster.py reports/dual/validation.json reports/recovery/validation.json`.

### Two-host demonstration for R4

Run a local rehearsal with `.venv/bin/python -m cluster local --engine build/cpu/rank_engine --exchange shuffle --inject-failure`. Use `--exchange broadcast` for the alternative. Each worker independently generates the specified immutable fixture and keeps its own shard. The first exchange collects the shard digests for the snapshot.

On two private Modal hosts with matching checkouts and CUDA builds, supply a fresh shared random `WARPDB_SESSION_TOKEN` through the environment and set `HOST` to the coordinator's private address. Start the first two processes on the coordinator host and the third on the second host.

```bash
python -m cluster coordinator --listen "$HOST:7300" --backend direct --fixture concentrated --exchange shuffle --inject-failure
python -m cluster worker --coordinator "$HOST:7300" --engine build/cuda-release/rank_engine --backend direct --rank 0 --device 0
python -m cluster worker --coordinator "$HOST:7300" --engine build/cuda-release/rank_engine --backend direct --rank 1 --device 0
```

The coordinator emits one JSON record with both attempts, topology, shard digests, counts, transfer metrics and verified rows. Keep fault injection separate from performance measurements.

### One-off historical turnover

Follow [decision 049](docs/decisions/049-one-off-market.md) to include all per-query setup and teardown, starting at the full decoded host columns. Evaluate one- and four-thread synchronous CPU calls, CUDA reduction, and both packed plan builders against two DuckDB and two cuDF paths. Preserve all integer sums and counts. Execute the [comparison](bench/engines/once.py) on Modal with `--suite once`. Keep execution-only medians separate. The [first measurements](reports/once/README.md) use three bulk strips for GPU validation. Compare them with incremental strip submission under the same native CPU flags on the second run. Verify both raw schedules against the archived trades.

The [second A10 run](reports/overlap/README.md) measured the four-thread direct scan at 4.494 and 2.225 ms. Incremental GPU submission took 10.454 and 5.254 ms. DuckDB with the narrower key took 14.768 and 7.596 ms. Each direct path finished ahead of the lower-median DuckDB control in all 60 matched rounds. Histogram construction delivered a 2.70× speedup over sorting for setup plus one execution on both dates. Use [the synchronous API](include/engine/market_once.hpp) for a single request. The caller chooses CPU or GPU explicitly. The CPU and GPU validator use native host instructions in the release benchmark. Rebuild for the target processor.

### Historical spot trades

Use the [historical protocol](docs/decisions/048-historical-market.md) and the [Binance Vision daily trades](https://data.binance.vision/?prefix=data/spot/daily/trades/) on 11 and 14 January 2024. Rank pairs by exact afternoon turnover. Keep every exchange trade and check all 12 totals and counts against the source decimal columns. Use the fused graph with separate 10-bit and 32-bit quantity runs. Compare prepared host inputs and resident GPU inputs separately. Keep setup outside execution, include host ranking and compare against both full-day and partitioned competitors. Run on a single Modal A10 with `.venv/bin/modal run -m tools.modal_perf --suite market --output /tmp/warpdb-market`.

The [historical results](reports/market/README.md) cover 12,703,617 source trades across the two dates. The pinned host medians of 1.8660 and 0.8052 ms were 3.65× and 4.48× faster than the materialized DuckDB table and 10.58× and 14.16× faster than cuDF on the afternoon partition. The original sort builder had estimated break-even counts against the DuckDB table of 129 and 89 calls. These apply only to that prepared experiment. Verify archive hashes, decimal totals, per-width byte counts and all 540 observations using `.venv/bin/python -m bench.engines.market_evidence reports/market`. Regenerate the chart with `.venv/bin/python -m bench.engines.market_report reports/market`.

### Time-partitioned trade execution

Dispatch a standalone worker directly for one host. Coordinate teams from a connected client by default. Use [remote assignment](docs/decisions/047-remote-rendezvous.md) only with the experimental `--remote-assignment` flag. Worker assignments and returns travel through Modal. Only the elected GPU workers participate in timed queries. Report effective upload GB/s over the full one-host pinned request. Record a setup break-even estimate per single-host layout using matching per-call medians and the extra observed plan preparation time.

The [one-host run](reports/local/README.md) measured the baseline, full time-partitioned upload and selected partition on seeds 42 through 49. The [second input](reports/price_local/README.md) used seeds 50 through 57 on one A10. With direct price runs the pinned median fell from 41.8289 to 7.6031 ms and the resident median from 3.6923 to 0.6018 ms. The extra preparation cost took an estimated 85 and 782 calls respectively to recover. Initial distribution and common registration are excluded.

The [matched one- and eight-host measurements](reports/prices/README.md) used `--prices --holdout --hosts 8 --candidates 9`. With the same fused layout and certified distributed replies, eight hosts reduced pinned latency from 7.6038 to 2.6017 ms. Resident latency increased from 0.6110 to 1.9598 ms. Batches of eight raised resident throughput from 1,713.8 to 2,267.0 queries/s. These are measured options for a fixed query. Keep routing explicit.

Use [price runs](docs/decisions/045-price-runs.md) for symbols with 4,096 or more trades per bucket. Compare [warp reductions](docs/decisions/046-price-scan.md) into symbol totals and direct portfolio updates against the same original layouts and the direct time-only layout. The image includes exact timestamps. Upload only selected word, descriptor and label data on pinned executions.

Run the [paired comparison](docs/decisions/044-window-comparison.md) from a clean checkout using `.venv/bin/modal run -m tools.modal_hosts --window --hosts 1 --output /tmp/warpdb-local`. For a second input and distributed results use `--window --holdout --hosts 8 --candidates 10`. Require every local slot, global winner, shard identity and byte count to reproduce. Separate full-snapshot transfer from time pruning and from resident execution.

Use the opt-in [time and symbol layout](docs/decisions/041-window-pack.md) for the exact 100 inclusive to 110 exclusive query. Encode all trades before any pruning. Each call computes quantities and weighted deltas from rows, applies every label and returns complete portfolio sums and counts using [one of two warp reductions](docs/decisions/042-window-kernel.md). Compare a full pinned upload, a selected time partition upload and a preloaded device image. Keep the original layouts as explicit controls. The [rank interface](docs/decisions/043-window-transfer.md) admits mixed sources in the same local bank. Check the encoder locally with CTest and all device plans on Modal.

### Cross-host trade query

Use only the GPU model and GPUs per host in the multi-host chart subtitle. Keep the workload, baseline and batch details alongside the plot.

The [depth comparison](reports/depth/README.md) measured 7.83× throughput on eight A10 hosts at 32 pinned queries per request and 6.76× at 128 grouped resident queries. For individual latency use the [holdout](reports/holdout/README.md), where certified replies took 7.22 ms pinned and 2.49 ms resident on eight hosts. These results cover repeated, exact turnover queries on prepared shards. They exclude initial distribution, layout construction and recovery. Rebuild the reports using the [README commands](README.md#reproduce-the-gpu-measurements). Archived manifests identify the commit and tested host count for each matrix.

[Candidate summaries](reports/certified/README.md) and the [separate holdout](reports/holdout/README.md) use different trade seeds. Rebuild each fallback decision independently from the DuckDB totals. To explore [batch depth](docs/decisions/040-batch-depth.md), use `--blocks --holdout --sweep` with the same launcher. Compare both one-host controls with both pipelined formats on the full team. Keep request latency and throughput distinct.

Use [pipelined batch controls](docs/decisions/039-host-pipeline.md) in the block suite. Compare identical GPU plans, payloads and request counts with sequential or overlapping receive and merge. Add `--holdout` to `--blocks` for trade seeds 50 through 57, retaining the same labels and 1,024-entry certificate budget. Use the faster measured one-host plan within each placement and request size. Report all-slot pipeline throughput and both certificate variants separately.

The [eight-host experiment](reports/blocks/manifest.json) compares sequential staging with dense and packed reductions. In addition, enable [certified replies](docs/decisions/038-certified-merge.md) with the block suite. Check 1,024 complete slots per worker and bounds for every omitted contribution. If the top ten cannot be certified, recompute the full batch using all 4,096 packed slots on every worker and include both passes in the timer. Report fallback counts. Compare against the faster of the staged and dense one-host medians separately for each placement and request size. Keep the original dense control visible.

The [four-host measurements](reports/hosts/README.md) include fixed-size and fixed-work-per-host controls. For a larger fixed-size comparison use `--blocks --hosts 8 --candidates 10` with the same launcher and a fresh output directory. Use [eight blocks](docs/decisions/036-block-data.md) totaling 201,326,592 trades. Compare staging each block through the CPU with [combining all local blocks on device](docs/decisions/035-host-bank.md). Use full fields for the global answer and check 45-bit sums and 19-bit counts on the packed multi-host path. Keep the [one-host control and timing boundaries](docs/decisions/037-multi-block-measurement.md) identical across widths.

Use [reproducible snapshots](docs/decisions/032-host-data.md) on separate Linux workers for the cross-host timing study. Keep a full DuckDB result and validate all local slots against each independent shard query. Use the [GPU rank exporter](docs/decisions/031-host-rank.md) to return either 4,096 full sums and counts or one checked 48-bit turnover and 16-bit count pair per portfolio. Decode each partial before summation. The [global CPU merge](docs/decisions/033-host-merge.md) must preserve ties, duplicate contributions and counts exceeding the packed local limit. Never apply the limit to an incomplete portfolio.

Use the [private host runner](docs/decisions/034-host-transport.md) with `.venv/bin/modal run -m tools.modal_hosts --hosts 4 --candidates 8 --output /tmp/warpdb-hosts`. Verify actual worker count from the manifest. Run the full A10 test suite with `.venv/bin/modal run -m tools.modal_hosts::acceptance`. Rebuild the CPU oracles offline with `.venv/bin/python -m bench.engines.host_evidence /tmp/warpdb-hosts`. Time dense and packed calls separately from batches of eight complete queries. Include the same one-host batch control. Use 1, 8 and 24 times 1,048,576 trades for strong scaling, and 1,048,576 trades per host for weak scaling.

### Benchmark records

Each JSONL record contains `run_id`, `commit`, `hardware_id`, `query_id`, `plan_hash`, `backend`, `policy`, `seed`, `distribution`, `iteration`, `input_rows`, `matches`, `device_ms`, `end_to_end_ms`, `peak_device_bytes`, `verified` and `status`. Link a separate manifest with immutable machine and build configuration. Preserve failed records and never count them as timing wins.

## 12. Build sequence and release criteria

Work in order until the conventional and persistent executors can run the same query. Defer the full SQL front end and cluster allocation until that comparison is useful.

| Milestone | Deliverable | Exit test |
|---|---|---|
| M0 | CPU build, typed columns, fixture and generator | Section 2 exact results and all three E1 distributions verified independently |
| M1 | Device arena, upload, filter, scan, projection | Stable selection and correct offsets for all tail sizes |
| M2 | Build runs, probe counts, expansion and aggregation | GPU pair multiset and grouped results match CPU under duplicates and skew |
| M3 | Direct tiled executor and CUDA Graph replay | Replays with changed inputs match fresh executions and expose setup costs |
| M4 | Persistent tile workers | Counter-based execution finishes with one block and passes E1 |
| M5 | Dependency graph, queues and long-run splitting | Stress tests pass with one-slot queues and delayed producers |
| M6 | Controlled benchmark report | Publish scripts, raw E1/E2 data, phase diagnostics, CUPTI status and routing decision together. Nsight deferred to final release |
| M7 | SQL binding, explain and bounded streaming | Reference SQL executes under a budget too small for full input residency |
| M8 | Multi-GPU exchange | Broadcast and shuffle give identical answers to the single-GPU oracle |
| M9 | Separate hosts and recovery | Two-host run survives an injected rank failure through explicit whole-query retry |

### First five pull requests

- [x] **Build and oracle.** Add CPU-only presets, the exact fixture, a nested-loop CPU join, deterministic input generation and a DuckDB check.
- [x] **GPU foundation.** Add RAII device allocations, a stream and event owner, error propagation, host/device round-trip tests and a repeatable timer.
- [x] **First custom kernels.** Implement selection, hierarchical scan and scatter. Prove stable output on tails and compare with CUB.
- [x] **First complete query.** Build sorted label runs, probe, produce offsets, materialize pairs in debug mode and aggregate. Verify the reference and generated cases.
- [x] **First scheduler experiment.** Run the same expansion routine with conventional output tiles, graph replay and a persistent counter. Plot all three before adding a queue.

### What to cut if scope grows

Keep the reference query, exact semantics, direct and graph baselines, a persistent implementation, adversarial tests and the report. Defer custom SQL syntax, compression, automatic planning, arbitrary numeric types and deep queue optimizations. A distributed release still requires a real multi-host run. Label single-node demonstrations accurately.

### Definition of done

A second developer can build from a clean checkout, generate public inputs, verify the answers, reproduce the comparison on one GPU, read an execution plan and identify where time and memory went. The distributed release adds startup instructions, a topology manifest, cross-rank correctness checks and a failure-recovery trace. Every claimed speedup links to a workload, baseline, hardware configuration and raw measurements.

## 13. Technical references

These references guide the implementation and establish relevant prior work. The combination of persistent execution and GPU analytics is an engineering project. This specification makes no research priority claim.

| Resource | Design question |
|---|---|
| [Themis, a GPU-accelerated relational query execution engine](https://www.vldb.org/pvldb/vol18/p426-han.pdf) | How do intra-warp and inter-warp imbalance arise in relational pipelines? |
| [Mirage Persistent Kernel](https://arxiv.org/abs/2512.22219) | How can fine-grained tasks and decentralized scheduling share one kernel? |
| [CUDA C++ memory model](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html) | Which scope and ordering make writes visible between blocks? |
| [NVIDIA on CUDA Graphs in dynamic environments](https://developer.nvidia.com/blog/employing-cuda-graphs-in-a-dynamic-environment/) | How should graph creation, updates and repeated launches be measured? |
| [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/) | Which classes of memory and synchronization errors does each tool detect? |
| [NCCL point-to-point communication](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html) | How should matched sends and receives be grouped? |
| [Sirius distributed execution quick start](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md) | How can a SQL gateway coordinate a process per GPU? |
| [DuckDB TPC-H extension](https://duckdb.org/docs/stable/core_extensions/tpch) | How can the reference engine generate reproducible analytical inputs? |
| [NVIDIA cuDF](https://developer.nvidia.com/topics/ai/data-science/cuda-x-data-science-libraries/cudf) | Which GPU analytics primitives should be compared with the custom operators? |

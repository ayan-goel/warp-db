"""Recheck saved exchange evidence without starting any GPU workers."""

import argparse
import json
from pathlib import Path
import subprocess


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_transfer(run, stage, widths):
    matrix = run[f"{stage}_counts"]
    transfer = run[f"{stage}_transfer"]
    peers = [sum(width * counts[1 - rank] for width, counts in zip(widths, report, strict=True))
             for rank, report in enumerate(matrix)]
    total = sum(width * sum(counts) for report in matrix
                for width, counts in zip(widths, report, strict=True))
    check(transfer["payload_bytes"] == total, "payload byte mismatch")
    if stage == "input":
        trades, labels = (6, 5) if run["fixture"] == "trades-small" else (65536, 1048576)
        copies = 2 if run["exchange"] == "broadcast" else 1
        check(total == 32 * trades + 8 * labels * copies, "fixture volume mismatch")
    if run["transport"] == "host":
        check(transfer["relay_body_bytes"] == 2 * total, "relay volume mismatch")
    else:
        check(transfer["peer_payload_bytes"] == sum(peers), "NCCL volume mismatch")
        for rank, metric in enumerate(transfer["rank_metrics"]):
            check(metric["sent_bytes"] == peers[rank] and metric["received_bytes"] == peers[1-rank],
                  "peer counts differ")
            check(metric["rounds"] == (max(peers) + 262143) // 262144, "wrong round count")


def validate(record, query):
    nodes = record["nodes"]
    hosts = record["hosts"]
    check(len(nodes) == hosts and hosts in (1, 2), "unexpected topology")
    check(len({node["boot_digest"] for node in nodes}) == hosts, "repeated boot identity")
    check(len({gpu.split(",")[1] for node in nodes for gpu in node["gpus"]}) == 2, "GPU count")
    check(record["single_gpu_verified"] is True, "missing single GPU check")
    if hosts == 1:
        transports = ["host", "nccl"] if "nccl_exchange" in nodes[0]["targets"] else ["host"]
        expected = {(fixture, strategy, transport, 1)
                    for fixture in ("trades-small", "uniform", "concentrated", "single-key")
                    for strategy in ("broadcast", "shuffle") for transport in transports}
    else:
        check(record["route"] in {"queue", "i6pn"}, "missing inter-host route")
        check(all(len(node["gpus"]) == 1 for node in nodes), "expected one GPU per node")
        check(len({node["gpus"][0].split(",")[0] for node in nodes}) == 2, "unexpected GPU models")
        expected = {("concentrated", strategy, "host", attempt)
                    for strategy, attempt in (("broadcast", 1), ("shuffle", 1), ("shuffle", 2))}
    snapshots = {}
    for run in record["runs"]:
        check(run["backend"] == "direct", "missing GPU backend")
        fixture = run["fixture"]
        key = (fixture, run["exchange"], run["transport"], run["attempt"])
        check(key in expected, "duplicate or unexpected run")
        expected.remove(key)
        args = [] if fixture == "trades-small" else ["--fixture", "join-skew", "--distribution", fixture]
        rows = json.loads(subprocess.check_output([query, *args]))
        check(run["verified"] is True and run["rows"] == rows, "CPU oracle mismatch")
        check(snapshots.setdefault(fixture, run["snapshot"]) == run["snapshot"], "snapshot changed")
        for r in range(2):
            info = run["ranks"][str(r)]
            if hosts == 2:
                check(info["boot_digest"] == nodes[r]["boot_digest"], "wrong host boot identity")
            check(info["device"] == r // hosts and info["host"] == nodes[r % hosts]["host"],
                  "rank placement mismatch")
        verify_transfer(run, "input", (32, 8))
        verify_transfer(run, "partial", (20,))
        check(len(run["failures"]) == run["attempt"] - 1, "wrong failure count")
        for failure in run["failures"]:
            check(failure["query_id"] == run["query_id"] and failure["attempt"] == 1
                  and "injected rank 1" in failure["error"] and failure["snapshot"] == run["snapshot"],
                  "invalid retry identity")
            check(all(failure["ranks"][str(r)]["boot_digest"] == nodes[r]["boot_digest"]
                      for r in range(2)), "failed attempt topology mismatch")
            check(all(failure["ranks"][r]["pid"] != run["ranks"][r]["pid"] for r in ("0", "1")),
                  "rank was reused across attempts")
    check(not expected, "missing cases")
    return snapshots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--query", type=Path, default=Path("build/cpu/query"))
    args = parser.parse_args()
    seen = {}
    for path in args.files:
        data = json.loads(path.read_text())
        for name, checksum in validate(data, args.query).items():
            check(seen.setdefault(name, checksum) == checksum, "input changed across runs")
        print(f"{path} passed {len(data['runs'])} cases")

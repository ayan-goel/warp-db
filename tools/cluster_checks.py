"""Correctness gates run inside the Modal GPU containers."""

import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys

ROOT = Path("/workspace/warpdb")
BIN = ROOT / "build/cuda-release"
CLUSTER = [sys.executable, "-m", "cluster"]
ENGINE = ["--engine", str(BIN / "rank_engine"), "--backend", "direct"]


def read(*command):
    return subprocess.check_output(command, text=True, cwd=ROOT, timeout=120).strip()


def prepare(devices):
    gpus = read("nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total",
                "--format=csv,noheader").splitlines()
    if len(gpus) != devices or len({gpu.split(",")[1] for gpu in gpus}) != devices:
        raise RuntimeError("unexpected GPU count or duplicate UUID")
    subprocess.run(["cmake", "--preset", "cuda-release", "-DBUILD_TESTING=OFF"],
                   check=True, cwd=ROOT)
    targets = ["query", "rank_engine"]
    if devices == 2 and (BIN / "CMakeFiles/nccl_exchange.dir").exists():
        targets.append("nccl_exchange")
    subprocess.run(["cmake", "--build", "--preset", "cuda-release", "--parallel", "2",
                    "--target", *targets], check=True, cwd=ROOT)
    boot = Path("/proc/sys/kernel/random/boot_id").read_bytes()
    return {"gpus": gpus, "host": socket.gethostname(), "kernel": platform.release(),
            "boot_digest": hashlib.sha256(boot.strip()).hexdigest(), "cuda": read("nvcc", "--version"),
            "compiler": read("c++", "--version").splitlines()[0], "targets": targets}


def oracle(fixture):
    args = [] if fixture == "trades-small" else ["--fixture", "join-skew", "--distribution", fixture]
    return json.loads(read(BIN / "query", "--backend", "direct", "--verify", *args))


def validate(result, expected, retry):
    if result["verified"] is not True or result["rows"] != expected:
        raise ValueError("distributed rows disagree with the single-GPU oracle")
    if result["attempt"] != 1 + int(retry) or len(result["failures"]) != int(retry):
        raise ValueError("unexpected number of attempts")
    if retry:
        failed, = result["failures"]
        if (failed["snapshot"] != result["snapshot"] or failed["query_id"] != result["query_id"]
                or failed["attempt"] != 1 or "injected rank 1" not in failed["error"]
                or any(failed["ranks"][r]["pid"] == result["ranks"][r]["pid"] for r in ("0", "1"))):
            raise ValueError("missing failure, unchanged process or inconsistent input snapshot")


def dual():
    node = prepare(2)
    records = []
    transports = ["host"]
    if "nccl_exchange" in node["targets"]:
        transports.append("nccl")
    for fixture in ("trades-small", "uniform", "concentrated", "single-key"):
        expected = oracle(fixture)
        for transport in transports:
            for strategy in ("broadcast", "shuffle"):
                print(f"Checking {fixture} {strategy} {transport}", flush=True)
                result = json.loads(read(*CLUSTER, "local", *ENGINE, "--fixture", fixture,
                                         "--exchange", strategy, "--transport", transport))
                validate(result, expected, False)
                if [result["ranks"][r]["device"] for r in ("0", "1")] != [0, 1]:
                    raise ValueError("workers did not select separate devices")
                records.append(result)
    return {"nodes": [node], "single_gpu_verified": True, "runs": records}


def worker(endpoint, rank, key):
    subprocess.run([*CLUSTER, "worker", *ENGINE, "--rank", str(rank), "--device", "0",
                    "--coordinator", endpoint], cwd=ROOT, timeout=145, check=True,
                   env={**os.environ, "WARPDB_SESSION_TOKEN": key})


def coordinate(endpoint, key, strategy, retry):
    command = [*CLUSTER, "coordinator", "--listen", endpoint, "--backend", "direct",
               "--fixture", "concentrated", "--exchange", strategy]
    if retry:
        command.append("--inject-failure")
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True,
                          env={**os.environ, "WARPDB_SESSION_TOKEN": key}) as coordinator:
        try:
            worker(endpoint, 0, key)
            output, _ = coordinator.communicate(timeout=30)
            if coordinator.returncode:
                raise RuntimeError("coordinator failed")
            # A failed attempt must never emit a second result on stdout.
            return json.loads(output)
        finally:
            if coordinator.poll() is None:
                coordinator.kill()

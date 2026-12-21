"""Select distinct GPU hosts, verify simultaneous placement and time private TCP."""

from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
from queue import Empty
import secrets
import subprocess
import sys
import time

import modal

from tools.modal_smoke import CUDA_IMAGE, ROOT, WORKDIR, base, smoke, sources

app = modal.App("warpdb-hosts")
image = sources(base.pip_install("numpy==2.2.6"))
LIMIT = 10


def text(*args):
    return subprocess.check_output(args, text=True).strip()


def identify():
    gpu = text("nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,pci.bus_id",
               "--format=csv,noheader")
    if len(gpu.splitlines()) != 1:
        raise ValueError("expected one GPU per rank")
    model, uuid, driver, memory, bus = gpu.split(", ")
    return dict(boot_digest=hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),
                gpu_uuid=uuid, model=model, driver=driver, memory=memory, bus=bus,
                provider=os.environ["MODAL_CLOUD_PROVIDER"], region=os.environ["MODAL_REGION"])


def build(rank, node, blocks, window, prices):
    binary = "gpu_host_bank" if blocks else "gpu_host_rank"
    if window:
        binary = "gpu_price_rank" if prices else "gpu_window_rank"
    start = time.monotonic()
    subprocess.run(["cmake", "--preset", "cuda-release", f"-DPython3_EXECUTABLE={sys.executable}"],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", "--preset", "cuda-release", "--parallel", "4",
                    "--target", binary], check=True, stdout=subprocess.DEVNULL)
    node.update(rank=rank, cpu=text("lscpu"), cuda=text("nvcc", "--version"),
                compiler=text("c++", "--version").splitlines()[0],
                flags=Path("build/cuda-release/CMakeFiles/warpdb_analytics.dir/flags.make").read_text(),
                build_seconds=time.monotonic()-start)
    test = "./build/cuda-release/" + binary
    subprocess.run([test, "--quick"], check=True)
    if rank == 0:
        for tool in ("memcheck", "racecheck", "initcheck", "synccheck"):
            subprocess.run(["compute-sanitizer", "--tool", tool, "--error-exitcode", "1",
                            test, "--quick"], check=True)


@app.function(image=image, gpu="A10", region="us-west", i6pn=True, cpu=(4, 4),
              memory=(8192, 16384), timeout=540, max_containers=LIMIT, retries=0)
def worker(queue, slot, assignment=None):
    os.chdir(WORKDIR)
    sys.path.insert(0, WORKDIR)
    node = identify()
    initial = node.copy()
    if assignment is None:
        queue.put((slot, node), partition="online")
        assignment = queue.get(partition=f"assign-{slot}", timeout=135)
        if assignment is None:
            return
    rank, width, secret, blocks, seed, sweep, window, prices = assignment
    print(f"Building rank {rank} of {width}", flush=True)
    build(rank, node, blocks, window, prices)
    from bench.engines.host_link import connect
    if blocks:
        from bench.engines.block_runner import run
    else:
        from bench.engines.host_runner import run
    with ExitStack() as stack:
        peers = connect(stack, queue, rank, width, secret) if width > 1 else []
        result = run(rank, width, peers, seed, sweep, window, prices) if blocks else run(rank, width, peers)
    if identify() != initial:
        raise ValueError("worker identity changed during execution")
    return node, gzip.compress(json.dumps(result, allow_nan=False).encode()) if rank == 0 else None


@app.function(image=image, gpu="A10", region="us-west", cpu=(4, 4), memory=(8192, 16384),
              timeout=600, max_containers=1, retries=0)
def acceptance():
    # Reuse the complete test driver on the same model as the host suite.
    smoke.local()


def select(queue, candidates, wanted):
    # Several containers can occupy one machine. Keep one GPU per boot
    # identity and choose the largest complete power of two available.
    deadline = time.monotonic() + 90
    chosen, boots, devices = [], set(), set()
    for _ in range(candidates):
        try:
            slot, node = queue.get(partition="online", timeout=max(.1, deadline-time.monotonic()))
        except Empty:
            break
        if node["boot_digest"] not in boots and node["gpu_uuid"] not in devices:
            chosen.append(slot)
            boots.add(node["boot_digest"])
            devices.add(node["gpu_uuid"])
            if len(chosen) == wanted:
                break
    if wanted == 1 and chosen:
        return chosen
    if len(chosen) < 2:
        raise RuntimeError("need at least two distinct Linux GPU workers")
    width = max(r for r in (2, 4, 8) if r <= len(chosen))
    return chosen[:width]


@app.function(image=image, timeout=720, max_containers=1, retries=0)
def launch(candidates, wanted, blocks, seed, sweep, window, prices):
    # Keep placement deadlines independent of the query clock.
    with modal.Queue.ephemeral() as queue:
        calls = {}
        try:
            for i in range(candidates):
                calls[i] = worker.spawn(queue, i)
            selected = select(queue, candidates, wanted)
            print(f"Verified {len(selected)} distinct hosts", flush=True)
            # Unselected candidates do no build or benchmark work. The secret
            # stays inside the ephemeral queue and never enters the artifacts.
            secret = secrets.token_bytes(32)
            for slot in set(calls).difference(selected):
                calls[slot].cancel(terminate_containers=True)
                del calls[slot]
            for rank, slot in enumerate(selected):
                queue.put((rank, len(selected), secret, blocks, seed, sweep, window, prices), partition=f"assign-{slot}")
            results = []
            for slot in selected:
                results.append(calls[slot].get(timeout=560))
                del calls[slot]
            return [row[0] for row in results], json.loads(gzip.decompress(results[0][1]))
        finally:
            for call in calls.values():
                call.cancel(terminate_containers=True)


@app.local_entrypoint()
def main(output: str, candidates: int = 8, hosts: int = 4, blocks: bool = False,
         holdout: bool = False, sweep: bool = False, window: bool = False, prices: bool = False,
         remote_assignment: bool = False):
    from bench.engines.host_evidence import load
    dest = Path(output)
    window = window or prices
    if window:
        if sweep:
            raise ValueError("choose one comparison")
        blocks = True
    if (holdout or sweep) and not blocks:
        raise ValueError("holdout and sweep experiments require --blocks")
    seed = 50 if holdout else 42
    if hosts == 1 and window:
        candidates = 1
    elif hosts not in (2, 4, 8):
        raise ValueError("one host requires --window, otherwise choose two, four or eight")
    if not hosts <= candidates <= LIMIT or dest.exists():
        raise ValueError("use enough candidates for the team, at most ten, and a fresh output path")
    if text("git", "-C", ROOT, "status", "--porcelain"):
        raise ValueError("record from a clean checkout")
    commit = text("git", "-C", ROOT, "rev-parse", "HEAD")
    start = time.monotonic()
    if hosts == 1:
        # A standalone worker needs neither peer discovery nor a live queue.
        node, raw = worker.remote(None, 0, (0, 1, None, blocks, seed, sweep, window, prices))
        nodes = [node]
        cases, samples = json.loads(gzip.decompress(raw))
    else:
        coordinate = launch.remote if remote_assignment else launch.local
        nodes, (cases, samples) = coordinate(candidates, hosts, blocks, seed, sweep, window, prices)
    meta = dict(commit=commit, image=CUDA_IMAGE, blocks=blocks, certified=blocks, pipeline=blocks, sweep=sweep,
                width=len(nodes), nodes=nodes, window=window, prices=prices, route="local" if len(nodes) == 1 else "i6pn",
                scales=sorted({int(key.split("/")[0]) for key in cases}),
                seed=seed, warmups=5, rounds=30, remote_seconds=time.monotonic()-start)
    dest.mkdir(parents=True)
    for name, data in (("manifest", meta), ("cases", cases)):
        (dest / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with (dest / "samples.jsonl").open("x") as log:
        for row in samples:
            print(json.dumps(row, allow_nan=False), file=log)
    load(dest)
    print(f"Verified {len(samples)} observations on {len(nodes)} hosts")

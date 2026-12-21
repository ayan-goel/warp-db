"""Run one-host or two-host GPU validation from a recorded checkout."""

import json
from pathlib import Path
import secrets
import subprocess

import modal

from tools import cluster_checks as checks, relay
from tools.modal_smoke import CUDA_IMAGE, ROOT, image

app = modal.App("warpdb-exchange")
LIMITS = dict(image=image, cpu=(2, 4), memory=(4096, 12288), timeout=600,
              retries=0, max_containers=1)
PRIVATE = dict(**LIMITS, region="us-east", i6pn=True)
CASES = (("broadcast", False), ("shuffle", False), ("shuffle", True))


@app.function(gpu="T4:2", **LIMITS)
def single_node():
    return checks.dual()


@app.function(gpu="T4", **PRIVATE)
def leader(queue):
    address = relay.probe(queue)
    route = "i6pn" if address else "queue"
    print(f"Selected private route: {route}", flush=True)
    node = checks.prepare(1)
    expected = checks.oracle("concentrated")
    peer = queue.get(partition="ready", timeout=180)
    # Separate Linux boot identities and GPU models distinguish two machines
    # from two workers placed on the same host.
    if (node["boot_digest"] == peer["boot_digest"]
            or node["gpus"][0].split(",")[0] == peer["gpus"][0].split(",")[0]):
        raise RuntimeError("distinct GPU hosts could not be verified")
    runs = []
    for index, (strategy, retry) in enumerate(CASES):
        endpoint = f"{address}:{7300 + index}" if address else None
        print(f"Checking {strategy} retry={retry}", flush=True)
        # Session keys stay inside the ephemeral job and out of saved results.
        key = secrets.token_hex(32)
        queue.put((endpoint, key), partition="start")
        if endpoint:
            result = checks.coordinate(endpoint, key, strategy, retry)
        else:
            result = relay.run(queue, index, retry, 0,
                               lambda local: checks.coordinate(local, key, strategy, retry))
        checks.validate(result, expected, retry)
        registered = [result["ranks"][r]["boot_digest"] for r in ("0", "1")]
        if registered != [node["boot_digest"], peer["boot_digest"]]:
            raise RuntimeError("rank map disagrees with worker registration")
        runs.append(result)
    return {"route": route, "nodes": [node, peer], "runs": runs, "single_gpu_verified": True}


@app.function(gpu=["A10", "L4", "L40S"], **PRIVATE)
def follower(queue):
    queue.put(True, partition="scheduled")
    relay.respond(queue)
    queue.put(checks.prepare(1), partition="ready")
    for index, (_, retry) in enumerate(CASES):
        endpoint, key = queue.get(partition="start", timeout=180)
        if endpoint:
            checks.worker(endpoint, 1, key)
        else:
            relay.run(queue, index, retry, 1, lambda local: checks.worker(local, 1, key))


def separate_nodes():
    with modal.Queue.ephemeral() as queue:
        other = follower.spawn(queue)
        try:
            # Avoid holding a T4 idle while the second GPU waits for capacity.
            if queue.get(partition="scheduled", timeout=180) is not True:
                raise TimeoutError("second GPU not scheduled")
            results = leader.remote(queue)
            other.get(timeout=90)
            return results
        except BaseException:
            # A failed coordinator cannot consume another worker attempt.
            other.cancel(terminate_containers=True)
            raise


@app.local_entrypoint()
def main(output: str, hosts: int = 1):
    directory = Path(output)
    if hosts not in (1, 2) or directory.exists():
        raise ValueError("choose one or two hosts and a new output directory")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise RuntimeError("commit or isolate changes before recording validation")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    result = single_node.remote() if hosts == 1 else separate_nodes()
    result.update(commit=commit, image=CUDA_IMAGE, hosts=hosts)
    directory.mkdir(parents=True)
    (directory / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {len(result['runs'])} distributed executions on {hosts} host(s).")

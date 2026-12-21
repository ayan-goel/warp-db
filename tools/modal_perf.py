"""Reproduce E2 and E3 on Modal, returning verified samples to the checkout."""

import gzip
import json
from pathlib import Path
import subprocess
import sys
import time

import modal

from tools.modal_smoke import ROOT, WORKDIR, CUDA_IMAGE, base, sources

app = modal.App("warpdb-perf")
bin_dir = Path(WORKDIR) / "build/cuda-release"
limits = dict(cpu=(4, 4), memory=(8192, 16384), timeout=900, retries=0, max_containers=1)
analytics_image = base.pip_install("numpy==2.2.6", "pandas==2.3.3", "cudf-cu12==25.10.0",
                                   extra_index_url="https://pypi.nvidia.com")


def run(*cmd, capture=False):
    print(" ".join(map(str, cmd)), flush=True)
    result = subprocess.run(cmd, cwd=WORKDIR, check=True, text=True,
                            stdout=subprocess.PIPE if capture else None)
    return result.stdout if capture else ""


def topology():
    # Device passthrough can hide PCIe switch topology. Preserve the probe
    # failure and bus IDs without assuming a link type or disabling the run.
    result = subprocess.run(["nvidia-smi", "topo", "-m"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        return f"unavailable (exit {result.returncode})\n{result.stdout}"
    return result.stdout


def build(*targets):
    start = time.monotonic()
    run("cmake", "--preset", "cuda-release", f"-DPython3_EXECUTABLE={sys.executable}")
    args = ["--target", *targets] if targets else []
    run("cmake", "--build", "--preset", "cuda-release", "--parallel", "4", *args)
    return {
        "build_seconds": time.monotonic() - start, "image": CUDA_IMAGE,
        "gpu": run("nvidia-smi", "--query-gpu=name,uuid,pci.bus_id,driver_version,memory.total,memory.free,"
                   "clocks.sm,power.limit", "--format=csv", capture=True),
        "topology": topology(),
        "cuda": run("nvcc", "--version", capture=True),
        "compiler": run("c++", "--version", capture=True).splitlines()[0],
        "flags": (bin_dir / "CMakeFiles/warpdb_gpu.dir/flags.make").read_text(),
        "cpu": run("lscpu", capture=True), "cpu_cores_requested": 4,
        "clock_policy": "Modal defaults", "warmups": 5, "samples": 30,
    }


@app.function(image=sources(base), gpu="T4", **limits)
def experiment():
    meta = build()
    run("ctest", "--preset", "cuda-release", "--no-tests=error")
    for binary in ("dag_bench", "pipeline_bench", "gpu_analytics", "gpu_tape"):
        for tool in ("memcheck", "initcheck", "racecheck", "synccheck"):
            run("compute-sanitizer", "--tool", tool, "--error-exitcode", "1",
                bin_dir / binary, "--quick")
    records = {}
    for name in ("dag", "pipeline", "holdout"):
        raw = run(bin_dir / f"{name}_bench", capture=True)
        print(f"{name} {len(raw.splitlines())} records", flush=True)
        records[f"{name}.jsonl"] = gzip.compress(raw.encode(), mtime=0)
    return meta, records


@app.function(image=sources(analytics_image), gpu="T4", **limits)
def engines():
    meta = build("gpu_analytics", "gpu_tape")
    run(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "engines_test.py")
    run(bin_dir / "gpu_analytics")
    run(bin_dir / "gpu_tape")
    return collect(meta, "compare")


@app.function(image=sources(base.pip_install("numpy==2.2.6")), gpu="T4", **limits)
def labels():
    meta = build("gpu_tape", "gpu_analytics")
    run(bin_dir / "gpu_tape")
    for tool in ("memcheck", "initcheck", "racecheck", "synccheck"):
        run("compute-sanitizer", "--tool", tool, "--error-exitcode", "1",
            bin_dir / "gpu_tape", "--quick")
    return collect(meta, "labels")


@app.function(image=sources(base.pip_install("numpy==2.2.6")), gpu="T4:2", **limits)
def scale():
    meta = build("warpdb_analytics")
    return collect(meta, "scale")


@app.function(image=sources(analytics_image), gpu="T4", **limits)
def reuse(compact=False):
    meta = build("gpu_analytics", "gpu_tape", "gpu_prepared")
    for binary in ("gpu_analytics", "gpu_tape", "gpu_prepared"):
        run(bin_dir / binary)
    for tool in ("memcheck", "initcheck", "racecheck", "synccheck"):
        run("compute-sanitizer", "--tool", tool, "--error-exitcode", "1", bin_dir / "gpu_prepared")
    return collect(meta, "compare", "--compact" if compact else "--reuse")


@app.function(image=sources(base.pip_install("numpy==2.2.6")), gpu="T4:2", **limits)
def shards():
    meta = build("gpu_prepared", "gpu_tape")
    run(bin_dir / "gpu_tape")
    run(bin_dir / "gpu_prepared")
    for tool in ("memcheck", "initcheck", "racecheck", "synccheck"):
        run("compute-sanitizer", "--tool", tool, "--error-exitcode", "1", bin_dir / "gpu_prepared")
    return collect(meta, "scale", "--reuse")


@app.function(image=sources(analytics_image), gpu="T4", **limits)
def fast(grouped=False):
    targets = ["gpu_fast_" + name for name in ("tape", "orders", "scan")]
    if grouped:
        targets.append("gpu_grouped_orders")
    meta = build(*targets, "gpu_prepared", "gpu_analytics", "gpu_tape")
    for binary in ("gpu_prepared", "gpu_analytics", "gpu_tape", *targets):
        run(bin_dir / binary)
    for binary in targets:
        for tool in ("memcheck", "initcheck", "racecheck", "synccheck"):
            run("compute-sanitizer", "--tool", tool, "--error-exitcode", "1",
                bin_dir / binary, "--quick")
    return collect(meta, "compare", "--grouped" if grouped else "--fast")


@app.function(image=sources(analytics_image), gpu="A10", **limits)
def market(once=False):
    suites = ["market_rank", "price_rank", "window_rank"]
    if once:
        suites.append("market_once")
    meta = build(*["gpu_" + s for s in suites], "test_market_once", "test_market_pack")
    meta["host_flags"] = (bin_dir / "CMakeFiles/market_cpu.dir/flags.make").read_text()
    for test in ("test_market_once", "test_market_pack"):
        run(bin_dir / test)
    for suite in suites:
        run(bin_dir / f"gpu_{suite}")
    for suite in (["market_rank", "market_once"] if once else ["market_rank", "price_rank"]):
        for tool in ("memcheck", "initcheck", "racecheck", "synccheck"):
            run("compute-sanitizer", "--tool", tool, "--error-exitcode", "1",
                bin_dir / f"gpu_{suite}", "--quick")
    return collect(meta, "once" if once else "market")


def measure_team(width, grouped=False, symbols=False):
    meta = build("gpu_fast_tape", "nccl_exchange")
    meta["width"] = width
    meta["rank_graph"] = True
    meta.update(grouped=grouped, symbols=symbols)
    # Re-run the previous one/two-device process protocol on this allocation
    # before starting the single-process experiment. Separate process lifetime
    # prevents interference between the two sets of CUDA contexts.
    run(sys.executable, "-m", "bench.engines.scale", "build/results", "--reuse")
    options = ["--grouped"] if grouped else []
    if symbols:
        options.append("--symbols")
    return collect(meta, "teams", str(width), *options)


@app.function(image=sources(base.pip_install("numpy==2.2.6")), gpu=["T4:8", "L4:8", "A100:8", "H100:8"], **limits)
def team8(grouped=False, symbols=False):
    return measure_team(8, grouped, symbols)


@app.function(image=sources(base.pip_install("numpy==2.2.6")), gpu=["T4:4", "L4:4"], **limits)
def team4():
    return measure_team(4)


@app.function(image=sources(base.pip_install("numpy==2.2.6")), gpu="T4:2", **limits)
def team2():
    return measure_team(2)


def collect(metadata, suite, *args):
    run(sys.executable, "-m", f"bench.engines.{suite}", "build/results", *args)
    files = {p.name: gzip.compress(p.read_bytes(), mtime=0)
             for p in (Path(WORKDIR) / "build/results").glob("*.json*")}
    if not files:
        raise RuntimeError("no benchmark evidence returned")
    return metadata, files


@app.local_entrypoint()
def main(suite: str, output: str):
    dest = Path(output)
    if dest.exists():
        raise FileExistsError(dest)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise RuntimeError("record from a clean checkout")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    start = time.monotonic()
    suites = {"e2": experiment, "engines": engines, "market": market, "once": market, "scale": scale, "labels": labels,
              "reuse": reuse, "compact": reuse, "shards": shards, "fast": fast,
              "grouped": fast, "symbols": team8, "rank8": team8, "team8": team8, "team4": team4, "team2": team2}
    options = {"compact": True} if suite == "compact" else {}
    if suite == "once":
        options["once"] = True
    if suite in ("grouped", "rank8"):
        options["grouped"] = True
    if suite == "symbols":
        options.update(grouped=True, symbols=True)
    meta, records = suites[suite].remote(**options)
    meta.update(commit=revision, suite=suite, remote_seconds=time.monotonic() - start)
    dest.mkdir(parents=True)
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    for filename, payload in records.items():
        (dest / filename).write_bytes(gzip.decompress(payload))
    # Keep measured records even if report validation fails locally.
    scripts = {"market": [], "once": [], "e2": [("ablation_report.py", dest), ("holdout_report.py", dest / "holdout.jsonl")],
               "labels": [("engines/label_report.py", dest)],
               "shards": [("engines/shard_report.py", dest)],
               "reuse": [("engines/reuse_report.py", dest)],
               "grouped": [("engines/fast_report.py", dest)],
               "fast": [("engines/fast_report.py", dest)],
               "compact": [("engines/reuse_report.py", dest)],
               "engines": [("engines/report.py", dest)], "scale": [("engines/scale_report.py", dest)]}
    if suite.startswith(("team", "rank", "symbols")):
        scripts[suite] = [("engines/team_report.py", dest)]
    for script, path in scripts[suite]:
        subprocess.run([sys.executable, ROOT / "bench" / script, path], check=True)

"""Validate the CPU and CUDA suites on a single ephemeral Modal GPU."""

from pathlib import Path
import json
import subprocess
import sys

import modal

ROOT = Path(__file__).resolve().parents[1]
WORKDIR = "/workspace/warpdb"
CUDA_IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu24.04"

app = modal.App("warpdb-smoke")
base = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
    .entrypoint([])
    .apt_install("cmake", "g++", "make")
    .pip_install("duckdb==2.0.1")
)

# Limit the upload to build inputs. Developer credentials, .git, and local
# build products must stay on the host.
def ignore_source(path):
    # A clean checkout can still contain ignored local experiments. Keep
    # private scratch code out of both the image and the recorded revision.
    source = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    return (source.suffix not in {".cpp", ".hpp", ".cu", ".cuh", ".sql", ".py"}
            or "local" in source.parts or source.name.startswith("scratch_")
            or ".ipynb_checkpoints" in source.parts)


def sources(image):
    if not modal.is_local():
        return image
    for name in ("CMakeLists.txt", "CMakePresets.json"):
        image = image.add_local_file(ROOT / name, f"{WORKDIR}/{name}")
    for name in ("tools/sql.py", "tools/sql_bind.py", "tools/relay.py", "tools/__init__.py"):
        image = image.add_local_file(ROOT / name, f"{WORKDIR}/{name}")
    for name in ("apps", "src", "include", "tests", "queries", "bench", "cluster"):
        image = image.add_local_dir(
            ROOT / name, f"{WORKDIR}/{name}",
            ignore=ignore_source,
        )
    return image


image = sources(base)


@app.function(image=image, gpu="T4", cpu=(2, 4), memory=(4096, 12288), timeout=600, retries=0, max_containers=1)
def smoke(benchmark: str = ""):
    print(f"Image: {CUDA_IMAGE}", flush=True)
    # Stop on the first failing command so missing hardware or tooling cannot
    # be reported as a successful validation.
    for command in (
        ["nvidia-smi"],
        ["nvcc", "--version"],
        ["cmake", "--preset", "cuda-release", f"-DPython3_EXECUTABLE={sys.executable}"],
        ["cmake", "--build", "--preset", "cuda-release", "--parallel", "2"],
        ["ctest", "--preset", "cuda-release", "--no-tests=error", "--output-on-failure"],
    ):
        print(" ".join(command), flush=True)
        subprocess.run(command, check=True, cwd=WORKDIR)

    if benchmark:
        return measure(benchmark)

    subprocess.run([sys.executable, "tools/sql.py", "--query", "build/cuda-release/query",
                    "--sql-file", "queries/turnover.sql", "--fixture", "join-skew",
                    "--distribution", "concentrated", "--backend", "direct", "--verify",
                    "--stream", "--device-budget-bytes", "8388608", "--explain", "json"],
                   check=True, cwd=WORKDIR)
    # Keep instrumentation separate from randomized sweeps. The short cases
    # still exercise warp tails, multilevel scans, and repeated reuse.
    full = ("scan", "selection", "query", "replay", "graph", "stream", "partition", "window_rank", "price_rank", "market_rank", "market_once")
    for suite in ("tests", "arena", *full):
        tools = ("memcheck", "initcheck", "racecheck", "synccheck")
        for tool in tools if suite in full else ("memcheck",):
            command = ["compute-sanitizer", "--tool", tool, "--error-exitcode", "1"]
            if tool == "memcheck":
                command.extend(["--leak-check", "full"])
            command.extend([f"./build/cuda-release/gpu_{suite}", "--quick"])
            print(" ".join(command), flush=True)
            subprocess.run(command, check=True, cwd=WORKDIR)


def measure(benchmark):
    import shutil

    def read(*command):
        return subprocess.check_output(command, cwd=WORKDIR, text=True).strip()

    metadata = {
        "image": CUDA_IMAGE,
        "gpu": read("nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free,clocks.sm,power.limit",
                    "--format=csv"),
        "cpu": read("lscpu"),
        "compiler": read("c++", "--version"),
        "toolkit": read("nvcc", "--version"),
        "flags": read("cat", "build/cuda-release/CMakeFiles/warpdb_gpu.dir/flags.make"),
        "profilers": {name: shutil.which(name) for name in ("nsys", "ncu")},
        "block_size": 128, "matches_per_tile": 4096, "warmups": 5, "rounds": 30,
        "clock_policy": "worker defaults", "timing": "CUDA events around expansion submission",
    }
    if benchmark == "profile":
        metadata.update(warmups=1, rounds=1, timing="Host time and CUDA stream markers per phase")
        traces = {"phases": read("./build/cuda-release/phase_trace")}
        tracer = Path(WORKDIR) / "build/cuda-release/cupti_trace"
        # Isolate driver failures so the independent instrumented trace survives.
        if tracer.exists():
            run = subprocess.run([tracer], cwd=WORKDIR, text=True, capture_output=True)
            metadata.update(cupti_exit=run.returncode, cupti_log=run.stderr)
            if run.stdout.strip():
                traces["cupti"] = run.stdout.strip()
        else:
            metadata["cupti_log"] = "CUPTI 12.8 target unavailable"
        return metadata, traces
    if benchmark == "e1":
        return metadata, {"e1": read("./build/cuda-release/expansion_bench")}
    metadata["timing"] = {
        "latency": "Host inputs ready through host results, including setup and transfers",
        "tiles": "CUDA events around expansion, explicit per-record block and tile sizes",
        "workers": "One diagnostic launch with per-block global timer readings",
    }
    return metadata, {name: read(f"./build/cuda-release/{name}_bench")
                      for name in ("latency", "tiles", "worker")}


@app.local_entrypoint()
def main(output: str = "", suite: str = "e1"):
    if suite not in ("e1", "comparison", "profile"):
        raise ValueError("Choose e1, comparison or profile")
    if not output:
        smoke.remote()
        return

    # Never overwrite a previous experiment or attribute local edits to HEAD.
    directory = Path(output)
    if directory.exists():
        raise FileExistsError(directory)
    subprocess.run(["git", "diff", "--quiet", "HEAD"], check=True, cwd=ROOT)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    metadata, results = smoke.remote(suite)
    metadata["commit"] = commit
    directory.mkdir(parents=True)
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    scripts = {"e1": "report.py", "tiles": "tiles_report.py", "latency": "latency_report.py",
               "worker": "worker_report.py"}
    # Preserve every sample before rendering. A report failure must not
    # discard the other experiments or require another GPU allocation.
    for name, raw in results.items():
        (directory / f"{name}.jsonl").write_text(raw + "\n")
    if suite == "profile":
        subprocess.run([sys.executable, ROOT / "bench/profile_report.py", directory], check=True)
        if metadata.get("cupti_exit") not in (None, 0, 2):
            raise RuntimeError("CUPTI process failed, see saved manifest")
        return
    for name in results:
        args = [sys.executable, ROOT / "bench" / scripts[name], directory / f"{name}.jsonl"]
        if name in ("e1", "latency"):
            args.extend(["--metadata", manifest])
        subprocess.run(args, check=True)

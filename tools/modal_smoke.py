"""Validate the CPU and CUDA suites on a single ephemeral Modal GPU."""

from pathlib import Path
import subprocess
import sys

import modal

ROOT = Path(__file__).resolve().parents[1]
WORKDIR = "/workspace/warpdb"
CUDA_IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu24.04"

app = modal.App("warpdb-smoke")
image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
    .entrypoint([])
    .apt_install("cmake", "g++", "make")
    .pip_install("duckdb==2.0.1")
)

# Limit the upload to build inputs. Developer credentials, .git, and local
# build products must stay on the host.
if modal.is_local():
    for name in ("CMakeLists.txt", "CMakePresets.json"):
        image = image.add_local_file(ROOT / name, f"{WORKDIR}/{name}")
    for name in ("apps", "src", "include", "tests", "queries"):
        image = image.add_local_dir(
            ROOT / name, f"{WORKDIR}/{name}",
            ignore=lambda path: path.suffix not in {".cpp", ".hpp", ".cu", ".cuh", ".sql", ".py"},
        )


@app.function(image=image, gpu="T4", cpu=(2, 4), memory=(4096, 12288), timeout=600, retries=0, max_containers=1)
def smoke():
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

    # Keep instrumentation separate from randomized sweeps. The short cases
    # still exercise warp tails, multilevel scans, and repeated reuse.
    for suite in ("tests", "arena", "scan", "selection", "query", "replay"):
        tools = ("memcheck", "initcheck", "racecheck", "synccheck")
        for tool in tools if suite in ("scan", "selection", "query", "replay") else ("memcheck",):
            command = ["compute-sanitizer", "--tool", tool, "--error-exitcode", "1"]
            if tool == "memcheck":
                command.extend(["--leak-check", "full"])
            command.extend([f"./build/cuda-release/gpu_{suite}", "--quick"])
            print(" ".join(command), flush=True)
            subprocess.run(command, check=True, cwd=WORKDIR)

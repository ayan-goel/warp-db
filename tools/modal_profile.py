"""Capture a CUDA timeline and hardware counters independently of latency runs."""

import json
from pathlib import Path
import subprocess
import sys

import modal

ROOT = Path(__file__).resolve().parents[1]
WORKDIR = "/workspace/warpdb"
app = modal.App("warpdb-profile")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("cmake", "g++", "make")
    .pip_install("duckdb==2.0.1")
    .apt_install("cuda-nsight-systems-13-2", "cuda-nsight-compute-13-2")
)

# Send just the build inputs. Profiles must never contain local credentials.
if modal.is_local():
    for name in ("CMakeLists.txt", "CMakePresets.json"):
        image = image.add_local_file(ROOT / name, f"{WORKDIR}/{name}")
    for name in ("apps", "src", "include", "bench"):
        image = image.add_local_dir(
            ROOT / name, f"{WORKDIR}/{name}",
            ignore=lambda path: path.suffix not in {".cpp", ".hpp", ".cu", ".cuh"},
        )


@app.function(image=image, gpu="T4", cpu=(2, 4), memory=(4096, 12288),
              timeout=600, retries=0, max_containers=1)
def capture():
    subprocess.run(["cmake", "--preset", "cuda-release", "-DBUILD_TESTING=OFF",
                    "-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc"],
                   cwd=WORKDIR, check=True)
    subprocess.run(["cmake", "--build", "--preset", "cuda-release", "--target", "query",
                    "--parallel", "2"], cwd=WORKDIR, check=True)
    query = ["./build/cuda-release/query", "--fixture", "join-skew", "--distribution",
             "concentrated", "--backend", "persistent", "--verify"]
    subprocess.run(query, cwd=WORKDIR, check=True)

    # A timeline can succeed even when counters are unavailable. Keep both
    # outcomes so the caller can inspect the valid partial capture.
    results = {}
    for tool, flags, filename in (
        ("nsys", ["profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                  "--output=warpdb"], "warpdb.nsys-rep"),
        ("ncu", ["--set", "basic", "--kernel-name", "regex:workers", "--launch-count", "1",
                 "--export", "warpdb"], "warpdb.ncu-rep"),
    ):
        try:
            binary = Path("/usr/local/cuda-13.2/bin", tool)
            version = subprocess.check_output([binary, "--version"], text=True)
            run = subprocess.run([binary, *flags, *query], cwd=WORKDIR, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, timeout=120)
            log = version + run.stdout
            artifact = Path(WORKDIR, filename)
            valid = run.returncode == 0 and artifact.is_file() and artifact.stat().st_size > 0
            if valid and tool == "nsys":
                summary = subprocess.run([binary, "stats", "--report",
                                          "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum", filename],
                                         cwd=WORKDIR, capture_output=True, text=True)
                log += summary.stdout + summary.stderr
                valid = summary.returncode == 0 and "workers" in summary.stdout
            results[tool] = (valid, log, artifact.read_bytes() if artifact.is_file() else b"")
        except (OSError, subprocess.TimeoutExpired) as exc:
            results[tool] = (False, str(exc), b"")
    return results


@app.local_entrypoint()
def main(output: str):
    directory = Path(output)
    if directory.exists():
        raise FileExistsError(directory)
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    results = capture.remote()
    directory.mkdir(parents=True)
    status = {"commit": commit}
    for name in ("nsys", "ncu"):
        valid, log, data = results[name]
        print(log)
        (directory / f"{name}.log").write_text(log)
        if data:
            (directory / f"warpdb.{name}-rep").write_bytes(data)
        status[name] = valid
    (directory / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    if not all(status.values()):
        sys.exit("Profiler coverage incomplete. Inspect the saved logs.")

# 029 · Publish measured figures and separate benchmark tooling

Accepted · 2026-12-21

## Context

The Python measurement harness and report generators account for a large share of repository bytes. Reviewers need the scripts to regenerate workloads and confirm reported timings. The README needs plots that can be recreated from the published measurements.

## Decision

Use [Matplotlib](../../bench/engines/figures.py) with a headless backend for the README. Plot medians after validation. Use a labeled logarithmic axis for the engine latency range. Plot each scaling series relative to its own one-device median, retaining sub-unit observations. Show absolute latency on separate labeled axes to compare replicated and partitioned labels within each layout. Annotate the lowest observed median in each panel. Keep only the timing boundary under the engine comparison title and the hardware label under the GPU count and multi-host titles. The surrounding text records the workload and sampling method. Pin the plotting dependency separately from the engine and CPU test requirements.

Keep every reproducibility script in version control. Use the [GitHub Linguist override](https://github.com/github-linguist/linguist/blob/main/docs/overrides.md) for Python files under `bench/` only. Leave the SQL tools, cluster runtime and tests subject to ordinary detection. Ignore local scratch scripts, generated datasets, local notebooks, plot caches and the optional `bench/local/` directory. Exclude scratch scripts and local experiments from the Modal source upload too.

## Tradeoffs

GitHub's breakdown describes the repository excluding the Python benchmark harness. It does not measure execution time or total source volume. Dropping tracked scripts would break reproducibility. Historical reports retain their existing charts and recorded source revisions.

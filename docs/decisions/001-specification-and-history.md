# 001 · Keep the current design in SPEC.md

Accepted · 2026-12-20

## Context

The original specification covers several releases. As implementation progresses, developers need to distinguish the agreed design from work that has passed its exit tests.

## Decision

[SPEC.md](../../SPEC.md) defines the current contract and implementation status. The [progress log](../progress.md) records what changed and how it was checked. Numbered decision records explain each design choice and preserve the reasons for later revisions. Update the specification and documentation with every change.

## Tradeoffs

Maintaining a separate roadmap in the README would give readers two places to check for exact requirements. Keep the README at the release summary level and link to the specification for details. Updating the records together adds a small review step and lets readers trace a change without reconstructing it from commit history.

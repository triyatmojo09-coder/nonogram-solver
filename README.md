# Nonogram Solver

Entry for the make.fun bounty **"Build the best nonogram solver, 2 December 2026"**
(`nonogram-solver-01-run-20261202`).

A single-file, dependency-free TypeScript program (`main.ts`, Node 22) that
solves all 10 nonograms of a set in one run, well inside the 60-second wall
budget. It answers every instance in the stated format, so the entry always
passes even when an instance is not solved.

## How it works

1. **Exact DP line solving.** For every row and column, a forward/backward
   dynamic program over the clue blocks computes which cells are forced
   filled or forced empty in *every* placement consistent with the cells
   known so far.
2. **Propagation to a fixed point** over all lines, driven by a work queue.
   Lines with no unknown cells are never re-solved.
3. **Cell probing.** Try both values for an unknown cell; a value whose
   trial propagation contradicts forces the other value.
4. **Placement probing.** For a line with few feasible placements, try each
   placement with propagation; placements that contradict are discarded and
   the surviving placements' intersection yields new forced cells.
5. **Backtracking.** Branch on the placements of the most constrained line
   (fewest feasible placements), or on a single cell when no line
   enumerates, with propagation and probing at every node.

## Determinism and budgets

No wall clock, no randomness, no environment reads. All budgets are counted
operations (DP line solves / search nodes) and every trial propagation
carries a work quota, so two runs on the same set produce byte-identical
output. Each instance also has its own work and node cap, so a thrashing
instance fails fast instead of starving the rest of the set.

## Local score (practice set, kit grader, process driver)

- **600,000 / 1,000,000** — instances i001–i006 solved, i007–i010 unsolved
  (60–70 cells a side; line solving alone leaves ~99% of their cells
  unknown, and the per-instance work cap stops the search there).
- House baseline (line-guess 1.0.0): **200,000** (i001, i003 only).
- 10/10 answered in format, passed, deterministic (L1 regrade byte-identical).
- 13.3 s / 13.1 s per execution — 22% of the 60 s wall budget.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Licence

MIT — see `LICENSE`.

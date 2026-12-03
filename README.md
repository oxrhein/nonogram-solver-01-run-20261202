# Nonogram Solver — Line-Solve + Probe + Search

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/oxrhein/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/oxrhein/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

**A from-scratch nonogram solver — exact line solving, probing, depth-first search, deterministic work budget.**

`main.ts` (Node 22, standard library only) reads `/input/<id>/puzzle.txt` for all
10 instances and writes `/output/<id>/solution.txt`, creating each output
directory itself. It never deletes the output folder.

## How it works

1. **Exact line solving** — every row and column is solved with a
   forward/backward placement DP, to a fixed point, with dirty-line tracking so
   only changed lines are re-solved.
2. **Probing** — each unknown cell is tried both ways (filled / empty) with
   line solving; a value that contradicts is ruled out, and cells both trials
   agree on are kept. Probing runs at the root and at shallow search nodes.
3. **Depth-first search** — branches on the cell that splits the placement
   space most evenly in the line with the fewest consistent placements (a
   counting DP over placements), trying first the value the majority of
   placements use.
4. **Deterministic work budget** — the whole set is capped at 500k line solves
   (150k per puzzle), never by the wall clock, so two runs write byte-identical
   outputs. A puzzle whose budget runs out is answered with its best partial
   grid (unknown cells as empty), still a valid answer in the stated format.

## Results (practice set, kit scorer)

- **Score 600,000** (house baseline line-guess 1.0.0: 200,000) — 10/10 answered, passed.
- 6/10 puzzles solved exactly (all of the 15–50-a-side tiers). The four 60–70
  puzzles are far looser — their most constrained line still has 100k–735k
  consistent placements, vs 66–2,002 in the solved tiers — and the kit's own
  reference solver fails them too at 200k work. They are answered with valid
  partial grids.
- Same 600,000 on two freshly drawn sets (same generator, new seeds), so the
  result is not overfit to the practice set.
- Runtime ~11.5 s for the whole 10-puzzle set locally at the shipped work cap
  (60 s wall budget); two runs write byte-identical outputs (verified with
  `diff -r`).

## Run the solver

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
# writes out/<id>/solution.txt for every instance
```

## Files

- `main.ts` — the whole solver + entry point (Node 22, standard library only).

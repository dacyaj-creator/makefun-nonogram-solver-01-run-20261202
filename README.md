# Nonogram solver

A solver for make.fun's "Build the best nonogram solver, 2 December 2026"
bounty. One run of `node main.ts` answers all 10 instances of a set: it
reads `/input/<id>/puzzle.txt` for each instance and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## How it works

1. **Exact line solving.** For every row and column, a forward/backward
   placement DP works out which cells are the same in every placement of
   the clue that is consistent with the cells already known. Those cells
   are fixed.
2. **Propagation.** Line solving repeats over dirty rows and columns
   until nothing moves.
3. **Probing.** Every unknown cell is tried both ways; a value that
   contradicts is ruled out, and the cells both trials agree on are
   fixed (the whole propagated grid of the surviving trial is kept).
4. **Depth-first search.** When propagation and probing stall, the solver
   branches on the whole placement set of the line with the fewest
   unknown cells (or, when that line has too many placements, on a single
   cell of it), propagating again at every node.

The search budget counts work (search nodes and probe trials), never the
clock, and the traversal order is fixed, so two runs on the same set write
identical bytes. Each puzzle also has its own node and trial cap, so one
hard puzzle cannot starve the rest of the set. Only Node built-in modules
are used, and the whole program is a single file, `main.ts`.

## Testing on the practice set

From the kit directory:

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node /path/to/main.ts
```

Then check each `out/<id>/solution.txt` against the puzzle in
`practice/input/<id>/puzzle.txt`: every row and column of the answer must
reproduce its clue exactly.

Practice result: 6 of 10 solved (i001–i006), in about 10 seconds for the
whole set, and two runs write byte-identical outputs. The four largest
puzzles (i007–i010, 60×66 and up) have millions of placements per line,
so propagation fixes almost nothing there and the work budget runs out;
they are still answered in the required format, with the cells the
solver could determine. The house baseline (line-guess 1.0.0) solves
only 2 of 10 on the same practice set.

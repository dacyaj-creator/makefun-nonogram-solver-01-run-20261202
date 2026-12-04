// A nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// One run answers all 10 instances of a set. For each puzzle it combines:
//   1. exact line solving - for every row and column, a forward/backward
//      placement DP finds the cells that are the same in every placement
//      consistent with the clue and the cells already known;
//   2. propagation - line solving repeats over dirty rows and columns until
//      nothing moves;
//   3. probing - every unknown cell is tried both ways; a value that
//      contradicts is ruled out, and cells both trials agree on are fixed;
//   4. depth-first search - when propagation and probing stall, it branches
//      on the whole placement set of the line with the fewest consistent
//      placements among the most constrained lines (or, when no inspected
//      line has a countable placement list, on a single cell of the most
//      constrained line), propagating again at every node.
//
// All budgets count work (search nodes and probe trials), never the clock,
// and the traversal order is fixed, so two runs on the same set write
// identical bytes. Only Node built-in modules are used. Scratch buffers are
// allocated once per puzzle and reused, so a search node costs no fresh
// large allocations.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Search nodes allowed in total across the whole set, and per puzzle. One
// node is one visit of the depth-first search: one propagation to a fixed
// point plus one branch choice. Puzzles are solved smallest first so the
// budget is spent where it is most likely to finish a puzzle.
const TOTAL_NODE_BUDGET = 30000;
const NODE_CAP_PER_PUZZLE = 1200;

// Probe trials allowed in total across the whole set, and per puzzle. One
// trial is one unknown cell tried one way, propagated on a copy.
const TOTAL_TRIAL_BUDGET = 80000;
const TRIAL_CAP_PER_PUZZLE = 20000;

// Placements enumerated at most for one line when the search looks for a
// line to branch on. A line with more placements than this counts as
// "many" and is skipped in favour of a tighter line.
const BRANCH_PLACEMENT_CAP = 64;

// Lines the search inspects when it looks for a line to branch on: the
// ones with the fewest unknown cells, since a line with few placements
// almost always has few unknowns too.
const BRANCH_LINES_TO_TRY = 16;

// ---------------------------------------------------------------------------
// Reading a puzzle and writing an answer
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  const readClue = (line) => {
    const trimmed = line.trim();
    if (trimmed === '0' || trimmed === '') return [];
    return trimmed.split(/\s+/).map(Number);
  };
  const rowClues = [];
  for (let y = 0; y < height; y++) rowClues.push(readClue(lines[1 + y]));
  const colClues = [];
  for (let x = 0; x < width; x++) colClues.push(readClue(lines[1 + height + x]));
  return { width, height, rowClues, colClues };
}

function gridText(puzzle, grid) {
  const { width, height } = puzzle;
  const out = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Checking a finished grid against its clues
// ---------------------------------------------------------------------------

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function cluesMatch(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verifyGrid(puzzle, grid) {
  const { width, height, rowClues, colClues } = puzzle;
  for (let y = 0; y < height; y++) {
    if (!cluesMatch(lineClueOf(grid.subarray(y * width, (y + 1) * width)), rowClues[y])) return false;
  }
  const column = new Int8Array(height);
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) column[y] = grid[y * width + x];
    if (!cluesMatch(lineClueOf(column), colClues[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Per-puzzle workspace: scratch buffers reused by every line solve
// ---------------------------------------------------------------------------

function makeWorkspace(puzzle) {
  const maxLen = Math.max(puzzle.width, puzzle.height);
  let maxBlocks = 0;
  for (const clue of puzzle.rowClues) if (clue.length > maxBlocks) maxBlocks = clue.length;
  for (const clue of puzzle.colClues) if (clue.length > maxBlocks) maxBlocks = clue.length;
  return {
    rowBuf: new Int8Array(puzzle.width),
    rowOut: new Int8Array(puzzle.width),
    colBuf: new Int8Array(puzzle.height),
    colOut: new Int8Array(puzzle.height),
    emptyBefore: new Int32Array(maxLen + 1),
    filledBefore: new Int32Array(maxLen + 1),
    fwd: new Uint8Array((maxBlocks + 1) * (maxLen + 1)),
    bwd: new Uint8Array((maxBlocks + 1) * (maxLen + 2)),
    canEmpty: new Uint8Array(maxLen),
    fillMark: new Int32Array(maxLen + 1),
  };
}

// ---------------------------------------------------------------------------
// One line solved exactly
// ---------------------------------------------------------------------------
//
// `line` holds UNKNOWN / FILLED / EMPTY per cell, `clue` the block lengths.
// `out` receives the cells every placement consistent with both agrees on:
// FILLED where every placement fills the cell, EMPTY where every placement
// leaves it empty, UNKNOWN where placements disagree. Returns false when no
// placement fits at all (a contradiction). `ws` carries the scratch
// buffers, reused across calls.
//
// Two tables drive it. fwd[j][i] says blocks 0..j-1 fit inside cells
// [0, i); bwd[j][i] says blocks j..k-1 fit inside cells [i, L). A cell can
// be empty when some split of the blocks around it fits on both sides; a
// cell can be filled when some block covers it with fitting blocks on both
// sides. Prefix counts answer "does this span hold a known cell" in O(1).
function solveLine(line, clue, out, ws) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = ws;
  const fwdStride = L + 1;
  const bwdStride = L + 2;
  // The tables are reused across calls with different line lengths, and
  // the cells no call writes (fwd[j][0] for j >= 1, bwd[j][L] for j < k)
  // would otherwise keep stale values from a call with another stride:
  // clear just those cells first so every cell read was written by this
  // call. All other cells are overwritten below before they are read.
  for (let j = 1; j <= k; j++) fwd[j * fwdStride] = 0;
  for (let j = 0; j < k; j++) bwd[j * bwdStride + L] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const hasEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] > 0;
  const hasFilled = (a, b) => filledBefore[b] - filledBefore[a] > 0;

  for (let i = 0; i <= L; i++) fwd[i] = hasFilled(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * fwdStride;
    const prev = (j - 1) * fwdStride;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[row + i - 1]) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && !hasEmpty(s, i)) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
        }
      }
      fwd[row + i] = ok;
    }
  }
  if (!fwd[k * fwdStride + L]) return false;

  for (let i = 0; i <= L; i++) bwd[k * bwdStride + i] = hasFilled(i, L) ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * bwdStride;
    const next = (j + 1) * bwdStride;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[row + i + 1]) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && !hasEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * bwdStride + e] ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
        }
      }
      bwd[row + i] = ok;
    }
  }

  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * fwdStride + c] && bwd[j * bwdStride + c + 1]) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (hasEmpty(s, s + len)) continue;
      let leftOk;
      if (j === 0) leftOk = fwd[s] === 1;
      else leftOk = s >= 1 && line[s - 1] !== FILLED && fwd[j * fwdStride + s - 1] === 1;
      if (!leftOk) continue;
      const e = s + len;
      let rightOk;
      if (j === k - 1) rightOk = bwd[k * bwdStride + e] === 1;
      else rightOk = e < L && line[e] !== FILLED && bwd[(j + 1) * bwdStride + e + 1] === 1;
      if (!rightOk) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let covering = 0;
  for (let c = 0; c < L; c++) {
    covering += fillMark[c];
    if (line[c] === FILLED) {
      out[c] = FILLED;
      continue;
    }
    if (line[c] === EMPTY) {
      out[c] = EMPTY;
      continue;
    }
    const canFill = covering > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = canFill && !canBeEmpty ? FILLED : !canFill && canBeEmpty ? EMPTY : UNKNOWN;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point
// ---------------------------------------------------------------------------

function propagate(puzzle, grid, rowDirty, colDirty, ws) {
  const { width, height, rowClues, colClues } = puzzle;
  const { rowBuf, rowOut, colBuf, colOut } = ws;
  for (;;) {
    let changed = false;
    for (let y = 0; y < height; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < width; x++) rowBuf[x] = grid[y * width + x];
      if (!solveLine(rowBuf, rowClues[y], rowOut, ws)) return 'contradiction';
      for (let x = 0; x < width; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * width + x] = rowOut[x];
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < width; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < height; y++) colBuf[y] = grid[y * width + x];
      if (!solveLine(colBuf, colClues[x], colOut, ws)) return 'contradiction';
      for (let y = 0; y < height; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * width + x] = colOut[y];
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(puzzle, grid) ? 'solved' : 'contradiction';
}

// ---------------------------------------------------------------------------
// Probing: try every unknown cell both ways at the root
// ---------------------------------------------------------------------------

// One trial: the grid with `cell` set to `value`, propagated on a copy.
function trial(puzzle, grid, cell, value, ws) {
  const g = grid.slice();
  g[cell] = value;
  const rowDirty = new Uint8Array(puzzle.height);
  const colDirty = new Uint8Array(puzzle.width);
  rowDirty[(cell / puzzle.width) | 0] = 1;
  colDirty[cell % puzzle.width] = 1;
  const status = propagate(puzzle, g, rowDirty, colDirty, ws);
  return { status, grid: g };
}

// Probe the grid in place: a value that contradicts is ruled out, and
// the whole propagated grid of the surviving trial is adopted (every
// solution must extend it); cells both trials agree on are fixed; and it
// repeats while a pass moves anything, bounded only by the trial budget.
// Returns 'solved', 'stuck' or 'contradiction'.
function probeRoot(puzzle, grid, ws, budget) {
  const { width, height } = puzzle;
  for (;;) {
    const rowDirty = new Uint8Array(height).fill(1);
    const colDirty = new Uint8Array(width).fill(1);
    const status = propagate(puzzle, grid, rowDirty, colDirty, ws);
    if (status !== 'stuck') return status;
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.trials >= budget.trialLimit) return 'stuck';
      budget.trials++;
      const a = trial(puzzle, grid, cell, FILLED, ws);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      if (budget.trials >= budget.trialLimit) return 'stuck';
      budget.trials++;
      const b = trial(puzzle, grid, cell, EMPTY, ws);
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
        continue;
      }
      let agreed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          agreed = true;
        }
      }
      if (agreed) moved = true;
    }
    if (!moved) return 'stuck';
  }
}

// ---------------------------------------------------------------------------
// Enumerating the placements of one line
// ---------------------------------------------------------------------------

// Every placement of `clue` on `line` consistent with the cells already
// known, as Uint8Array values 0 (empty) / 1 (filled), in left-to-right
// order. Stops after `cap` placements; `capped` says more may exist.
function enumeratePlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const list = [];
  let capped = false;
  const cur = new Uint8Array(L);
  // need[j]: cells the blocks j..k-1 need at minimum, separators included.
  const need = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) need[j] = clue[j] + (j + 1 < k ? 1 + need[j + 1] : 0);
  const rec = (j, pos) => {
    if (capped) return;
    if (list.length >= cap) {
      capped = true;
      return;
    }
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      list.push(cur.slice());
      return;
    }
    const len = clue[j];
    const lastStart = L - need[j];
    for (let s = pos; s <= lastStart; s++) {
      let gapBad = false;
      for (let i = pos; i < s; i++) {
        if (line[i] === FILLED) {
          gapBad = true;
          break;
        }
      }
      if (gapBad) break;
      let blockBad = false;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          blockBad = true;
          break;
        }
      }
      if (blockBad) continue;
      if (j < k - 1 && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = 1;
      // The next block starts after a mandatory separator cell, except
      // after the last block, which has none: the cells after it are all
      // gaps and the base case must see them.
      rec(j + 1, s + len + (j < k - 1 ? 1 : 0));
      for (let i = s; i < s + len; i++) cur[i] = 0;
      if (capped) return;
    }
  };
  rec(0, 0);
  return { list, capped };
}

// ---------------------------------------------------------------------------
// Depth-first search
// ---------------------------------------------------------------------------

// The branch choice for a stalled grid. Among the lines with the fewest
// unknown cells, it counts each line's consistent placements (capped) and
// returns the line with the fewest placements together with its placement
// list, so the search branches on a tight line. When no inspected line
// has a countable placement list, it falls back to a single cell of the
// line with the fewest unknown cells. Rows come before columns, lowest
// index first, so the choice is deterministic.
//
// Returns { mode: 'placements', kind, index, list } or
// { mode: 'cell', cell }.
function pickBranchLine(puzzle, grid) {
  const { width, height, rowClues, colClues } = puzzle;
  // Lines ranked by unknown cells: rows first, then columns, lowest index
  // first on ties.
  const ranked = [];
  for (let y = 0; y < height; y++) {
    let n = 0;
    for (let x = 0; x < width; x++) if (grid[y * width + x] === UNKNOWN) n++;
    if (n > 0) ranked.push({ kind: 0, index: y, unknowns: n });
  }
  for (let x = 0; x < width; x++) {
    let n = 0;
    for (let y = 0; y < height; y++) if (grid[y * width + x] === UNKNOWN) n++;
    if (n > 0) ranked.push({ kind: 1, index: x, unknowns: n });
  }
  ranked.sort((a, b) => a.unknowns - b.unknowns || a.kind - b.kind || a.index - b.index);
  const lineBuf = new Int8Array(Math.max(width, height));
  let best = null;
  let cap = BRANCH_PLACEMENT_CAP;
  const tried = Math.min(BRANCH_LINES_TO_TRY, ranked.length);
  for (let t = 0; t < tried; t++) {
    const { kind, index } = ranked[t];
    const len = kind === 0 ? width : height;
    const clue = kind === 0 ? rowClues[index] : colClues[index];
    if (kind === 0) {
      for (let x = 0; x < width; x++) lineBuf[x] = grid[index * width + x];
    } else {
      for (let y = 0; y < height; y++) lineBuf[y] = grid[y * width + index];
    }
    const found = enumeratePlacements(lineBuf.subarray(0, len), clue, cap);
    if (!found.capped && (!best || found.list.length < best.list.length)) {
      best = { kind, index, list: found.list };
      if (found.list.length <= 2) break;
      cap = found.list.length;
    }
  }
  if (best && best.list.length >= 2) {
    return { mode: 'placements', kind: best.kind, index: best.index, list: best.list };
  }
  // Fallback: the first unknown cell of the most constrained line.
  const first = ranked[0];
  let cell = -1;
  if (first.kind === 0) {
    for (let x = 0; x < width; x++) {
      if (grid[first.index * width + x] === UNKNOWN) {
        cell = first.index * width + x;
        break;
      }
    }
  } else {
    for (let y = 0; y < height; y++) {
      if (grid[y * width + first.index] === UNKNOWN) {
        cell = y * width + first.index;
        break;
      }
    }
  }
  return { mode: 'cell', cell };
}

// Returns a solved grid, false on contradiction, or null when the shared
// node budget runs out (the caller then answers with the partial grid).
function dfs(puzzle, grid, rowDirty, colDirty, ws, budget) {
  if (budget.exhausted) return null;
  if (budget.nodes >= budget.limit) {
    budget.exhausted = true;
    return null;
  }
  budget.nodes++;
  const { width, height } = puzzle;
  const status = propagate(puzzle, grid, rowDirty, colDirty, ws);
  if (status === 'solved') return grid;
  if (status === 'contradiction') return false;

  const pick = pickBranchLine(puzzle, grid);
  if (pick.mode === 'placements') {
    for (const placement of pick.list) {
      const next = grid.slice();
      const nextRowDirty = new Uint8Array(height);
      const nextColDirty = new Uint8Array(width);
      if (pick.kind === 0) {
        for (let x = 0; x < width; x++) {
          const cell = pick.index * width + x;
          if (next[cell] === UNKNOWN) {
            next[cell] = placement[x] ? FILLED : EMPTY;
            nextColDirty[x] = 1;
          }
        }
      } else {
        for (let y = 0; y < height; y++) {
          const cell = y * width + pick.index;
          if (next[cell] === UNKNOWN) {
            next[cell] = placement[y] ? FILLED : EMPTY;
            nextRowDirty[y] = 1;
          }
        }
      }
      const result = dfs(puzzle, next, nextRowDirty, nextColDirty, ws, budget);
      if (result === null) return null;
      if (result) return result;
    }
    return false;
  }

  // No tight line to branch on: branch on a single cell instead, filled
  // first, then empty.
  const cell = pick.cell;
  for (const value of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[cell] = value;
    const nextRowDirty = new Uint8Array(height);
    const nextColDirty = new Uint8Array(width);
    nextRowDirty[(cell / width) | 0] = 1;
    nextColDirty[cell % width] = 1;
    const result = dfs(puzzle, next, nextRowDirty, nextColDirty, ws, budget);
    if (result === null) return null;
    if (result) return result;
  }
  return false;
}

// Solve one puzzle: propagate, probe, then search while budget remains.
// Always returns a grid (a solved one, or the partial grid when the budget
// runs out); the caller writes it either way so the answer stays in the
// stated format.
function solvePuzzle(puzzle, budget) {
  const { width, height } = puzzle;
  const ws = makeWorkspace(puzzle);
  const grid = new Int8Array(width * height);
  // Narrow the shared budgets to this puzzle's caps for the exact
  // methods, then restore them, so one puzzle cannot starve the rest.
  const savedNodeLimit = budget.limit;
  const savedTrialLimit = budget.trialLimit;
  budget.limit = Math.min(savedNodeLimit, budget.nodes + NODE_CAP_PER_PUZZLE);
  budget.trialLimit = Math.min(savedTrialLimit, budget.trials + TRIAL_CAP_PER_PUZZLE);
  try {
    const rowDirty = new Uint8Array(height).fill(1);
    const colDirty = new Uint8Array(width).fill(1);
    let status = propagate(puzzle, grid, rowDirty, colDirty, ws);
    if (status !== 'stuck') return grid;
    status = probeRoot(puzzle, grid, ws, budget);
    if (status !== 'stuck') return grid;
    if (budget.nodes < budget.limit) {
      const found = dfs(puzzle, grid, new Uint8Array(height), new Uint8Array(width), ws, budget);
      if (found) return found;
    }
  } finally {
    budget.limit = savedNodeLimit;
    budget.trialLimit = savedTrialLimit;
  }
  return grid;
}

// ---------------------------------------------------------------------------
// One run over the whole set
// ---------------------------------------------------------------------------

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const jobs = ids.map((id) => ({
    id,
    puzzle: parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8')),
  }));
  // Smallest first, so the shared budget finishes the easy puzzles before
  // the big ones get their turn. Ties keep the input order.
  jobs.sort(
    (a, b) =>
      a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height ||
      (a.id < b.id ? -1 : a.id > b.id ? 1 : 0),
  );
  const budget = {
    nodes: 0,
    limit: TOTAL_NODE_BUDGET,
    trials: 0,
    trialLimit: TOTAL_TRIAL_BUDGET,
    exhausted: false,
  };
  for (const { id, puzzle } of jobs) {
    const grid = solvePuzzle(puzzle, budget);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();

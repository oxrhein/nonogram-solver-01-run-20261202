// Nonogram solver for nonogram-solver-01-run-20261202.
//
// Exact line solving (forward/backward placement DP) to a fixed point, then
// probing (each unknown cell tried both ways, forced values kept), then
// depth-first search with probing at the shallow nodes. The search branches
// on the cell that splits the placement space most evenly in the line with
// the fewest consistent placements (a counting DP over placements), trying
// first the value the majority of placements use.
//
// Deterministic by design: the work is budgeted in line solves, never by the
// wall clock, so two runs write byte-identical outputs. A puzzle whose budget
// runs out is answered with its best partial grid (unknown cells written as
// empty), which is still a valid answer in the stated format.
//
// Node 22, standard library only. Reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt, creating each output directory itself. It never
// deletes the output folder.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
type Puzzle = { width: number; height: number; rows: Clue[]; cols: Clue[] };

/** Parse puzzle.txt: "<width> <height>", then one clue line a row, then a column. */
function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string): Clue => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

/**
 * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` the
 * block lengths. Writes the cells every consistent placement agrees on into
 * `out`. Returns false when no placement fits the known cells. `s` is a
 * scratch workspace reused across calls (sizes fixed by the puzzle's maxima),
 * so the hot path allocates nothing.
 */
type Scratch = {
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  countFwd: Float64Array;
  countBwd: Float64Array;
  countDiff: Float64Array;
};

function makeScratch(lMax: number, kMax: number): Scratch {
  return {
    emptyBefore: new Int32Array(lMax + 1),
    filledBefore: new Int32Array(lMax + 1),
    fwd: new Uint8Array((kMax + 1) * (lMax + 1)),
    bwd: new Uint8Array((kMax + 1) * (lMax + 2)),
    canEmpty: new Uint8Array(lMax),
    fillMark: new Int32Array(lMax + 1),
    countFwd: new Float64Array((kMax + 1) * (lMax + 1)),
    countBwd: new Float64Array((kMax + 1) * (lMax + 2)),
    countDiff: new Float64Array(lMax + 1),
  };
}

/** Counts are capped: a placement count above this is "very many" for branching. */
const COUNT_CAP = 1e15;

function solveLine(line: Int8Array, clue: Clue, out: Int8Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = s;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j * W1 + i]: blocks 0..j-1 fit inside [0, i). Stride W1 is the scratch
  // width (lMax + 1), so rows beyond the line's own length stay untouched.
  const W1 = emptyBefore.length;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0; // no block fits in zero cells; row start is never written by the loop below
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j * W2 + i]: blocks j..k-1 fit inside [i, L).
  const W2 = W1 + 1;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    // No block fits in the empty suffix [L, L), nor past the line's end:
    // both boundary cells are never written by the loop below.
    bwd[base + L] = 0;
    bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell may be empty when some split of the blocks leaves it out.
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell is filled in every placement when some block covers it in all of them.
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/** Whether a fully known grid satisfies every clue. */
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = puzzle;
  const lineClue = (cells: Int8Array): Clue => {
    const out: Clue = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: Clue, b: Clue): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const row = new Int8Array(W);
  const col = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    row.set(grid.subarray(y * W, (y + 1) * W));
    if (!same(lineClue(row), puzzle.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(lineClue(col), puzzle.cols[x]!)) return false;
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/**
 * The solver for one puzzle. Work is counted in solveLine calls and shared
 * across the whole set through `shared`, so the wall budget is spent by work,
 * never by the clock.
 */
class Solver {
  puzzle: Puzzle;
  shared: { work: number; budget: number };
  limit: number;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  scratch: Scratch;
  budgetOut = false;
  nodes = 0;
  trials = 0;
  probePasses = 0;

  constructor(puzzle: Puzzle, shared: { work: number; budget: number }, perPuzzleCap: number) {
    this.puzzle = puzzle;
    this.shared = shared;
    // This puzzle may spend at most perPuzzleCap work, so one hard puzzle
    // cannot starve the rest of the set.
    this.limit = Math.min(shared.budget, shared.work + perPuzzleCap);
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
    let kMax = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > kMax) kMax = c.length;
    this.scratch = makeScratch(Math.max(puzzle.width, puzzle.height), kMax);
  }

  get over(): boolean {
    return this.shared.work > this.limit || this.budgetOut;
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place), from the dirty
   * lines given (all of them by default). Returns 'solved' | 'stuck' |
   * 'contradiction' | 'budget'.
   */
  lineSolve(grid: Int8Array, dirtyRows: Uint8Array | null = null, dirtyCols: Uint8Array | null = null): string {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.shared.work > this.limit) return 'budget';
        if (!solveLine(this.rowBuf, rows[y]!, this.rowOut, this.scratch)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.shared.work > this.limit) return 'budget';
        if (!solveLine(this.colBuf, cols[x]!, this.colOut, this.scratch)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.puzzle, grid) ? 'solved' : 'contradiction';
  }

  /** Line solving with one cell set, on a copy: the copy, its status and unknowns left. */
  trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: string; unknown: number } {
    this.trials++;
    const g = grid.slice();
    g[cell] = value;
    const { width: W, height: H } = this.puzzle;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[((cell / W) | 0)] = 1;
    dc[cell % W] = 1;
    const status = this.lineSolve(g, dr, dc);
    return { grid: g, status, unknown: countUnknown(g) };
  }

  /**
   * Probing on `grid` (changed in place): line solving, then up to `maxCells`
   * unknown cells tried both ways; a value that contradicts is ruled out, the
   * cells both trials agree on are set. Repeats while a pass moves something.
   * Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
   */
  probe(grid: Int8Array, maxCells: number): string {
    let status = this.lineSolve(grid);
    if (status !== 'stuck') return status;
    for (let moved = true; moved; ) {
      moved = false;
      this.probePasses++;
      let probed = 0;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.over) return 'budget';
        if (grid[cell] !== UNKNOWN) continue;
        if (probed++ >= maxCells) break;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (a.status === 'budget') return 'budget';
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (b.status === 'budget') return 'budget';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction' || b.status === 'contradiction') {
          grid.set((a.status === 'contradiction' ? b : a).grid);
          moved = true;
          continue;
        }
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          status = this.lineSolve(grid);
          if (status !== 'stuck') return status;
          moved = true;
        }
      }
    }
    return 'stuck';
  }

  /** The unknown cell to branch on: the first unknown of the least-unknown line. */
  branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.puzzle;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  /**
   * Number of placements of `clue` consistent with `line` (forward DP only,
   * counts capped at COUNT_CAP). 0 means the line contradicts the known cells.
   */
  lineTotal(line: Int8Array, clue: Clue): number {
    const L = line.length;
    const k = clue.length;
    const s = this.scratch;
    const { emptyBefore, filledBefore, countFwd: fwd } = s;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    const W1 = emptyBefore.length;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? fwd[base + i - 1]! : 0;
        const st = i - len;
        if (st >= 0 && noEmpty(st, i)) {
          if (j === 1) v += fwd[st]!;
          else if (st >= 1 && line[st - 1] !== FILLED) v += fwd[prev + st - 1]!;
        }
        fwd[base + i] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    return fwd[k * W1 + L]!;
  }

  /**
   * Full placement counts for one line: the total placements, and per-cell
   * fill counts in `fillOut` (how many placements fill each cell). 0 total
   * means contradiction. Counts are capped at COUNT_CAP.
   */
  lineCounts(line: Int8Array, clue: Clue, fillOut: Float64Array): number {
    const L = line.length;
    const k = clue.length;
    const s = this.scratch;
    const { emptyBefore, filledBefore, countFwd: fwd, countBwd: bwd, countDiff: diff } = s;
    emptyBefore[0] = 0;
    filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    const W1 = emptyBefore.length;
    const W2 = W1 + 1;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? fwd[base + i - 1]! : 0;
        const st = i - len;
        if (st >= 0 && noEmpty(st, i)) {
          if (j === 1) v += fwd[st]!;
          else if (st >= 1 && line[st - 1] !== FILLED) v += fwd[prev + st - 1]!;
        }
        fwd[base + i] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    const total = fwd[k * W1 + L]!;
    if (total === 0) return 0;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    bwd[k * W2 + L + 1] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      bwd[base + L] = 0;
      bwd[base + L + 1] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? bwd[base + i + 1]! : 0;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) v += bwd[k * W2 + e]!;
          else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1]!;
        }
        bwd[base + i] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    for (let i = 0; i <= L; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let st = 0; st + len <= L; st++) {
        if (!noEmpty(st, st + len)) continue;
        let left: number;
        if (st === 0) left = j === 0 ? 1 : 0;
        else left = line[st - 1] !== FILLED ? fwd[j * W1 + st - 1]! : 0;
        if (left === 0) continue;
        const e = st + len;
        let right: number;
        if (e === L) right = j === k - 1 ? 1 : 0;
        else right = line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1]! : 0;
        if (right === 0) continue;
        const ways = left * right > COUNT_CAP ? COUNT_CAP : left * right;
        diff[st] += ways;
        diff[e] -= ways;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c]!;
      fillOut[c] = run > COUNT_CAP ? COUNT_CAP : run;
    }
    return total;
  }

  /**
   * The branch cell: the line (row or column) with the fewest consistent
   * placements, and inside it the unknown cell whose fill fraction is closest
   * to a half (the most even split of the placement space). Returns the cell
   * and the value the majority of placements use, to try first.
   */
  branchCount(grid: Int8Array): { cell: number; first: number } {
    const { width: W, height: H } = this.puzzle;
    const fill = new Float64Array(Math.max(W, H));
    let bestTotal = Infinity;
    let bestIsRow = true;
    let bestLine = -1;
    // Cheapest pass first: placement totals only, over every line.
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x]!;
      const total = this.lineTotal(this.rowBuf, this.puzzle.rows[y]!);
      this.shared.work += 1;
      if (total === 0) return { cell: -1, first: FILLED };
      if (total < bestTotal) {
        bestTotal = total;
        bestIsRow = true;
        bestLine = y;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x]!;
      const total = this.lineTotal(this.colBuf, this.puzzle.cols[x]!);
      this.shared.work += 1;
      if (total === 0) return { cell: -1, first: FILLED };
      if (total < bestTotal) {
        bestTotal = total;
        bestIsRow = false;
        bestLine = x;
      }
    }
    if (this.over) return { cell: -1, first: FILLED };
    // Full counts for the chosen line only, then its most even unknown cell.
    const lineBuf = bestIsRow ? this.rowBuf : this.colBuf;
    const clue = bestIsRow ? this.puzzle.rows[bestLine]! : this.puzzle.cols[bestLine]!;
    const Ln = lineBuf.length;
    if (bestIsRow) {
      for (let x = 0; x < W; x++) lineBuf[x] = grid[bestLine * W + x]!;
    } else {
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + bestLine]!;
    }
    const total = this.lineCounts(lineBuf, clue, fill);
    this.shared.work += 1;
    if (total === 0) return { cell: -1, first: FILLED };
    let cell = -1;
    let first = FILLED;
    let bestScore = Infinity;
    for (let c = 0; c < Ln; c++) {
      if (lineBuf[c] !== UNKNOWN) continue;
      const frac = fill[c]! / total;
      const score = Math.abs(frac - 0.5);
      if (score < bestScore) {
        bestScore = score;
        cell = bestIsRow ? bestLine * W + c : c * W + bestLine;
        first = frac >= 0.5 ? FILLED : EMPTY;
      }
    }
    return { cell, first };
  }

  /**
   * Depth-first search. At shallow nodes probing runs first (it settles most
   * puzzles on its own); deeper nodes line-solve and branch. Returns the
   * solved grid, null on contradiction, or 'budget' when the work ran out.
   */
  search(grid: Int8Array, depth: number): Int8Array | null | 'budget' {
    if (this.over) return 'budget';
    this.nodes++;
    const status = depth <= 1 ? this.probe(grid, depth === 0 ? 100000 : 512) : this.lineSolve(grid);
    if (status === 'solved') return grid;
    if (status === 'contradiction') return null;
    if (status === 'budget') return 'budget';
    if (DEBUG && depth === 0) {
      console.error(
        `  root stuck: unknown=${countUnknown(grid)} nodes=${this.nodes} trials=${this.trials} probePasses=${this.probePasses} work=${this.shared.work}`,
      );
    }
    const b = this.branchCount(grid);
    if (b.cell < 0) {
      // Counting found no branch cell: fall back to the least-unknown line.
      const cell = this.branchCell(grid);
      if (cell < 0) return null;
      const g = grid.slice();
      g[cell] = FILLED;
      const r = this.search(g, depth + 1);
      if (r === 'budget') return 'budget';
      if (r !== null) return r;
      const g2 = grid.slice();
      g2[cell] = EMPTY;
      return this.search(g2, depth + 1);
    }
    for (const v of [b.first, 3 - b.first]) {
      if (this.over) return 'budget';
      const g = grid.slice();
      g[b.cell] = v;
      const r = this.search(g, depth + 1);
      if (r === 'budget') return 'budget';
      if (r !== null) return r;
    }
    return null;
  }

  /** Solve the puzzle within its share of the shared budget. Returns the best grid found. */
  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.puzzle.width * this.puzzle.height);
    const r = this.search(grid, 0);
    if (r !== null && r !== 'budget') return { grid: r, solved: true };
    // Budget out or exhaustive failure: keep the best partial grid we have.
    // (search works on copies, so fall back to a fresh line-solve + probe.)
    const partial = new Int8Array(this.puzzle.width * this.puzzle.height);
    this.probe(partial, 100000);
    return { grid: partial, solved: false };
  }
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = puzzle;
  const rows: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// Total line solves for the whole 10-puzzle set, and the most any single
// puzzle may spend. Calibrated locally: one work unit costs ~21-30 us here,
// so 500k units is ~10-15 s locally — well inside the 60 s wall even on a
// 2-3x slower grader sandbox. The cap (not the clock) is what stops a
// search, so runs stay identical. The practice set's six solvable puzzles
// cost ~86k units together; each hard 60-70 puzzle gets up to 150k.
const TOTAL_WORK_BUDGET = 500000;
const PER_PUZZLE_CAP = 150000;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.NONO_DEBUG === '1';
const shared = { work: 0, budget: TOTAL_WORK_BUDGET };
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle, shared, PER_PUZZLE_CAP);
  const before = shared.work;
  const { grid, solved } = solver.solve();
  if (DEBUG) {
    console.error(
      `${id} ${puzzle.width}x${puzzle.height} solved=${solved} work=${shared.work - before} totalWork=${shared.work} unknownLeft=${countUnknown(grid)} nodes=${solver.nodes} trials=${solver.trials} probePasses=${solver.probePasses}`,
    );
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}

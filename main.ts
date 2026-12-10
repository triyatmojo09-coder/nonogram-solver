// Nonogram solver — entry for make.fun "Build the best nonogram solver, 2 December 2026".
//
// Approach (all original code, written for this entry):
//   1. Exact DP line solving: for every row/column, a forward/backward dynamic
//      program over the clue blocks computes which cells are forced filled or
//      forced empty in *every* placement consistent with the cells known so far.
//   2. Propagation to a fixed point over all lines, driven by a work queue.
//      Lines with no unknown cells are never re-solved (they cannot change).
//   3. Cell probing: try both values for an unknown cell; a value that
//      contradicts propagation forces the other value.
//   4. Placement probing: for a line with few feasible placements, try each
//      placement with propagation; placements that contradict are discarded
//      and the surviving placements' intersection yields new forced cells.
//   5. Backtracking: branch on the placements of the most constrained line
//      (fewest feasible placements), with propagation and probing at nodes.
// Deterministic: no wall clock, no randomness, no environment reads. All
// budgets are counted operations (DP line solves / search nodes) and every
// trial propagation carries a work quota, so two runs on the same set produce
// byte-identical output. Each instance also has its own work and node cap, so
// a thrashing instance fails fast instead of starving the rest of the set.
// If a budget is exhausted on an instance, the best partial grid is still
// written in the valid format (unknown cells as '.'), so every instance is
// always answered in format.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0;
const FIL = 1;
const EMP = 2;

// ---------------------------------------------------------------------------
// Deterministic work budgets (counted operations, never the clock).
// Tuned on the practice set: the whole set must stay far inside the 60 s wall
// (target ~15 s locally, leaving room for a harder final set and a slower box).
// ---------------------------------------------------------------------------
let work = 0; // counts DP line solves, across the whole set
const WORK_LIMIT = 650000; // global backstop across the whole set
const PER_PUZZLE_WORK_LIMIT = 120000; // per-instance cap: a thrashing big
// puzzle must fail fast instead of starving the remaining instances.
let puzzleWorkLimit = Infinity;
let nodes = 0; // counts DFS branch nodes, per instance (reset in solvePuzzle)
const PER_PUZZLE_NODE_LIMIT = 1000;
let globalBudgetHit = false;
// Per-trial propagation quotas: a trial that exceeds its quota is abandoned
// as "unknown" (its placement/cell is kept), never wrongly eliminated.
const CELL_TRIAL_QUOTA = 300;
const PLACEMENT_TRIAL_QUOTA = 600;

class BudgetError extends Error {
  constructor() {
    super('global work budget exhausted');
  }
}

class PuzzleBudgetError extends Error {
  constructor() {
    super('per-puzzle work budget exhausted');
  }
}

// ---------------------------------------------------------------------------
// Puzzle parsing / output
// ---------------------------------------------------------------------------
interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const [w, h] = lines[0]!.split(' ').map(Number);
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < h!; r++) rows.push(clue(lines[1 + r]!));
  const cols: number[][] = [];
  for (let c = 0; c < w!; c++) cols.push(clue(lines[1 + h! + c]!));
  return { w: w!, h: h!, rows, cols };
}

function cluesOfLine(cells: number[]): number[] {
  const out: number[] = [];
  let run = 0;
  for (const v of cells) {
    if (v === FIL) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  for (let r = 0; r < p.h; r++) {
    const row: number[] = [];
    for (let c = 0; c < p.w; c++) row.push(grid[r * p.w + c]!);
    const got = cluesOfLine(row);
    if (got.length !== p.rows[r]!.length) return false;
    for (let i = 0; i < got.length; i++) if (got[i] !== p.rows[r]![i]) return false;
  }
  for (let c = 0; c < p.w; c++) {
    const col: number[] = [];
    for (let r = 0; r < p.h; r++) col.push(grid[r * p.w + c]!);
    const got = cluesOfLine(col);
    if (got.length !== p.cols[c]!.length) return false;
    for (let i = 0; i < got.length; i++) if (got[i] !== p.cols[c]![i]) return false;
  }
  return true;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let s = '';
    for (let c = 0; c < p.w; c++) s += grid[r * p.w + c] === FIL ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Exact DP line solver.
// solveLine(clue, known, out): out[c] = FIL / EMP when cell c is forced in
// every feasible placement, UNK otherwise. Returns false on contradiction.
// known/out are Int8Array of length n with UNK/FIL/EMP.
// ---------------------------------------------------------------------------
const MAXN = 70;
const pref = new Uint8Array((MAXN + 1) * (MAXN + 1));
const suff = new Uint8Array((MAXN + 1) * (MAXN + 1));
const fillPref = new Int32Array(MAXN + 1);
const canFillArr = new Uint8Array(MAXN);

function solveLine(clue: number[], known: Int8Array, out: Int8Array): boolean {
  work++;
  if (work > puzzleWorkLimit) throw new PuzzleBudgetError();
  if (work > WORK_LIMIT) throw new BudgetError();
  const n = known.length;
  const k = clue.length;
  const stride = k + 1;

  fillPref[0] = 0;
  for (let i = 0; i < n; i++) fillPref[i + 1] = fillPref[i]! + (known[i] !== EMP ? 1 : 0);
  const fillable = (a: number, b: number): boolean => fillPref[b]! - fillPref[a]! === b - a;

  // pref[i][j]: first j blocks fit within the first i cells.
  for (let j = 0; j <= k; j++) pref[j] = 0;
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    pref[i * stride] = pref[(i - 1) * stride] && known[i - 1] !== FIL ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (pref[(i - 1) * stride + j] && known[i - 1] !== FIL) {
        v = 1;
      } else {
        const bj = clue[j - 1]!;
        if (i >= bj && fillable(i - bj, i)) {
          if (i - bj === 0) {
            if (pref[j - 1]) v = 1;
          } else if (pref[(i - bj - 1) * stride + (j - 1)] && known[i - bj - 1] !== FIL) {
            v = 1;
          }
        }
      }
      pref[i * stride + j] = v;
    }
  }

  // suff[i][j]: blocks j..k-1 fit within cells [i..n).
  for (let j = 0; j <= k; j++) suff[n * stride + j] = 0;
  suff[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suff[i * stride + k] = suff[(i + 1) * stride + k] && known[i] !== FIL ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = 0;
      if (suff[(i + 1) * stride + j] && known[i] !== FIL) {
        v = 1;
      } else {
        const bj = clue[j]!;
        if (i + bj <= n && fillable(i, i + bj)) {
          if (i + bj === n) {
            if (suff[n * stride + (j + 1)]) v = 1;
          } else if (suff[(i + bj + 1) * stride + (j + 1)] && known[i + bj] !== FIL) {
            v = 1;
          }
        }
      }
      suff[i * stride + j] = v;
    }
  }

  if (!pref[n * stride + k]) return false;

  // Cells that can be filled: union over every block placement consistent
  // with the prefix/suffix feasibility.
  for (let c = 0; c < n; c++) canFillArr[c] = 0;
  for (let j = 0; j < k; j++) {
    const bj = clue[j]!;
    for (let s = 0; s + bj <= n; s++) {
      if (!fillable(s, s + bj)) continue;
      const preOK = s === 0 ? j === 0 : !!(pref[(s - 1) * stride + j] && known[s - 1] !== FIL);
      if (!preOK) continue;
      const sufOK =
        s + bj === n ? j + 1 === k : !!(suff[(s + bj + 1) * stride + (j + 1)] && known[s + bj] !== FIL);
      if (!sufOK) continue;
      for (let c = s; c < s + bj; c++) canFillArr[c] = 1;
    }
  }

  for (let c = 0; c < n; c++) {
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (pref[c * stride + j] && known[c] !== FIL && suff[(c + 1) * stride + j]) {
        canEmpty = true;
        break;
      }
    }
    const cf = canFillArr[c] === 1;
    if (!cf && !canEmpty) return false;
    out[c] = cf ? (canEmpty ? UNK : FIL) : EMP;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation over the whole grid.
// Lines are numbered 0..h-1 for rows, h..h+w-1 for columns.
// A propagation result is true (consistent), false (contradiction) or null
// (trial quota exceeded: outcome unknown, nothing eliminated).
// ---------------------------------------------------------------------------
const lineKnown = new Int8Array(MAXN);
const lineOut = new Int8Array(MAXN);

function readLine(p: Puzzle, grid: Int8Array, lid: number): { clue: number[]; n: number } {
  if (lid < p.h) {
    const r = lid;
    for (let c = 0; c < p.w; c++) lineKnown[c] = grid[r * p.w + c]!;
    return { clue: p.rows[r]!, n: p.w };
  }
  const c = lid - p.h;
  for (let r = 0; r < p.h; r++) lineKnown[r] = grid[r * p.w + c]!;
  return { clue: p.cols[c]!, n: p.h };
}

function writeLine(p: Puzzle, grid: Int8Array, lid: number, vals: Int8Array): void {
  if (lid < p.h) {
    const r = lid;
    for (let c = 0; c < p.w; c++) grid[r * p.w + c] = vals[c]!;
  } else {
    const c = lid - p.h;
    for (let r = 0; r < p.h; r++) grid[r * p.w + c] = vals[r]!;
  }
}

function lineUnknownCount(p: Puzzle, grid: Int8Array, lid: number): number {
  let u = 0;
  if (lid < p.h) {
    const r = lid;
    for (let c = 0; c < p.w; c++) if (grid[r * p.w + c] === UNK) u++;
  } else {
    const c = lid - p.h;
    for (let r = 0; r < p.h; r++) if (grid[r * p.w + c] === UNK) u++;
  }
  return u;
}

// Apply solveLine to one line; set forced cells in the grid and enqueue the
// crossing lines of every newly set cell. Returns false on contradiction.
// Lines with no unknown cells are skipped: they cannot gain deductions and
// their feasibility was already established when their last cell was set.
function processLine(
  p: Puzzle,
  grid: Int8Array,
  lid: number,
  queue: number[],
  inQueue: Uint8Array,
  quota: { left: number } | null,
): boolean | null {
  const { clue, n } = readLine(p, grid, lid);
  let hasUnk = false;
  for (let i = 0; i < n; i++) {
    if (lineKnown[i] === UNK) {
      hasUnk = true;
      break;
    }
  }
  if (!hasUnk) return true;
  if (quota !== null) {
    quota.left--;
    if (quota.left < 0) return null;
  }
  if (!solveLine(clue, lineKnown.subarray(0, n), lineOut.subarray(0, n))) return false;
  for (let i = 0; i < n; i++) {
    const v = lineOut[i]!;
    if (v === UNK) continue;
    let r: number;
    let c: number;
    if (lid < p.h) {
      r = lid;
      c = i;
    } else {
      r = i;
      c = lid - p.h;
    }
    if (grid[r * p.w + c] === UNK) {
      grid[r * p.w + c] = v;
      const cross = lid < p.h ? p.h + c : r;
      if (!inQueue[cross]) {
        inQueue[cross] = 1;
        queue.push(cross);
      }
    }
  }
  return true;
}

function propagateSeeded(
  p: Puzzle,
  grid: Int8Array,
  seeds: number[],
  quotaLimit: number | null,
): boolean | null {
  const total = p.h + p.w;
  const queue: number[] = [];
  const inQueue = new Uint8Array(total);
  for (const lid of seeds) {
    if (!inQueue[lid]) {
      inQueue[lid] = 1;
      queue.push(lid);
    }
  }
  const quota = quotaLimit === null ? null : { left: quotaLimit };
  let head = 0;
  while (head < queue.length) {
    const lid = queue[head++]!;
    inQueue[lid] = 0;
    const r = processLine(p, grid, lid, queue, inQueue, quota);
    if (r === null) return null;
    if (!r) return false;
  }
  return true;
}

function propagate(p: Puzzle, grid: Int8Array): boolean {
  const total = p.h + p.w;
  const seeds: number[] = [];
  for (let lid = 0; lid < total; lid++) seeds.push(lid);
  const r = propagateSeeded(p, grid, seeds, null);
  return r === true;
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) return false;
  return true;
}

function lineHasUnknown(p: Puzzle, grid: Int8Array, lid: number): boolean {
  return lineUnknownCount(p, grid, lid) > 0;
}

// ---------------------------------------------------------------------------
// Placement enumeration for one line.
// Returns all placements (each an Int8Array of FIL/EMP over the line) that are
// consistent with the known cells, or null when there are more than `cap`.
// ---------------------------------------------------------------------------
const PLACEMENT_CAP = 128;
const PROBE_PLACEMENT_CAP = 8;

function enumeratePlacements(clue: number[], known: Int8Array, cap: number): Int8Array[] | null {
  const n = known.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n); // defaults EMP; blocks set to FIL
  let over = false;

  const rec = (j: number, pos: number): void => {
    if (over) return;
    if (j === k) {
      for (let c = pos; c < n; c++) if (known[c] === FIL) return;
      out.push(cur.slice());
      if (out.length > cap) over = true;
      return;
    }
    const bj = clue[j]!;
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t]! + 1;
    const maxStart = n - bj - rest;
    for (let s = pos; s <= maxStart; s++) {
      let ok = true;
      for (let c = pos; c < s; c++) {
        if (known[c] === FIL) {
          ok = false;
          break;
        }
      }
      if (!ok) break; // a later start only extends the empty run over a FIL cell
      for (let c = s; c < s + bj; c++) {
        if (known[c] === EMP) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (s + bj < n && known[s + bj] === FIL) continue; // separator cell is filled
      for (let c = s; c < s + bj; c++) cur[c] = FIL;
      rec(j + 1, s + bj + 1);
      for (let c = s; c < s + bj; c++) cur[c] = EMP;
      if (over) return;
    }
  };

  rec(0, 0);
  return over ? null : out;
}

// ---------------------------------------------------------------------------
// Probing.
// 'contradiction' | 'progress' | 'none'
// ---------------------------------------------------------------------------
type ProbeResult = 'contradiction' | 'progress' | 'none';

// Cell probing: try both values for one unknown cell; a value whose trial
// propagation contradicts (or is abandoned as unknown, treated as no info)
// forces the other value. Trial propagation is seeded with the cell's row
// and column only, and capped by a quota.
function probeCell(p: Puzzle, grid: Int8Array, r: number, c: number): ProbeResult {
  for (const v of [FIL, EMP]) {
    const trial = grid.slice();
    trial[r * p.w + c] = v;
    const res = propagateSeeded(p, trial, [r, p.h + c], CELL_TRIAL_QUOTA);
    if (res === false) {
      grid[r * p.w + c] = v === FIL ? EMP : FIL;
      if (propagateSeeded(p, grid, [r, p.h + c], null) !== true) return 'contradiction';
      return 'progress';
    }
  }
  return 'none';
}

// One full cell-probing sweep over all unknown cells, row-major order.
function cellProbeSweep(p: Puzzle, grid: Int8Array): ProbeResult {
  let progressed = false;
  for (let r = 0; r < p.h; r++) {
    for (let c = 0; c < p.w; c++) {
      if (grid[r * p.w + c] !== UNK) continue;
      const res = probeCell(p, grid, r, c);
      if (res === 'contradiction') return 'contradiction';
      if (res === 'progress') progressed = true;
    }
  }
  return progressed ? 'progress' : 'none';
}

// Placement probing for one line: try each placement; discard the ones whose
// trial propagation contradicts; the survivors' intersection is forced.
function probeLine(p: Puzzle, grid: Int8Array, lid: number): ProbeResult {
  const { clue, n } = readLine(p, grid, lid);
  const known = lineKnown.slice(0, n);
  const placements = enumeratePlacements(clue, known, PROBE_PLACEMENT_CAP);
  if (placements === null) return 'none';
  if (placements.length === 0) return 'contradiction';

  const seeds: number[] = crossingSeeds(p, lid);
  const survivors: Int8Array[] = [];
  for (const pl of placements) {
    const trial = grid.slice();
    writeLine(p, trial, lid, pl);
    const res = propagateSeeded(p, trial, seeds, PLACEMENT_TRIAL_QUOTA);
    if (res === false) continue; // placement contradicts: eliminated
    survivors.push(pl); // consistent, or quota-abandoned: kept
  }
  if (survivors.length === 0) return 'contradiction';

  let changed = false;
  if (survivors.length === 1) {
    writeLine(p, grid, lid, survivors[0]!);
    changed = true;
  } else {
    const first = survivors[0]!;
    for (let i = 0; i < n; i++) {
      let v = first[i]!;
      for (let s = 1; s < survivors.length; s++) {
        if (survivors[s]![i] !== v) {
          v = UNK;
          break;
        }
      }
      if (v === UNK) continue;
      let r: number;
      let c: number;
      if (lid < p.h) {
        r = lid;
        c = i;
      } else {
        r = i;
        c = lid - p.h;
      }
      if (grid[r * p.w + c] === UNK) {
        grid[r * p.w + c] = v;
        changed = true;
      }
    }
  }
  if (!changed) return 'none';
  if (propagateSeeded(p, grid, crossingSeeds(p, lid), null) !== true) return 'contradiction';
  return 'progress';
}

// One placement-probing sweep over all lines with unknown cells, most
// constrained lines first (fewest unknowns, ties by line number).
function placementProbeSweep(p: Puzzle, grid: Int8Array): ProbeResult {
  const lids: number[] = [];
  for (let lid = 0; lid < p.h + p.w; lid++) {
    if (lineHasUnknown(p, grid, lid)) lids.push(lid);
  }
  lids.sort((a, b) => lineUnknownCount(p, grid, a) - lineUnknownCount(p, grid, b) || a - b);
  let progressed = false;
  for (const lid of lids) {
    if (!lineHasUnknown(p, grid, lid)) continue;
    const r = probeLine(p, grid, lid);
    if (r === 'contradiction') return 'contradiction';
    if (r === 'progress') progressed = true;
  }
  return progressed ? 'progress' : 'none';
}

// ---------------------------------------------------------------------------
// Search: propagate, probe (cells at the root, then placements), then branch.
// ---------------------------------------------------------------------------
// Crossing lines of a line: every line of the other orientation.
function crossingSeeds(p: Puzzle, lid: number): number[] {
  const seeds: number[] = [lid];
  if (lid < p.h) {
    for (let c = 0; c < p.w; c++) seeds.push(p.h + c);
  } else {
    for (let r = 0; r < p.h; r++) seeds.push(r);
  }
  return seeds;
}

function search(p: Puzzle, grid: Int8Array, depth: number, seeds: number[] | null): boolean {
  // Incremental propagation: the grid passed in is already at a fixed point
  // except for the cells the parent's branch changed, so only the lines
  // holding changed cells need seeding (null = root: seed everything).
  const ok = seeds === null ? propagate(p, grid) : propagateSeeded(p, grid, seeds, null) === true;
  if (!ok) return false;
  if (isSolved(grid)) return true;

  if (depth === 0) {
    // Root only: cell probing to a fixed point (expensive, so once per puzzle).
    for (;;) {
      const r = cellProbeSweep(p, grid);
      if (r === 'contradiction') return false;
      if (isSolved(grid)) return true;
      if (r === 'none') break;
    }
  }

  // Placement probing to a fixed point (cheap cap, most constrained first).
  // Root only: at deeper nodes the trial cost outweighs the pruning, and the
  // node's own propagation plus the parent's probing already constrain it.
  if (depth === 0) {
    for (;;) {
      const r = placementProbeSweep(p, grid);
      if (r === 'contradiction') return false;
      if (isSolved(grid)) return true;
      if (r === 'none') break;
    }
  }

  if (isSolved(grid)) return true;
  if (nodes >= PER_PUZZLE_NODE_LIMIT) return false;
  nodes++;

  // Branch on the most constrained line: among the lines with the fewest
  // unknown cells, pick the one with the fewest feasible placements.
  const lids: number[] = [];
  for (let lid = 0; lid < p.h + p.w; lid++) {
    if (lineHasUnknown(p, grid, lid)) lids.push(lid);
  }
  lids.sort((a, b) => lineUnknownCount(p, grid, a) - lineUnknownCount(p, grid, b) || a - b);
  let bestLid = -1;
  let bestPlacements: Int8Array[] | null = null;
  const candidates = lids.slice(0, 8);
  for (const lid of candidates) {
    const { clue, n } = readLine(p, grid, lid);
    const placements = enumeratePlacements(clue, lineKnown.slice(0, n), PLACEMENT_CAP);
    if (placements === null || placements.length < 2) continue;
    if (bestPlacements === null || placements.length < bestPlacements.length) {
      bestLid = lid;
      bestPlacements = placements;
      if (placements.length === 2) break;
    }
  }

  if (bestLid >= 0 && bestPlacements !== null) {
    const childSeeds = crossingSeeds(p, bestLid);
    for (const pl of bestPlacements) {
      const trial = grid.slice();
      writeLine(p, trial, bestLid, pl);
      if (search(p, trial, depth + 1, childSeeds)) {
        grid.set(trial);
        return true;
      }
    }
    return false;
  }

  // No candidate line enumerates: branch on a single cell of the most
  // constrained line, filled first.
  const pickLid = lids[0]!;
  let pr = -1;
  let pc = -1;
  if (pickLid < p.h) {
    pr = pickLid;
    for (let c = 0; c < p.w; c++) {
      if (grid[pr * p.w + c] === UNK) {
        pc = c;
        break;
      }
    }
  } else {
    pc = pickLid - p.h;
    for (let r = 0; r < p.h; r++) {
      if (grid[r * p.w + pc] === UNK) {
        pr = r;
        break;
      }
    }
  }
  for (const v of [FIL, EMP]) {
    const trial = grid.slice();
    trial[pr * p.w + pc] = v;
    if (search(p, trial, depth + 1, [pr, p.h + pc])) {
      grid.set(trial);
      return true;
    }
  }
  return false;
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; solved: boolean } {
  const grid = new Int8Array(p.w * p.h); // all UNK
  let solved = false;
  if (!globalBudgetHit) {
    nodes = 0;
    puzzleWorkLimit = work + PER_PUZZLE_WORK_LIMIT;
    try {
      solved = search(p, grid, 0, null);
    } catch (e) {
      if (e instanceof PuzzleBudgetError) {
        solved = false;
      } else if (e instanceof BudgetError) {
        globalBudgetHit = true;
        solved = false;
      } else {
        throw e;
      }
    } finally {
      puzzleWorkLimit = Infinity;
    }
  }
  if (solved && !verifyGrid(p, grid)) solved = false;
  return { grid, solved };
}

// ---------------------------------------------------------------------------
// Main: answer every instance in /input, write /output/<id>/solution.txt.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}

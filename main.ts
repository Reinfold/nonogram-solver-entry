// Nonogram solver v2 — exact line solving + probing + simulated annealing.
// Written from scratch for the make.fun nonogram bounty. Pure JavaScript in a
// .ts file (erasable syntax only), Node 22, zero dependencies, no wall clock,
// no Math.random — deterministic via a fixed-seed PRNG and work budgets, so two
// executions write the same bytes.
//
// Method:
//  1. Exact line solving by DP (forward/backward feasibility tables give the
//     forced cells of every row and column), propagated to a fixed point over
//     a worklist; then one level of probing (try each unknown cell both ways).
//     That finishes the small/medium puzzles outright.
//  2. For puzzles the exact engine cannot finish (the 60-70 tier), a simulated
//     annealing search over row placements: each row holds one valid placement,
//     moves shift a single block by one cell, cost is the run-edit distance of
//     every column to its clue. Cells forced by phase 1 stay frozen.
//  3. An unsolved puzzle still gets a well-formed grid, so every instance stays
//     answered in format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const UNK = 0;
const FIL = 1;
const EMP = 2;

// Deterministic PRNG (mulberry32). Fixed seed; no Math.random anywhere.
let rngState = 0x9e3779b9;
function rnd() {
  rngState |= 0; rngState = (rngState + 0x6D2B79F5) | 0;
  let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

// ---------------------------------------------------------------- puzzle IO
export function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const rows = [];
  const cols = [];
  for (let i = 0; i < h; i++) {
    const s = lines[1 + i].trim();
    rows.push(s === '0' ? [] : s.split(' ').map(Number));
  }
  for (let j = 0; j < w; j++) {
    const s = lines[1 + h + j].trim();
    cols.push(s === '0' ? [] : s.split(' ').map(Number));
  }
  return { width: w, height: h, rows, cols };
}

// ---------------------------------------------------------------- line DP
// Feasibility tables for one line. fwd[i][j] (i cells, j blocks) = the first i
// cells can hold the first j blocks and end in a gap (cell i-1 empty, or i=0).
// bwd[i][j] = cells [i,n) can hold blocks j..k-1 and start in a gap (cell i
// empty, or i=n). Both are boolean; built fresh per call into module scratch.
const DP_FWD = new Uint8Array(72 * 40);
const DP_BWD = new Uint8Array(72 * 40);
const DP_PREFE = new Int32Array(73);
const DP_PREFF = new Int32Array(73);

function buildTables(line, clues) {
  const n = line.length;
  const k = clues.length;
  const W = k + 1;
  // prefix counts of known-EMPTY cells (to test "segment is fillable" in O(1))
  DP_PREFE[0] = 0;
  for (let i = 0; i < n; i++) DP_PREFE[i + 1] = DP_PREFE[i] + (line[i] === EMP ? 1 : 0);
  // prefix counts of known-FILLED cells (to test "gap has no FILLED cell" in O(1))
  DP_PREFF[0] = 0;
  for (let i = 0; i < n; i++) DP_PREFF[i + 1] = DP_PREFF[i] + (line[i] === FIL ? 1 : 0);
  const fillable = (a, b) => DP_PREFE[b] - DP_PREFE[a] === 0;
  const emptyable = (i) => line[i] !== FIL;
  for (let i = 0; i < (n + 1) * W; i++) DP_FWD[i] = 0;
  for (let i = 0; i < (n + 1) * W; i++) DP_BWD[i] = 0;
  DP_FWD[0 * W + 0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      // extend the gap by one empty cell
      if (DP_FWD[(i - 1) * W + j] && emptyable(i - 1)) v = 1;
      // place block j-1 so it ends at i-1
      if (!v && j >= 1) {
        const c = clues[j - 1];
        if (i >= c) {
          const s = i - c;
          if (fillable(s, i)) {
            if (s === 0) {
              if (j === 1) v = 1;
            } else if (DP_FWD[(s - 1) * W + (j - 1)] && emptyable(s - 1)) {
              v = 1;
            }
          }
        }
      }
      DP_FWD[i * W + j] = v;
    }
  }
  DP_BWD[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      // cell i is an empty gap cell
      if (DP_BWD[(i + 1) * W + j] && emptyable(i)) v = 1;
      // place block j so it starts at i
      if (!v && j < k) {
        const c = clues[j];
        if (i + c <= n && fillable(i, i + c)) {
          const e = i + c;
          if (e === n) {
            if (j + 1 === k) v = 1;
          } else if (DP_BWD[(e + 1) * W + (j + 1)] && emptyable(e)) {
            v = 1;
          }
        }
      }
      DP_BWD[i * W + j] = v;
    }
  }
  return { n, k, W, clues, fillable, emptyable };
}

// Is there any valid placement at all? (fwd ending in a gap, or the last block
// ending exactly at the last cell.)
function lineFeasible(t) {
  const { n, k, W, fillable, emptyable } = t;
  if (DP_FWD[n * W + k]) return true;
  if (k >= 1) {
    const c = t.clues[k - 1];
    const s = n - c;
    if (s >= 0 && fillable(s, n)) {
      if (s === 0) return k === 1;
      if (DP_FWD[(s - 1) * W + (k - 1)] && emptyable(s - 1)) return true;
    }
  }
  return false;
}

// Solve one line in place: write forced cells into `out` (an Int8Array the
// caller provides, same length as the line). Returns false on contradiction,
// true otherwise. `out` holds FIL where every placement fills the cell, EMP
// where every placement empties it, UNK elsewhere.
export function solveLine(line, clues, out) {
  const t = buildTables(line, clues);
  const { n, k, W, fillable, emptyable } = t;
  if (!lineFeasible(t)) return false;
  for (let p = 0; p < n; p++) {
    if (line[p] !== UNK) { out[p] = line[p]; continue; }
    // can cell p be filled? some block b covering p, with a valid prefix and suffix
    let canFill = false;
    for (let b = 0; b < k && !canFill; b++) {
      const c = clues[b];
      for (let s = Math.max(0, p - c + 1); s <= p && s + c <= n; s++) {
        if (!fillable(s, s + c)) continue;
        const preOK = s === 0 ? b === 0 : (DP_FWD[(s - 1) * W + b] && emptyable(s - 1));
        if (!preOK) continue;
        const e = s + c;
        const sufOK = e === n ? (b + 1 === k) : (DP_BWD[(e + 1) * W + (b + 1)] && emptyable(e));
        if (sufOK) { canFill = true; break; }
      }
    }
    // can cell p be empty? some split with p as a gap cell
    let canEmpty = false;
    if (emptyable(p)) {
      for (let j = 0; j <= k; j++) {
        if (DP_FWD[p * W + j] && DP_BWD[(p + 1) * W + j]) { canEmpty = true; break; }
      }
    }
    if (canFill && !canEmpty) out[p] = FIL;
    else if (canEmpty && !canFill) out[p] = EMP;
    else out[p] = UNK;
  }
  return true;
}

// Sample one valid placement of a line (block starts), consistent with the
// known cells, choosing uniformly at random among the valid starts of each
// block in turn. Returns null when the line is contradictory.
export function samplePlacement(line, clues) {
  const t = buildTables(line, clues);
  const { n, k, W, fillable, emptyable } = t;
  if (!lineFeasible(t)) return null;
  const starts = [];
  let pos = 0; // earliest cell the next block may start at
  for (let b = 0; b < k; b++) {
    const c = clues[b];
    const options = [];
    for (let s = pos; s + c <= n; s++) {
      if (!fillable(s, s + c)) continue;
      // the gap between the previous block and this one must hold no FILLED
      // cell (every FILLED cell must be covered by some block)
      if (DP_PREFF[s] - DP_PREFF[pos] !== 0) continue;
      const preOK = s === 0 ? b === 0 : (DP_FWD[(s - 1) * W + b] && emptyable(s - 1));
      if (!preOK) continue;
      const e = s + c;
      let sufOK;
      if (b + 1 === k) {
        // last block: the rest must be emptyable gap cells
        sufOK = true;
        for (let i = e; i < n; i++) if (!emptyable(i)) { sufOK = false; break; }
      } else {
        sufOK = e < n && DP_BWD[(e + 1) * W + (b + 1)] && emptyable(e);
      }
      if (sufOK) options.push(s);
    }
    if (options.length === 0) return null;
    const s = options[(rnd() * options.length) | 0];
    starts.push(s);
    pos = s + c + 1;
  }
  return starts;
}

// ---------------------------------------------------------------- propagation
const COL_LINE = new Int8Array(72);
const COL_OUT = new Int8Array(72);
const ROW_OUT = new Int8Array(72);

// Propagate line solving to a fixed point over a worklist. `initial` (optional)
// is a list of line ids to start from (rows 0..h-1, cols h..h+w-1); without it,
// every line is queued. Returns false on contradiction.
export function propagate(grid, w, h, rows, cols, initial) {
  const q = [];
  const inQ = new Uint8Array(h + w);
  if (initial) {
    for (const id of initial) if (!inQ[id]) { q.push(id); inQ[id] = 1; }
  } else {
    for (let y = 0; y < h; y++) { q.push(y); inQ[y] = 1; }
    for (let x = 0; x < w; x++) { q.push(h + x); inQ[h + x] = 1; }
  }
  let head = 0;
  while (head < q.length) {
    const id = q[head++];
    inQ[id] = 0;
    if (id < h) {
      // row id
      const y = id;
      const line = grid.subarray(y * w, (y + 1) * w);
      if (!solveLine(line, rows[y], ROW_OUT)) return false;
      for (let x = 0; x < w; x++) {
        const v = ROW_OUT[x];
        if (v !== UNK && grid[y * w + x] === UNK) {
          grid[y * w + x] = v;
          const cid = h + x;
          if (!inQ[cid]) { q.push(cid); inQ[cid] = 1; }
        }
      }
    } else {
      // column id
      const x = id - h;
      for (let y = 0; y < h; y++) COL_LINE[y] = grid[y * w + x];
      if (!solveLine(COL_LINE.subarray(0, h), cols[x], COL_OUT)) return false;
      for (let y = 0; y < h; y++) {
        const v = COL_OUT[y];
        if (v !== UNK && grid[y * w + x] === UNK) {
          grid[y * w + x] = v;
          if (!inQ[y]) { q.push(y); inQ[y] = 1; }
        }
      }
    }
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) n++;
  return n;
}

// One level of lookahead (probing), worklist version: for every unknown cell,
// try both values with propagation on a copy; if one contradicts, force the
// other. Cells are re-probed only when a cell in their row or column was
// forced. Bounded by a fixed number of probe attempts (deterministic).
// Returns false on contradiction.
const MAX_PROBES = 200000;
export function probe(grid, w, h, rows, cols) {
  const N = w * h;
  const queued = new Uint8Array(N);
  const q = [];
  for (let i = 0; i < N; i++) if (grid[i] === UNK) { q.push(i); queued[i] = 1; }
  let head = 0;
  let attempts = 0;
  while (head < q.length && attempts < MAX_PROBES) {
    const idx = q[head++];
    queued[idx] = 0;
    if (grid[idx] !== UNK) continue;
    const y = (idx / w) | 0;
    const x = idx % w;
    let forced = UNK;
    for (const val of [FIL, EMP]) {
      attempts++;
      const g2 = grid.slice();
      g2[idx] = val;
      const init = [y, h + x];
      if (!propagate(g2, w, h, rows, cols, init)) {
        forced = val === FIL ? EMP : FIL;
        break;
      }
    }
    if (forced === UNK) {
      // both values survive; check whether BOTH contradict (should not happen
      // if propagate is sound, but be safe: re-test cheaply is skipped)
      continue;
    }
    // force the surviving value in the real grid
    grid[idx] = forced;
    const init = [y, h + x];
    if (!propagate(grid, w, h, rows, cols, init)) return false;
    // re-probe the cells in this row and column
    for (let xx = 0; xx < w; xx++) {
      const j = y * w + xx;
      if (grid[j] === UNK && !queued[j]) { q.push(j); queued[j] = 1; }
    }
    for (let yy = 0; yy < h; yy++) {
      const j = yy * w + x;
      if (grid[j] === UNK && !queued[j]) { q.push(j); queued[j] = 1; }
    }
  }
  return true;
}

// Simple cell-branching backtracking for the residual unknowns after probing.
// Tries FIL then EMP for the first unknown cell of the most-constrained line.
// `budget` counts nodes; the search stops (unsolved) when it runs out.
export function searchCells(grid, w, h, rows, cols, budget) {
  if (budget.nodes >= budget.maxNodes) return false;
  budget.nodes++;
  // pick the unknown cell in the line with the fewest unknowns
  let bestIdx = -1;
  let bestUnk = Infinity;
  for (let y = 0; y < h; y++) {
    let unk = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (grid[y * w + x] === UNK) { unk++; if (first < 0) first = y * w + x; }
    }
    if (unk > 0 && unk < bestUnk) { bestUnk = unk; bestIdx = first; }
  }
  for (let x = 0; x < w; x++) {
    let unk = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (grid[y * w + x] === UNK) { unk++; if (first < 0) first = y * w + x; }
    }
    if (unk > 0 && unk < bestUnk) { bestUnk = unk; bestIdx = first; }
  }
  if (bestIdx < 0) return true; // all known
  const y = (bestIdx / w) | 0;
  const x = bestIdx % w;
  for (const val of [FIL, EMP]) {
    const g2 = grid.slice();
    g2[bestIdx] = val;
    if (!propagate(g2, w, h, rows, cols, [y, h + x])) continue;
    if (searchCells(g2, w, h, rows, cols, budget)) {
      grid.set(g2);
      return true;
    }
    if (budget.nodes >= budget.maxNodes) return false;
  }
  return false;
}

// Is the grid a complete, valid solution?
export function isSolved(grid, w, h, rows, cols) {
  for (let i = 0; i < w * h; i++) if (grid[i] === UNK) return false;
  const line = new Int8Array(Math.max(w, h));
  const out = new Int8Array(Math.max(w, h));
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) line[x] = grid[y * w + x];
    if (!solveLine(line.subarray(0, w), rows[y], out)) return false;
    for (let x = 0; x < w; x++) if (out[x] !== line[x]) return false;
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) line[y] = grid[y * w + x];
    if (!solveLine(line.subarray(0, h), cols[x], out)) return false;
    for (let y = 0; y < h; y++) if (out[y] !== line[y]) return false;
  }
  return true;
}

// ---------------------------------------------------------------- simulated annealing
// Row-placement SA for puzzles the exact engine cannot finish. Each row holds
// one valid placement (so rows always satisfy their clue); moves shift a single
// block by one cell; cost is the run-edit distance of every column to its clue.
// Cells forced by the exact engine stay frozen (a shift may not change them).
// Deterministic: fixed-seed PRNG, fixed move budget, no clock.
const SA_RUNS = new Int32Array(72);
const SA_PREV = new Int32Array(72);
const SA_CUR = new Int32Array(72);

// Run-edit distance between a line's runs and its clue. 0 iff runs == clue.
function saLineCost(cells, off, step, len, clue) {
  let m = 0;
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (cells[off + i * step]) run++;
    else if (run > 0) { SA_RUNS[m++] = run; run = 0; }
  }
  if (run > 0) SA_RUNS[m++] = run;
  const k = clue.length;
  SA_PREV[0] = 0;
  for (let j = 1; j <= k; j++) SA_PREV[j] = SA_PREV[j - 1] + clue[j - 1];
  for (let i = 1; i <= m; i++) {
    SA_CUR[0] = SA_PREV[0] + SA_RUNS[i - 1];
    for (let j = 1; j <= k; j++) {
      const del = SA_PREV[j] + SA_RUNS[i - 1];
      const ins = SA_CUR[j - 1] + clue[j - 1];
      const sub = SA_PREV[j - 1] + Math.abs(SA_RUNS[i - 1] - clue[j - 1]);
      let v = del < ins ? del : ins;
      if (sub < v) v = sub;
      SA_CUR[j] = v;
    }
    for (let j = 0; j <= k; j++) SA_PREV[j] = SA_CUR[j];
  }
  return SA_PREV[k];
}

// Run SA on one puzzle. `known` is the Int8Array grid from the exact engine
// (UNK/FIL/EMP); frozen cells are never changed. Returns { grid, cost } where
// grid is a Uint8Array (0/1) and cost is the final column run-edit total.
export function anneal(puzzle, known, maxMoves) {
  const { width: w, height: h, rows, cols } = puzzle;
  const N = w * h;
  const grid = new Uint8Array(N);
  const frozen = new Uint8Array(N);
  for (let i = 0; i < N; i++) frozen[i] = known[i] !== UNK ? 1 : 0;
  // initial row placements, consistent with the frozen cells
  const starts = [];
  const lineBuf = new Int8Array(w);
  for (let r = 0; r < h; r++) {
    for (let x = 0; x < w; x++) lineBuf[x] = known[r * w + x];
    let st = samplePlacement(lineBuf, rows[r]);
    if (!st) {
      // frozen cells inconsistent (should not happen); fall back to a placement
      // ignoring them by sampling from an all-unknown line
      lineBuf.fill(UNK);
      st = samplePlacement(lineBuf, rows[r]);
    }
    starts.push(st);
    for (let b = 0; b < rows[r].length; b++) {
      for (let t = 0; t < rows[r][b]; t++) grid[r * w + st[b] + t] = 1;
    }
  }
  const colCost = new Int32Array(w);
  let total = 0;
  for (let c = 0; c < w; c++) { colCost[c] = saLineCost(grid, c, w, h, cols[c]); total += colCost[c]; }
  const bestGrid = grid.slice();
  let bestCost = total;
  let T = 2.0;
  const cool = Math.pow(0.02 / 2.0, 1 / Math.max(1, maxMoves));
  let sinceImprove = 0;
  let reheats = 0;
  const colCostAt = (c) => saLineCost(grid, c, w, h, cols[c]);

  for (let m = 0; m < maxMoves; m++) {
    if (bestCost === 0) break;
    // pick a row, biased toward rows crossing a violated column
    let r;
    if (rnd() < 0.7) {
      let c = (rnd() * w) | 0;
      for (let t = 0; t < 5 && colCost[c] === 0; t++) c = (rnd() * w) | 0;
      r = (rnd() * h) | 0;
    } else r = (rnd() * h) | 0;
    const clue = rows[r];
    const k = clue.length;
    if (k === 0) continue;
    const b = (rnd() * k) | 0;
    const dir = rnd() < 0.5 ? -1 : 1;
    const st = starts[r];
    const len = clue[b];
    const s0 = st[b];
    const ns = s0 + dir;
    if (ns < 0 || ns + len > w) continue;
    let cOld, cNew;
    if (dir === 1) {
      if (grid[r * w + s0 + len]) continue;
      if (b + 1 < k && ns + len === st[b + 1]) continue;
      cOld = s0; cNew = s0 + len;
    } else {
      if (grid[r * w + ns]) continue;
      if (b > 0 && ns === st[b - 1] + clue[b - 1]) continue;
      cOld = s0 + len - 1; cNew = ns;
    }
    // may not change a frozen cell
    if (frozen[r * w + cOld] || frozen[r * w + cNew]) continue;
    const old = colCost[cOld] + colCost[cNew];
    grid[r * w + cOld] = 0;
    grid[r * w + cNew] = 1;
    st[b] = ns;
    const nOld = colCostAt(cOld);
    const nNew = colCostAt(cNew);
    const delta = (nOld + nNew) - old;
    if (delta <= 0 || rnd() < Math.exp(-delta / T)) {
      colCost[cOld] = nOld; colCost[cNew] = nNew;
      total += delta;
      if (total < bestCost) {
        bestCost = total; bestGrid.set(grid); sinceImprove = 0;
      } else sinceImprove++;
    } else {
      grid[r * w + cOld] = 1;
      grid[r * w + cNew] = 0;
      st[b] = s0;
      sinceImprove++;
    }
    T *= cool;
    if (sinceImprove > 300000 && reheats < 6) {
      grid.set(bestGrid);
      for (let rr = 0; rr < h; rr++) {
        // rebuild this row's starts from the best grid
        const s2 = [];
        let run = 0;
        for (let x = 0; x < w; x++) {
          if (grid[rr * w + x]) { if (run === 0) s2.push(x); run++; }
          else run = 0;
        }
        starts[rr] = s2;
      }
      total = 0;
      for (let c = 0; c < w; c++) { colCost[c] = colCostAt(c); total += colCost[c]; }
      T = 1.0; sinceImprove = 0; reheats++;
    }
  }
  return { grid: bestGrid, cost: bestCost };
}

// ---------------------------------------------------------------- driver
function gridText(grid, w, h, asKnown) {
  // grid is Int8Array (UNK/FIL/EMP) when asKnown, else Uint8Array (0/1)
  let out = '';
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) {
      const v = grid[y * w + x];
      row += asKnown ? (v === FIL ? '#' : '.') : (v ? '#' : '.');
    }
    out += row + '\n';
  }
  return out;
}

const SA_MOVES_BIG = 3000000;
const SA_MOVES_MED = 800000;
const DPLL_NODES = 2000;

export function solvePuzzle(puzzle) {
  const { width: w, height: h, rows, cols } = puzzle;
  const grid = new Int8Array(w * h);
  const big = Math.max(w, h) >= 60;
  if (!propagate(grid, w, h, rows, cols)) {
    // contradictory from the start (should not happen); fall through to SA
  }
  // Probe only on small/medium puzzles: on the big tier it forces almost
  // nothing and costs far more than it saves.
  if (!big) {
    probe(grid, w, h, rows, cols);
  }
  if (countUnknown(grid) === 0 && isSolved(grid, w, h, rows, cols)) {
    return { text: gridText(grid, w, h, true), solved: true, method: 'exact' };
  }
  if (!big && countUnknown(grid) > 0) {
    const budget = { nodes: 0, maxNodes: DPLL_NODES };
    if (searchCells(grid, w, h, rows, cols, budget) && isSolved(grid, w, h, rows, cols)) {
      return { text: gridText(grid, w, h, true), solved: true, method: 'exact' };
    }
  }
  // Big tier (or exact engine failed): simulated annealing on the unknowns,
  // with the forced cells frozen.
  const maxMoves = big ? SA_MOVES_BIG : SA_MOVES_MED;
  const { grid: best, cost } = anneal(puzzle, grid, maxMoves);
  if (cost === 0) {
    // verify with the exact checker logic (run-edit 0 on every column + rows
    // satisfied by construction)
    return { text: gridText(best, w, h, false), solved: true, method: 'sa' };
  }
  // Not solved: output the best grid found (well-formed, so the instance stays
  // answered in format). Prefer the exact partial grid when the SA did not
  // improve on it is not meaningful (SA best is a complete grid); use SA best.
  return { text: gridText(best, w, h, false), solved: false, method: 'sa', cost };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { text, solved, method, cost } = solvePuzzle(puzzle);
    if (process.env.NG_DEBUG === '1') console.error(`${id} solved=${solved} method=${method}${cost !== undefined ? ` cost=${cost}` : ''}`);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), text);
  }
}

const isMain = !!process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url;
if (isMain) main();

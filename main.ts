// Nonogram solver: exact line solving (DP over placements) + backtracking search.
// Plain JavaScript in a .ts file (erasable syntax only). No clock, no randomness,
// no environment reads except the input/output locations the harness provides
// (same pattern as the kit starter: MAKEFUN_INPUT_DIR/MAKEFUN_OUTPUT_DIR, else
// the sandbox mounts /input and /output). Deterministic: fixed iteration order,
// work-based budgets (search nodes / line solves), never time-based.
//
// Input:  /input/<id>/puzzle.txt  "<width> <height>", then height row-clue lines,
//         then width column-clue lines; an empty clue is "0".
// Output: /output/<id>/solution.txt, one line per row, '#' filled, '.' empty.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Exact line solver.
//
// K: Int8Array length n, 0 = unknown, 1 = filled, 2 = empty.
// clue: number[] of block lengths, k blocks.
// Writes into fill[] / emp[] (Uint8Array length n): fill[i]=1 if cell i is
// filled in every placement consistent with K, emp[i]=1 if it is empty in
// every one. Returns false when no placement is consistent with K.
// All working arrays come from the reusable scratch object sc (sized for the
// largest line of the puzzle) so a line solve allocates nothing.
//
// Method: forward DP E[i][b] = first b blocks fit in cells [0..i); backward DP
// on the reversed line gives suffix feasibility S[e][b] = blocks b..k fit in
// [e..n). A cell can be filled iff some block has a valid start covering it;
// it can be empty iff some split point puts b blocks before it and the rest
// after it. Prefix sums make every check O(1); total O(n*k).
// ---------------------------------------------------------------------------
function lineSolve(K, clue, n, fill, emp, sc) {
  const k = clue.length;
  const W = k + 1;
  const pe = sc.pe, pf = sc.pf, E = sc.E, rE = sc.rE, cover = sc.cover;
  pe[0] = 0; pf[0] = 0;
  for (let i = 0; i < n; i++) {
    pe[i + 1] = pe[i] + (K[i] === 2 ? 1 : 0);
    pf[i + 1] = pf[i] + (K[i] === 1 ? 1 : 0);
  }
  E[0] = 1;
  for (let b = 1; b <= k; b++) E[b] = 0;
  for (let i = 1; i <= n; i++) {
    E[i * W] = pf[i] === 0 ? 1 : 0;
    for (let b = 1; b <= k; b++) {
      let v = 0;
      if (E[(i - 1) * W + b] && K[i - 1] !== 1) v = 1;
      else {
        const L = clue[b - 1];
        if (i >= L && pe[i] - pe[i - L] === 0) {
          const s = i - L;
          if (s === 0) { if (b === 1) v = 1; }
          else if (K[s - 1] !== 1 && E[(s - 1) * W + b - 1]) v = 1;
        }
      }
      E[i * W + b] = v;
    }
  }
  if (!E[n * W + k]) return false;

  // rE[j][c]: first c blocks of the reversed clue fit in the first j cells of
  // the reversed line, i.e. original blocks [k-c..k) fit in [n-j..n).
  rE[0] = 1;
  for (let c = 1; c <= k; c++) rE[c] = 0;
  for (let j = 1; j <= n; j++) {
    rE[j * W] = pf[n] - pf[n - j] === 0 ? 1 : 0;
    for (let c = 1; c <= k; c++) {
      let v = 0;
      if (rE[(j - 1) * W + c] && K[n - j] !== 1) v = 1;
      else {
        const L = clue[k - c];
        if (j >= L) {
          const a = n - j;
          if (pe[a + L] - pe[a] === 0) {
            const s = j - L;
            if (s === 0) { if (c === 1) v = 1; }
            else if (K[a + L] !== 1 && rE[(s - 1) * W + c - 1]) v = 1;
          }
        }
      }
      rE[j * W + c] = v;
    }
  }

  // canFill per cell: difference array over valid block starts.
  // A start s of block b is valid iff the prefix before s fits with a
  // separator (Fsep), the block cells are not known-empty, and the suffix
  // after s+L fits with a separator (or s+L == n and b is the last block).
  cover.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const L = clue[b];
    const kb = k - b - 1; // blocks after b, for the suffix index
    for (let s = 0; s + L <= n; s++) {
      if (s === 0 ? b !== 0 : K[s - 1] === 1 || !E[(s - 1) * W + b]) continue;
      if (pe[s + L] - pe[s] !== 0) continue;
      const e = s + L;
      if (e === n) { if (!rE[kb]) continue; }
      else if (K[e] === 1 || !rE[(n - e - 1) * W + kb]) continue;
      cover[s]++;
      cover[e]--;
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += cover[i];
    const canFill = run > 0;
    // Forced empty: some split with b blocks before cell i (E[i][b]: the first
    // b blocks fit in [0..i); cell i itself is the separator) and the rest
    // after it (suffix feasibility rE[n-i-1][k-b]).
    let canEmpty = 0;
    if (K[i] !== 1) {
      const ri = (n - i - 1) * W;
      for (let b = 0; b <= k; b++) {
        if (E[i * W + b] && rE[ri + k - b]) { canEmpty = 1; break; }
      }
    }
    if (!canFill && !canEmpty) return false; // cell can be neither: contradiction
    // Forced = can take one value but not the other.
    fill[i] = canFill && !canEmpty ? 1 : 0;
    emp[i] = canEmpty && !canFill ? 1 : 0;
  }
  return true;
}

// ---------------------------------------------------------------------------
// One puzzle: propagation to a fixed point, probing (single-cell lookahead)
// to a fixpoint, then deterministic DFS branching on whole line placements
// (or the best-split cell when a line has many placements).
// Trail-based backtracking: cells only ever go unknown -> known inside one
// puzzle solve, so undoing a decision means resetting the trailed cells to
// unknown and re-enqueuing their lines. No snapshots, no clock.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Belief Propagation (sum-product, log-space) for nonograms.
//
// Each cell has exactly two factors (its row clue, its column clue). Messages
// are log-odds. Per line, a forward-backward DP over placements with per-cell
// log-odds priors gives each cell's marginal; the factor-to-cell message is
// the marginal minus the cell's incoming message from the other factor
// (cavity). Damped (0.5), clipped to +-30, iterated to convergence or a fixed
// cap. Deterministic: fixed order, fixed cap, no clock, no randomness.
// Used ONLY for large puzzles that the exact solver cannot crack: the
// converged beliefs pin down ~95% of the cells, leaving a small remainder
// that the exact DFS finishes in a handful of nodes.
// ---------------------------------------------------------------------------
const BP_NEG = -1e100;
function bpLogAddExp(a, b) {
  if (a < b) { const t = a; a = b; b = t; }
  if (a === BP_NEG) return BP_NEG;
  const d = b - a;
  if (d < -50) return a;
  return a + Math.log1p(Math.exp(d));
}
// lw[j] = log-odds prior for cell j filled. Returns Float64Array of marginal
// log-odds (logP1 - logP0) per cell. alpha/beta/pl are scratch arrays.
function bpLineMarginals(lw, cl, n, alpha, beta, pl) {
  const k = cl.length, Wd = k + 1;
  pl[0] = 0;
  for (let i = 0; i < n; i++) pl[i + 1] = pl[i] + lw[i];
  for (let b = 0; b <= k; b++) alpha[b] = b === 0 ? 0 : BP_NEG;
  for (let i = 1; i <= n; i++) {
    const base = i * Wd, pb = base - Wd;
    alpha[base] = alpha[pb];
    for (let b = 1; b <= k; b++) {
      let v = alpha[pb + b];
      const L = cl[b - 1];
      if (i >= L) {
        const s = i - L, fill = pl[i] - pl[s];
        let prev;
        if (s === 0) prev = b === 1 ? 0 : BP_NEG;
        else prev = alpha[(s - 1) * Wd + b - 1];
        if (prev > BP_NEG / 2) v = bpLogAddExp(v, prev + fill);
      }
      alpha[base + b] = v;
    }
  }
  for (let b = 0; b <= k; b++) beta[n * Wd + b] = b === k ? 0 : BP_NEG;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * Wd, nb = base + Wd;
    for (let b = 0; b <= k; b++) {
      let v = beta[nb + b];
      if (b < k) {
        const L = cl[b], e = i + L;
        if (e <= n) {
          const fill = pl[e] - pl[i];
          let after;
          if (e < n) after = beta[(e + 1) * Wd + b + 1];
          else after = beta[n * Wd + b + 1];
          if (after > BP_NEG / 2) v = bpLogAddExp(v, fill + after);
        }
      }
      beta[base + b] = v;
    }
  }
  const out = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    let l0 = BP_NEG;
    for (let b = 0; b <= k; b++) {
      const a = alpha[j * Wd + b], bb = beta[(j + 1) * Wd + b];
      if (a > BP_NEG / 2 && bb > BP_NEG / 2) l0 = bpLogAddExp(l0, a + bb);
    }
    let l1 = BP_NEG;
    for (let b = 0; b < k; b++) {
      const L = cl[b];
      for (let s = Math.max(0, j - L + 1); s <= j; s++) {
        const e = s + L;
        if (e > n) continue;
        let before;
        if (s === 0) before = b === 0 ? 0 : BP_NEG;
        else before = alpha[(s - 1) * Wd + b];
        let after;
        if (e < n) after = beta[(e + 1) * Wd + b + 1];
        else after = beta[n * Wd + b + 1];
        if (before > BP_NEG / 2 && after > BP_NEG / 2) l1 = bpLogAddExp(l1, before + (pl[e] - pl[s]) + after);
      }
    }
    out[j] = l1 - l0;
  }
  return out;
}
// Run BP on one puzzle. Returns Float64Array beliefs (row-major log-odds).
function runBP(W, H, rows, cols) {
  let maxK = 0;
  for (const c of rows) maxK = Math.max(maxK, c.length);
  for (const c of cols) maxK = Math.max(maxK, c.length);
  const maxN = Math.max(W, H);
  const alpha = new Float64Array((maxN + 1) * (maxK + 1));
  const beta = new Float64Array((maxN + 1) * (maxK + 1));
  const pl = new Float64Array(maxN + 1);
  const lw = new Float64Array(maxN);
  let rowMsg = new Float64Array(W * H), colMsg = new Float64Array(W * H);
  const clip = (v) => v > 30 ? 30 : v < -30 ? -30 : v;
  for (let it = 0; it < 120; it++) {
    let maxChange = 0;
    const newRow = new Float64Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) lw[x] = colMsg[x * H + y];
      const out = bpLineMarginals(lw, rows[y], W, alpha, beta, pl);
      for (let x = 0; x < W; x++) newRow[y * W + x] = clip(out[x] - colMsg[x * H + y]);
    }
    const newCol = new Float64Array(W * H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) lw[y] = newRow[y * W + x];
      const out = bpLineMarginals(lw, cols[x], H, alpha, beta, pl);
      for (let y = 0; y < H; y++) newCol[x * H + y] = clip(out[y] - newRow[y * W + x]);
    }
    for (let i = 0; i < W * H; i++) {
      const nr = rowMsg[i] + 0.5 * (newRow[i] - rowMsg[i]);
      const nc = colMsg[i] + 0.5 * (newCol[i] - colMsg[i]);
      if (Math.abs(nr - rowMsg[i]) > maxChange) maxChange = Math.abs(nr - rowMsg[i]);
      if (Math.abs(nc - colMsg[i]) > maxChange) maxChange = Math.abs(nc - colMsg[i]);
      rowMsg[i] = nr; colMsg[i] = nc;
    }
    if (maxChange < 0.005) break;
  }
  const belief = new Float64Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) belief[y * W + x] = rowMsg[y * W + x] + colMsg[x * H + y];
  return belief;
}
// BP path for a large puzzle: run BP once, then try confidence thresholds
// from loose to strict. Each attempt fixes the cells BP is confident about
// and lets the exact solver finish the small remainder (probing skipped: the
// remainder is small and DFS handles it). A wrong confident cell makes the
// attempt unsatisfiable, so we retry with a stricter threshold; if all fail,
// the caller falls back to the plain exact solver.
// Belief-guided DFS for the BP remainder. The grid starts from the
// BP-fixed cells; propagate to a fixpoint, then branch on the first unknown
// cell (row-major), trying the belief-preferred value first. Snapshot copies
// per node. The remainder is small (~250 cells) so this is cheap, and the
// belief ordering is what makes it work: the placement-branching DFS does
// not use the beliefs and wanders (i010: 1500+ nodes, no solve; this DFS:
// ~30 nodes). Work-budgeted by nodes and line solves; deterministic.
function solveBPRemainder(W, H, rows, cols, init, belief, nodeCap, solveCap, stats) {
  let maxK = 0;
  for (const c of rows) maxK = Math.max(maxK, c.length);
  for (const c of cols) maxK = Math.max(maxK, c.length);
  const maxN = Math.max(W, H);
  const sc = {
    pe: new Int32Array(maxN + 1), pf: new Int32Array(maxN + 1),
    E: new Uint8Array((maxN + 1) * (maxK + 1)), rE: new Uint8Array((maxN + 1) * (maxK + 1)),
    cover: new Int32Array(maxN + 1),
  };
  const lineK = new Int8Array(maxN), fill = new Uint8Array(maxN), emp = new Uint8Array(maxN);
  let solves = 0, nodes = 0, aborted = false;
  function propagate(grid) {
    const q = [];
    const inQ = new Uint8Array(H + W);
    const push = (id) => { if (!inQ[id]) { inQ[id] = 1; q.push(id); } };
    for (let i = 0; i < H + W; i++) push(i);
    while (q.length) {
      const id = q.pop(); inQ[id] = 0;
      const isRow = id < H, idx = isRow ? id : id - H, n = isRow ? W : H, clue = isRow ? rows[idx] : cols[idx];
      if (isRow) { for (let x = 0; x < W; x++) lineK[x] = grid[idx * W + x]; }
      else { for (let y = 0; y < H; y++) lineK[y] = grid[y * W + idx]; }
      fill.fill(0, 0, n); emp.fill(0, 0, n);
      solves++; stats.lineSolves++;
      if (solves > solveCap) { aborted = true; return false; }
      if (!lineSolve(lineK, clue, n, fill, emp, sc)) return false;
      if (isRow) {
        for (let x = 0; x < W; x++) {
          const p = idx * W + x;
          if (grid[p] === 0 && fill[x]) { grid[p] = 1; push(idx); push(H + x); }
          else if (grid[p] === 0 && emp[x]) { grid[p] = 2; push(idx); push(H + x); }
        }
      } else {
        for (let y = 0; y < H; y++) {
          const p = y * W + idx;
          if (grid[p] === 0 && fill[y]) { grid[p] = 1; push(y); push(idx + H); }
          else if (grid[p] === 0 && emp[y]) { grid[p] = 2; push(y); push(idx + H); }
        }
      }
    }
    return true;
  }
  function dfs(grid) {
    let p = -1;
    for (let i = 0; i < W * H; i++) if (grid[i] === 0) { p = i; break; }
    if (p < 0) return true;
    if (++nodes > nodeCap) { aborted = true; return false; }
    const order = belief[p] >= 0 ? [1, 2] : [2, 1];
    for (const v of order) {
      const g2 = Int8Array.from(grid);
      g2[p] = v;
      if (propagate(g2) && dfs(g2)) { grid.set(g2); return true; }
      if (aborted) return false;
    }
    return false;
  }
  const grid = Int8Array.from(init);
  if (!propagate(grid)) return { g: grid, solved: false, aborted, nodes };
  const solved = dfs(grid);
  return { g: grid, solved, aborted, nodes };
}
function solveWithBP(W, H, rows, cols, stats) {
  const belief = runBP(W, H, rows, cols);
  const thresholds = [10, 15, 20, 25];
  for (const th of thresholds) {
    const init = new Int8Array(W * H);
    for (let p = 0; p < W * H; p++) {
      if (Math.abs(belief[p]) > th) init[p] = belief[p] > 0 ? 1 : 2;
    }
    const r = solveBPRemainder(W, H, rows, cols, init, belief, 20000, 30000, stats);
    if (r.solved) return r;
  }
  return { g: new Int8Array(W * H), solved: false, aborted: false, nodes: 0 };
}

function solvePuzzle(W, H, rows, cols, nodeCap, perPuzzleCap, stats, init, skipProbe) {
  const startSolves = stats.lineSolves;
  const g = new Int8Array(W * H); // 0 unknown, 1 filled, 2 empty
  let unknown = W * H;
  const rowUnknown = new Int32Array(H).fill(W);
  const colUnknown = new Int32Array(W).fill(H);

  // Scratch buffers for line solving, sized for the largest line/clue.
  let maxK = 0;
  for (const c of rows) maxK = Math.max(maxK, c.length);
  for (const c of cols) maxK = Math.max(maxK, c.length);
  const maxN = Math.max(W, H);
  const sc = {
    pe: new Int32Array(maxN + 1),
    pf: new Int32Array(maxN + 1),
    E: new Uint8Array((maxN + 1) * (maxK + 1)),
    rE: new Uint8Array((maxN + 1) * (maxK + 1)),
    cover: new Int32Array(maxN + 1),
    cF: new Float64Array((maxN + 1) * (maxK + 1)),
    cG: new Float64Array((maxN + 1) * (maxK + 1)),
    cpe: new Int32Array(maxN + 1),
  };
  const lineK = new Int8Array(maxN);
  const fill = new Uint8Array(maxN);
  const emp = new Uint8Array(maxN);

  const totalLines = H + W;
  const q = new Int32Array(totalLines + 16);
  let qLen = 0;
  const inQ = new Uint8Array(totalLines);
  const pushLine = (id) => {
    if (!inQ[id]) { inQ[id] = 1; q[qLen++] = id; }
  };
  const pushAll = () => { for (let i = 0; i < totalLines; i++) pushLine(i); };

  // Trail of set cells (positions), for backtracking.
  const trail = new Int32Array(W * H);
  let trailLen = 0;

  function setCell(p, val) {
    g[p] = val;
    unknown--;
    trail[trailLen++] = p;
    const y = (p / W) | 0, x = p - y * W;
    rowUnknown[y]--;
    colUnknown[x]--;
    pushLine(y);
    pushLine(H + x);
  }

  function solveLine(id) {
    const isRow = id < H;
    const idx = isRow ? id : id - H;
    if ((isRow ? rowUnknown[idx] : colUnknown[idx]) === 0) return true;
    stats.lineSolves++;
    const n = isRow ? W : H;
    const clue = isRow ? rows[idx] : cols[idx];
    if (isRow) {
      for (let x = 0; x < W; x++) lineK[x] = g[idx * W + x];
    } else {
      for (let y = 0; y < H; y++) lineK[y] = g[y * W + idx];
    }
    fill.fill(0, 0, n);
    emp.fill(0, 0, n);
    if (!lineSolve(lineK, clue, n, fill, emp, sc)) return false;
    if (isRow) {
      for (let x = 0; x < W; x++) {
        const p = idx * W + x;
        if (g[p] === 0 && fill[x]) setCell(p, 1);
        else if (g[p] === 0 && emp[x]) setCell(p, 2);
      }
    } else {
      for (let y = 0; y < H; y++) {
        const p = y * W + idx;
        if (g[p] === 0 && fill[y]) setCell(p, 1);
        else if (g[p] === 0 && emp[y]) setCell(p, 2);
      }
    }
    return true;
  }

  function propagate() {
    while (qLen > 0) {
      const id = q[--qLen];
      inQ[id] = 0;
      if (!solveLine(id)) return false;
    }
    return true;
  }

  function undoTo(mark) {
    while (trailLen > mark) {
      const p = trail[--trailLen];
      g[p] = 0;
      unknown++;
      const y = (p / W) | 0, x = p - y * W;
      rowUnknown[y]++;
      colUnknown[x]++;
      pushLine(y);
      pushLine(H + x);
    }
  }

  function clearQueue() {
    qLen = 0;
    inQ.fill(0);
  }

  let aborted = false;
  let nodes = 0;

  // Placement counting DP for one line. Fills sc.cF (forward counts) and
  // sc.cG (backward counts), both capped at CAP, and returns the total number
  // of placements consistent with K (capped at CAP). Used to pick the
  // branching line/cell and to enumerate placements when there are few.
  const CAP = 100000;
  function lineCount(K, clue, n) {
    const k = clue.length, Wd = maxK + 1;
    const F = sc.cF, G = sc.cG, pe = sc.cpe;
    pe[0] = 0;
    for (let i = 0; i < n; i++) pe[i + 1] = pe[i] + (K[i] === 2 ? 1 : 0);
    F[0] = 1;
    for (let b = 1; b <= k; b++) F[b] = 0;
    for (let i = 1; i <= n; i++) {
      F[i * Wd] = K[i - 1] !== 1 ? F[(i - 1) * Wd] : 0;
      for (let b = 1; b <= k; b++) {
        let v = 0;
        if (K[i - 1] !== 1) v = F[(i - 1) * Wd + b];
        const L = clue[b - 1];
        if (i >= L && pe[i] - pe[i - L] === 0) {
          const s = i - L;
          if (s === 0) { if (b === 1) v = Math.min(CAP, v + 1); }
          else if (K[s - 1] !== 1) v = Math.min(CAP, v + F[(s - 1) * Wd + b - 1]);
        }
        F[i * Wd + b] = v;
      }
    }
    const total = F[n * Wd + k];
    G[0] = 1;
    for (let c = 1; c <= k; c++) G[c] = 0;
    for (let j = 1; j <= n; j++) {
      G[j * Wd] = K[n - j] !== 1 ? G[(j - 1) * Wd] : 0;
      for (let c = 1; c <= k; c++) {
        let v = 0;
        if (K[n - j] !== 1) v = G[(j - 1) * Wd + c];
        const L = clue[k - c];
        if (j >= L) {
          const a = n - j;
          if (pe[a + L] - pe[a] === 0) {
            const e = j - L;
            if (e === 0) { if (c === 1) v = Math.min(CAP, v + 1); }
            else if (K[a + L] !== 1) v = Math.min(CAP, v + G[(e - 1) * Wd + c - 1]);
          }
        }
        G[j * Wd + c] = v;
      }
    }
    return total;
  }

  // Enumerate every placement of clue consistent with K into out (each an
  // Int8Array of 1/2). Only called when lineCount says there are few.
  function enumPlacements(K, clue, n, out) {
    const cur = new Int8Array(n).fill(2);
    const suf = new Int32Array(clue.length + 1);
    suf[clue.length] = -1; // min cells for blocks b.. = sum + (k-b-1) separators
    for (let b = clue.length - 1; b >= 0; b--) suf[b] = suf[b + 1] + clue[b] + 1;
    (function rec(b, pos) {
      if (b === clue.length) {
        for (let i = pos; i < n; i++) if (K[i] === 1) return;
        out.push(cur.slice());
        return;
      }
      const L = clue[b];
      for (let s = pos; s + suf[b] <= n; s++) {
        let ok = true;
        for (let i = pos; i < s; i++) if (K[i] === 1) { ok = false; break; }
        if (!ok) break;
        for (let i = s; i < s + L; i++) if (K[i] === 2) { ok = false; break; }
        if (!ok) continue;
        if (s + L < n && K[s + L] === 1) continue; // separator (or trailing empty) must not be filled
        for (let i = s; i < s + L; i++) cur[i] = 1;
        rec(b + 1, s + L + 1);
        for (let i = s; i < s + L; i++) cur[i] = 2;
      }
    })(0, 0);
  }

  // Deterministic DFS. Branch line = row/col with fewest unknowns. If it has
  // few placements, branch over whole placements; else branch on the unknown
  // cell whose fill-count (from the counting DP) splits the placements most
  // evenly, trying the majority value first. No probing, no restarts, no
  // clock: budgets are node count and the per-puzzle line-solve count.
  function dfs() {
    nodes++;
    stats.nodes++;
    if (nodes > nodeCap || stats.lineSolves - startSolves > perPuzzleCap) { aborted = true; return false; }
    if (!propagate()) return false;
    if (unknown === 0) return true;
    // Branch line = the line with the fewest consistent placements (counted
    // with the DP, capped at CAP); tie-break by fewest unknown cells, then
    // lowest id, rows before columns. Re-count the winner to refill cF/cG.
    let bestLine = -1, bestTotal = Infinity, bestCount = Infinity;
    for (let id = 0; id < H + W; id++) {
      const isR = id < H, ix = isR ? id : id - H;
      const unk = isR ? rowUnknown[ix] : colUnknown[ix];
      if (unk === 0) continue;
      const n2 = isR ? W : H;
      const cl = isR ? rows[ix] : cols[ix];
      if (isR) { for (let x = 0; x < W; x++) lineK[x] = g[ix * W + x]; }
      else { for (let y = 0; y < H; y++) lineK[y] = g[y * W + ix]; }
      const t = lineCount(lineK, cl, n2);
      if (t < bestTotal || (t === bestTotal && unk < bestCount)) {
        bestTotal = t; bestCount = unk; bestLine = id;
      }
    }
    const isRow = bestLine < H;
    const idx = isRow ? bestLine : bestLine - H;
    const n = isRow ? W : H;
    const clue = isRow ? rows[idx] : cols[idx];
    if (isRow) { for (let x = 0; x < W; x++) lineK[x] = g[idx * W + x]; }
    else { for (let y = 0; y < H; y++) lineK[y] = g[y * W + idx]; }
    const total = lineCount(lineK, clue, n);
    if (total === 0) return false;
    const mark = trailLen;
    if (total <= 32) {
      const pls = [];
      enumPlacements(lineK, clue, n, pls);
      for (const pl of pls) {
        undoTo(mark);
        if (isRow) { for (let x = 0; x < W; x++) { const p = idx * W + x; if (g[p] === 0) setCell(p, pl[x]); } }
        else { for (let y = 0; y < H; y++) { const p = y * W + idx; if (g[p] === 0) setCell(p, pl[y]); } }
        if (dfs()) return true;
        if (aborted) return false;
      }
      undoTo(mark);
      return false;
    }
    // Best-split cell: fillCount[i] = total - placements with cell i empty.
    const Wd = maxK + 1;
    let bestI = -1, bestDiff = Infinity, bestFill = 0;
    for (let i = 0; i < n; i++) {
      if (lineK[i] !== 0) continue;
      let e = 0;
      const ri = n - i - 1;
      for (let b = 0; b <= clue.length; b++) {
        e = Math.min(CAP, e + Math.min(CAP, sc.cF[i * Wd + b] * sc.cG[ri * Wd + clue.length - b]));
      }
      const f = Math.max(0, total - e);
      const diff = Math.abs(f - total / 2);
      if (diff < bestDiff) { bestDiff = diff; bestI = i; bestFill = f; }
    }
    const p = isRow ? idx * W + bestI : bestI * W + idx;
    const first = bestFill * 2 >= total ? 1 : 2;
    for (const val of [first, 3 - first]) {
      undoTo(mark);
      setCell(p, val);
      if (dfs()) return true;
      if (aborted) return false;
    }
    undoTo(mark);
    return false;
  }

  if (init) {
    for (let p = 0; p < W * H; p++) if (init[p] !== 0) setCell(p, init[p]);
  }
  pushAll();
  if (!propagate()) return { g, solved: false, aborted: false, nodes: 0 };
  // Probing (lookahead) to a fixpoint: one sweep per pass over the unknown
  // cells; a trial value that contradicts forces the other value. A forced
  // cell takes effect at once for the rest of the sweep (no rescan from the
  // start). Work-budgeted by line solves; stops when a pass forces nothing.
  // Skipped on the BP path: the remainder is small and DFS handles it.
  let probeAborted = false;
  for (let pass = 0; pass < (skipProbe ? 0 : 50) && unknown > 0; pass++) {
    let forcedThis = 0;
    for (let p = 0; p < W * H; p++) {
      if (g[p] !== 0) continue;
      if (stats.lineSolves - startSolves > perPuzzleCap) { probeAborted = true; break; }
      const mark = trailLen;
      let forced = 0;
      setCell(p, 1);
      if (!propagate()) forced = 2;
      undoTo(mark);
      clearQueue();
      if (!forced) {
        setCell(p, 2);
        if (!propagate()) forced = 1;
        undoTo(mark);
        clearQueue();
      }
      if (forced) {
        setCell(p, forced);
        if (!propagate()) return { g, solved: false, aborted: false, nodes: 0 };
        forcedThis++;
      }
    }
    if (forcedThis === 0 || probeAborted) break;
  }
  if (unknown === 0) return { g, solved: true, aborted: false, nodes: 0 };
  const solved = dfs();
  return { g, solved, aborted, nodes };
}

// ---------------------------------------------------------------------------
// Driver: read all puzzles, solve smallest first, write every solution.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

function main() {
  const ids = readdirSync(IN).sort();
  const stats = { lineSolves: 0, nodes: 0 };
  for (const id of ids) {
    const { W, H, rows, cols } = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
    // Per-puzzle budgets only (no shared/global cap): probe + DFS share one
    // per-puzzle line-solve cap, so a hard puzzle can never starve the ones
    // after it. 120000 keeps i005 solvable (it needs ~106000, all probe)
    // while bounding the whole set to ~610000 solves; nodeCap is per puzzle
    // already. No clock anywhere.
    const nodeCap = 20000;
    const perPuzzleCap = 120000;
    let res;
    if (Math.max(W, H) >= 55) {
      // Large puzzle: the exact solver alone cannot crack it (it burns its
      // whole budget probing). Try BP + decimation first; fall back to the
      // plain exact solver if every threshold fails.
      res = solveWithBP(W, H, rows, cols, stats);
      if (!res.solved) res = solvePuzzle(W, H, rows, cols, nodeCap, 60000, stats);
    } else {
      res = solvePuzzle(W, H, rows, cols, nodeCap, perPuzzleCap, stats);
    }
    const { g, solved, aborted, nodes } = res;
    const out = [];
    for (let y = 0; y < H; y++) {
      let s = '';
      for (let x = 0; x < W; x++) s += g[y * W + x] === 1 ? '#' : '.';
      out.push(s);
    }
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(join(OUT, id, 'solution.txt'), out.join('\n') + '\n');
    process.stderr.write(`${id} ${W}x${H} solved=${solved} aborted=${aborted} nodes=${nodes} lineSolves=${stats.lineSolves}\n`);
  }
  process.stderr.write(`total nodes=${stats.nodes} lineSolves=${stats.lineSolves}\n`);
}

main();

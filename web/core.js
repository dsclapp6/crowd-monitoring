// The crowd logic, the same as tracker.py, analytics.py and parts of crowd.py. No page and no video in here,
// so web_check.mjs can run it on the same boxes as the Python version and compare.
// A box is [x0, y0, x1, y1, confidence]. A row is [frame, id, x0, y0, x1, y1, confidence, X, Y], X and Y in meters.

const HIDDEN = 2, MEASURE = 0.08, PUSH = 0.2, CALM = 2, REACH = 0.5;      // explained in tracker.py
const OVERLAP = 0.25;
export const CELL = 1;                                                    // meters, one square of the density map

export function iou(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h + 1e-9);
}

/** Corners of overlapping squares that cover the picture. */
export function tiles(w, h, size) {
  const starts = len => {
    if (len <= size) return [0];
    const n = Math.ceil((len - OVERLAP * size) / (size * (1 - OVERLAP)));
    return Array.from({ length: n }, (_, i) => Math.round((len - size) * i / (n - 1)));
  };
  return starts(h).flatMap(y => starts(w).map(x => [x, y, Math.min(w, x + size), Math.min(h, y + size)]));
}

/** Drop boxes cut by a tile's edge and doubles from two tiles. */
export function merge(parts, w, h) {
  const all = [];
  for (const { tile: [x0, y0, x1, y1], boxes } of parts)
    for (const b of boxes) {
      const cut = (b[0] < 3 && x0 > 0) || (b[1] < 3 && y0 > 0) || (b[2] > x1 - x0 - 3 && x1 < w) || (b[3] > y1 - y0 - 3 && y1 < h);
      if (!cut) all.push([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0, b[4]]);
    }
  all.sort((a, b) => b[4] - a[4]);
  const keep = [];
  for (const b of all) if (!keep.some(k => iou(k, b) > 0.7)) keep.push(b);
  return keep;
}

/** Best one-to-one pairing: cost[i][j], lowest total. Returns [i, j] pairs, min(rows, columns) of them. */
export function assign(cost) {
  let n = cost.length, m = n ? cost[0].length : 0;
  if (!n || !m) return [];
  if (n > m) return assign(cost[0].map((_, j) => cost.map(r => r[j]))).map(([j, i]) => [i, j]);
  const u = new Float64Array(n + 1), v = new Float64Array(m + 1), p = new Int32Array(m + 1), way = new Int32Array(m + 1);
  for (let i = 1; i <= n; i++) {
    const low = new Float64Array(m + 1).fill(Infinity), used = new Uint8Array(m + 1);
    let j0 = 0;
    p[0] = i;
    do {
      used[j0] = 1;
      const i0 = p[j0], row = cost[i0 - 1];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= m; j++) if (!used[j]) {
        const c = row[j - 1] - u[i0] - v[j];
        if (c < low[j]) { low[j] = c; way[j] = j0; }
        if (low[j] < delta) { delta = low[j]; j1 = j; }
      }
      for (let j = 0; j <= m; j++) if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else low[j] -= delta;
      j0 = j1;
    } while (p[j0]);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const out = [];
  for (let j = 1; j <= m; j++) if (p[j]) out.push([p[j] - 1, j - 1]);
  return out;
}

const grow = (b, pad) => { const w = (b[2] - b[0]) * pad, h = (b[3] - b[1]) * pad; return [b[0] - w, b[1] - h, b[2] + w, b[3] + h]; };

/** One running guess per person (a Kalman filter). Position and motion only, never appearance. */
export class Tracker {
  constructor(fps, sure, unsure = 0.1) { Object.assign(this, { dt: 1 / fps, sure, unsure, next: 1, people: [] }); }

  predict() {
    const dt = this.dt, q = PUSH ** 2 * dt;
    for (const t of this.people) {
      const slow = t.unseen > 0 ? 0.5 ** (dt / CALM) : 1, [p, c, v] = t.cov;
      for (let i = 0; i < 4; i++) { t.vel[i] *= slow; t.pos[i] += t.vel[i] * dt; }
      t.pos[2] = Math.max(t.pos[2], 1); t.pos[3] = Math.max(t.pos[3], 1);
      t.cov = [p + 2 * dt * c + dt * dt * v + q * dt * dt / 3, c + dt * v + q * dt / 2, v + q];
    }
  }

  correct(t, b) {
    const seen = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]], [p, c, v] = t.cov;
    const noise = MEASURE ** 2 * (1 + 3 * (1 - b[4]) ** 2), gp = p / (p + noise), gc = c / (p + noise);
    for (let i = 0; i < 4; i++) { const gap = seen[i] - t.pos[i]; t.pos[i] += gp * gap; t.vel[i] += gc * gap; }
    t.cov = [(1 - gp) * p, (1 - gp) * c, v - gc * c];
    t.unseen = 0; t.hits++; t.free = false;
  }

  /** Pairs and corrects; returns the boxes nobody claimed. */
  pair(people, boxes, limit, out, pad = 0) {
    if (!people.length || !boxes.length) return boxes;
    const wide = boxes.map(b => grow(b, pad));
    const cost = people.map(({ pos: [cx, cy, w, h], unseen }) => {
      const own = grow([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], pad), reach = REACH + 0.3 * unseen;
      return boxes.map((b, j) => {
        const o = iou(own, wide[j]);
        if (!o) return 0;
        const r = h / (b[3] - b[1]), far = Math.hypot(cx - (b[0] + b[2]) / 2, cy - h / 2 - b[1]) / h;
        return -o * Math.sqrt(Math.min(r, 1 / r)) * Math.exp(-((far / reach) ** 2) / 2);
      });
    });
    const taken = new Set();
    for (const [i, j] of assign(cost)) if (-cost[i][j] >= limit) {
      this.correct(people[i], boxes[j]);
      out.push([people[i].id, ...boxes[j]]);
      taken.add(j);
    }
    return boxes.filter((_, j) => !taken.has(j));
  }

  /** Boxes of one frame in, [id, x0, y0, x1, y1, confidence] out. */
  update(boxes) {
    this.predict();
    const out = [], all = this.people, strong = boxes.filter(b => b[4] >= this.sure), weak = boxes.filter(b => b[4] < this.sure && b[4] >= this.unsure);
    for (const t of all) { t.free = true; t.firm = t.hits >= 3; }
    let left = this.pair(all.filter(t => t.firm), strong, 0.2, out);
    this.pair(all.filter(t => t.free && t.firm && t.unseen <= this.dt), weak, 0.5, out);
    left = this.pair(all.filter(t => t.free && t.firm), left, 0.3, out, 0.3);
    left = this.pair(all.filter(t => t.free && !t.firm), left, 0.3, out);
    for (const t of all) if (t.free) t.unseen += this.dt;
    for (const b of left) {
      const id = this.next++;
      all.push({ id, pos: [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]], vel: [0, 0, 0, 0], cov: [MEASURE ** 2, 0, 1], unseen: 0, hits: 1 });
      out.push([id, ...b]);
    }
    this.people = all.filter(t => t.unseen < (t.hits >= 3 ? HIDDEN : this.dt / 2));
    return out;
  }
}

/** Straight line through points, least squares. */
function fit(x, y) {
  const n = x.length, mx = x.reduce((a, b) => a + b, 0) / n, my = y.reduce((a, b) => a + b, 0) / n;
  let a = 0, b = 0;
  for (let i = 0; i < n; i++) { a += (x[i] - mx) * (y[i] - my); b += (x[i] - mx) ** 2; }
  const k = b ? a / b : 0;
  return [k, my - k * mx];
}

/** How tall is a person whose feet are at row y? Returns [k, c] of height = k * y + c, or null when the view does not tell. */
export function heightLine(boxes, bottom) {
  let good = boxes.filter(b => b[4] > 0.6 && b[3] < bottom - 5).map(b => [b[3], b[3] - b[1]]);
  if (good.length < 50) return null;
  let k, c;
  for (let i = 0; i < 5; i++) {
    [k, c] = fit(good.map(g => g[0]), good.map(g => g[1]));
    const err = good.map(([f, t]) => t - (k * f + c)), mean = err.reduce((a, b) => a + b, 0) / err.length;
    const sd = Math.sqrt(err.reduce((a, b) => a + (b - mean) ** 2, 0) / err.length);
    good = good.filter((_, j) => Math.abs(err[j]) <= 1.5 * sd + 1e-6);
  }
  return k > 0 && k < 0.9 ? [k, c] : null;
}

const times = (m, x, y) => m.map(r => r[0] * x + r[1] * y + r[2]);
export function invert(m) {
  const [[a, b, c], [d, e, f], [g, h, i]] = m, A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, det = a * A + b * B + c * C;
  return [[A, c * h - b * i, b * f - c * e], [B, a * i - c * g, c * d - a * f], [C, b * g - a * h, a * e - b * d]].map(r => r.map(v => v / det));
}

/** The map from picture to floor through four matching points, or null if three of them are on one line. */
export function homography(from, to) {
  const M = [];
  from.forEach(([x, y], i) => {
    const [u, v] = to[i];
    M.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  });
  for (let c = 0; c < 8; c++) {
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-9) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < 8; r++) if (r !== c) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k < 9; k++) M[r][k] -= f * M[c][k];
    }
  }
  const h = M.map((r, i) => r[8] / r[i]);
  return [h.slice(0, 3), h.slice(3, 6), [h[6], h[7], 1]];
}

export class Floor {
  /** middle: a picture point that is certainly on the floor; it tells which side of the horizon is ground. */
  constructor(H, middle) {
    this.H = H; this.inv = invert(H);
    this.sign = Math.sign(times(H, ...middle)[2]);
  }
  toFloor(x, y) { const [a, b, c] = times(this.H, x, y); return c * this.sign <= 1e-12 ? null : [a / c, b / c]; }
  toImage(x, y) { const [a, b, c] = times(this.inv, x, y); return [a / c, b / c]; }
}

/** The floor guessed from how tall people look, taking 1.7 m as the average. Distances away from the camera are rough. */
export function guessFloor(line, w, h) {
  const [k, c] = line, f = 1.1 * w, cam = 1.7 / k;
  return new Floor([[cam, 0, -cam * w / 2], [0, 0, -f * cam], [0, 1, c / k]], [w / 2, h]);
}

/** No usable slant in the view: treat the picture itself as the plan, sized by the usual height of a person. */
export function flatFloor(boxes, w, h) {
  const tall = boxes.map(b => b[3] - b[1]).sort((a, b) => a - b), s = 1.7 / (tall[tall.length >> 1] || h / 4);
  return new Floor([[s, 0, -s * w / 2], [0, s, -s * h], [0, 0, 1]], [w / 2, h / 2]);
}

const percentile = (v, p) => { const s = [...v].sort((a, b) => a - b), i = (s.length - 1) * p, f = Math.floor(i); return s[f] + (s[Math.min(f + 1, s.length - 1)] - s[f]) * (i - f); };

const byId = rows => { const m = new Map(); for (const r of rows) m.has(r[1]) ? m.get(r[1]).push(r) : m.set(r[1], [r]); return m; };

/** Row of the feet for every row. Short boxes hide legs, so those take head position plus the person's usual height. */
function feet(rows, line) {
  if (!line) return rows.map(r => r[5]);
  const [k, c] = line, out = new Map(), ratio = r => (r[5] - r[3]) / Math.max(k * r[5] + c, 1);
  for (const track of byId(rows).values()) {
    const s = Math.min(1.2, Math.max(0.8, percentile(track.map(ratio), 0.8)));
    for (const r of track) {
      const full = (r[3] + s * c) / (1 - s * k), a = Math.min(1, Math.max(0, (ratio(r) / s - 0.75) / 0.2));
      out.set(r, a * r[5] + (1 - a) * full);
    }
  }
  return rows.map(r => out.get(r));
}

/** Rejoin a track that vanished with one that appeared where the first was heading. Motion only. */
export function stitch(rows, fps, maxGap = 3) {
  const groups = [...byId(rows.filter(r => r[7] !== null)).values()].sort((a, b) => a[0][1] - b[0][1]), k = Math.max(2, Math.round(fps));
  const speed = g => { const a = g[0], b = g[g.length - 1], dt = (b[0] - a[0]) / fps; return dt > 0 ? [(b[7] - a[7]) / dt, (b[8] - a[8]) / dt] : [0, 0]; };
  const ends = groups.map(g => ({ first: g[0], last: g[g.length - 1], out: speed(g.slice(-k)), into: speed(g.slice(0, k)) }));
  const cost = ends.map(a => ends.map(b => {
    const gap = (b.first[0] - a.last[0]) / fps;
    if (!(gap > 0 && gap <= maxGap)) return 1e6;
    const dx = b.first[7] - a.last[7], dy = b.first[8] - a.last[8];
    const d = (Math.hypot(dx - a.out[0] * gap, dy - a.out[1] * gap) + Math.hypot(dx - b.into[0] * gap, dy - b.into[1] * gap)) / 2;
    return d <= 0.5 + 0.4 * gap ? d : 1e6;
  }));
  const root = new Map(), rename = new Map();
  for (const [i, j] of assign(cost).filter(([i, j]) => cost[i][j] < 1e6).sort((a, b) => ends[a[1]].first[0] - ends[b[1]].first[0])) {
    root.set(j, root.get(i) ?? i);
    rename.set(ends[j].first[1], ends[root.get(j)].first[1]);
  }
  for (const r of rows) r[1] = rename.get(r[1]) ?? r[1];
}

/** Tracked rows of all frames -> cleaned rows with floor positions. The floor is given, or guessed from the boxes. */
export function locate(found, { fps, w, h, floor, live = false }) {
  const seen = new Map();
  for (const r of found) seen.set(r[1], (seen.get(r[1]) ?? 0) + 1);
  const rows = found.filter(r => live || seen.get(r[1]) >= 3).map(r => [...r.slice(0, 7), null, null]);   // shorter ones are mostly false
  const boxes = rows.map(r => r.slice(2)), line = heightLine(boxes, h), kind = floor ? "set" : line ? "guessed" : "flat";
  floor ??= line ? guessFloor(line, w, h) : flatFloor(boxes, w, h);
  feet(rows, line).forEach((y, i) => { const p = floor.toFloor((rows[i][2] + rows[i][4]) / 2, y); if (p) [rows[i][7], rows[i][8]] = p; });
  if (live) return { rows, floor, line, kind };       // while the video is still being read, numbers stay as they are
  stitch(rows, fps);
  const order = [...new Set(rows.map(r => r[1]))].sort((a, b) => a - b), number = new Map(order.map((id, i) => [id, i + 1]));
  for (const r of rows) r[1] = number.get(r[1]);
  return { rows, floor, line, kind };
}

export function inside(poly, x, y) {
  let on = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [a, b] = poly[i], [c, d] = poly[j];
    if ((b > y) !== (d > y) && x < (c - a) * (y - b) / (d - b) + a) on = !on;
  }
  return on;
}
export const areaOf = poly => Math.abs(poly.reduce((s, [x, y], i) => { const [a, b] = poly[(i + 1) % poly.length]; return s + x * b - a * y; }, 0)) / 2;

/** The network marks heads: move each block of its map down by one usual person height to reach the floor. */
export function onFloor({ people, rows, cols, step }, floor, line) {
  const out = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const v = people[r * cols + c];
    if (v <= 0.02) continue;
    let y = r * step + step / 2;
    if (line) y = (y + line[1]) / (1 - line[0]);
    const p = floor.toFloor(c * step + step / 2, y);
    if (p) out.push([...p, v]);
  }
  return out;
}

/** Counts people who cross the line a-b (floor meters). Someone must stay 0.4 m past it for half a second, so wobble counts nothing. */
export function crossings(rows, fps, a, b, margin = 0.4, hold = 0.5) {
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]), events = [];
  if (len < 0.1) return events;
  const dx = (b[0] - a[0]) / len, dy = (b[1] - a[1]) / len, side = new Map();
  for (const [n, id, , , , , , x, y] of rows) {
    if (x === null) continue;
    const t = n / fps, s = dx * (y - a[1]) - dy * (x - a[0]), old = side.get(id);
    if (Math.abs(s) < margin) { if (old) old.left = null; }
    else if (!old || old.s * s > 0) side.set(id, { s, x, y, left: null });
    else old.left ??= t;
    if (old && old.left !== null && t - old.left >= hold - 1e-6 && side.get(id) === old) {
      side.set(id, { s, x, y, left: null });
      const k = old.s / (old.s - s), along = (old.x + (x - old.x) * k - a[0]) * dx + (old.y + (y - old.y) * k - a[1]) * dy;
      if (along >= 0 && along <= len) events.push({ n, id, way: s > 0 ? "in" : "out" });
    }
  }
  return events;
}

/** Counts, estimates and warnings from located rows. Fast enough to redo while a line or area is being dragged.
 *  raw: { fps, count, dense: Map(frame -> density map) }. line and area are in picture pixels. */
export function analyze(raw, got, { line, area, limit, density = "auto" }) {
  const { fps, count } = raw, { rows, floor } = got;
  const frames = Array.from({ length: count }, () => ({ rows: [], inArea: 0, estimate: null, areaEstimate: null, over: false }));
  for (const r of rows) frames[r[0]].rows.push(r);
  const toFloor = p => floor.toFloor(...p), poly = area?.map(toFloor), ends = line?.map(toFloor);
  const ground = poly?.every(Boolean) ? poly : null, gate = ends?.every(Boolean) ? ends : null;
  const every = Math.max(1, Math.round(fps)), blocks = new Map();
  const sum = d => d.people.reduce((a, b) => a + b, 0);
  const tooMany = n => {                              // 60+ people and boxes miss over a quarter, judged over about 5 s so the count does not flip
    let total = 0, boxed = 0, seen = 0;
    for (let k = n - 2 * every; k <= n + 2 * every; k += every) {
      const d = raw.dense.get(k);
      if (d) { total += sum(d); boxed += frames[k].rows.length; seen++; }
    }
    return total >= 60 * seen && boxed < 0.75 * total;
  };
  let live = null, since = null, clear = null, fired = false;
  const alerts = [], tooFull = ground && limit > 0;
  frames.forEach((f, n) => {
    if (n % every === 0) {
      const d = raw.dense?.get(n);
      live = d && (density === "on" || tooMany(n)) ? { total: sum(d), spots: onFloor(d, floor, got.line) } : null;
      if (live) live.inArea = ground ? live.spots.reduce((s, [x, y, v]) => s + (inside(ground, x, y) ? v : 0), 0) : 0;
    }
    if (live) { f.estimate = live.total; f.areaEstimate = live.inArea; blocks.set(n, live.spots); }
    if (!ground) return;
    f.inArea = f.rows.filter(r => r[7] !== null && inside(ground, r[7], r[8])).length;
    const now = Math.max(f.inArea, f.areaEstimate ?? 0), t = n / fps;
    f.over = tooFull && now > limit;
    if (f.over) {                                     // must last 2 s; fires again only after 5 s clear
      if (since === null || t - clear > (fired ? 5 : 0.5)) { since = t; fired = false; }
      clear = t;
      if (!fired && t - since >= 2 - 1e-6) { fired = true; alerts.push({ n, people: now, estimate: f.areaEstimate !== null, m2: areaOf(ground) }); }
    }
  });
  return { ...got, frames, blocks, gate, ground, alerts, crossings: gate ? crossings(rows, fps, ...gate) : [], m2: ground ? areaOf(ground) : 0 };
}

/** People per square meter on the floor plan around frame n: boxes over the last seconds, or the density estimate. */
export function heat(result, raw, n, [x0, y0, x1, y1]) {
  const cols = Math.ceil((x1 - x0) / CELL), rows = Math.ceil((y1 - y0) / CELL), grid = new Float32Array(cols * rows);
  const put = (x, y, v) => { const c = Math.floor((x - x0) / CELL), r = Math.floor((y - y0) / CELL); if (c >= 0 && r >= 0 && c < cols && r < rows) grid[r * cols + c] += v; };
  const spots = result.blocks.get(n);
  if (spots) for (const [x, y, v] of spots) put(x, y, v);
  else {
    const from = Math.max(0, n - Math.round(2 * raw.fps)), share = 1 / (n - from + 1);
    for (let i = from; i <= n; i++) for (const r of result.frames[i].rows) if (r[7] !== null) put(r[7], r[8], share);
  }
  return { grid, cols, rows };
}

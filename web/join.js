// Joins the tracks of several cameras into people. The same steps and numbers as join.py, which explains them.
import { assign } from "./core.js";

const SPREAD = 0.25, ROOM = 30, AGAINST = -4, ARRIVE = 120, GAP = 20, FAST = 2.5, DRIFT = 0.6, ALIKE = 0.8, STEEP = 12;
const TAU = 2 * Math.PI, BINS = [8, 3, 3];

/** Colors of the upper and the lower body as two histograms. rgba: pixels of a w x h picture. Null if the box is too small. */
export function clothes(rgba, w, h, [x0, y0, x1, y1]) {
  const bw = x1 - x0, bh = y1 - y0, size = BINS[0] * BINS[1] * BINS[2], out = new Float64Array(2 * size);
  for (const [part, top, end] of [[0, 0.18, 0.48], [1, 0.52, 0.85]]) {
    const ax = Math.max(0, Math.round(x0 + 0.25 * bw)), bx = Math.min(w, Math.round(x0 + 0.75 * bw));
    const ay = Math.max(0, Math.round(y0 + top * bh)), by = Math.min(h, Math.round(y0 + end * bh));
    const n = (bx - ax) * (by - ay);
    if (bx <= ax || by <= ay || n < 12) return null;
    for (let y = ay; y < by; y++) for (let x = ax; x < bx; x++) {
      const k = 4 * (y * w + x), r = rgba[k], g = rgba[k + 1], b = rgba[k + 2];
      const top = Math.max(r, g, b), d = top - Math.min(r, g, b), s = top ? d / top * 255 : 0;
      let hue = !d ? 0 : top === r ? (g - b) / d : top === g ? 2 + (b - r) / d : 4 + (r - g) / d;
      if (hue < 0) hue += 6;
      const qs = Math.min(BINS[1] - 1, Math.floor(s * BINS[1] / 256)), qv = Math.min(BINS[2] - 1, Math.floor(top * BINS[2] / 256));
      const qh = qs ? Math.min(BINS[0] - 1, Math.floor(hue / 6 * BINS[0])) : 0;           // gray has no hue worth trusting
      out[part * size + (qh * BINS[1] + qs) * BINS[2] + qv] += 0.5 / n;
    }
  }
  return out;
}

/** One place per moment from all cameras. rows: [t, x, y, err]. Returns [{ t, x, y, err }], in order of time. */
function path(rows) {
  const at = new Map();
  for (const [t, x, y, err] of rows) {
    const w = 1 / err ** 2, p = at.get(t) ?? at.set(t, [0, 0, 0]).get(t);
    p[0] += w; p[1] += w * x; p[2] += w * y;
  }
  return [...at].sort((a, b) => a[0] - b[0]).map(([t, [w, x, y]]) => ({ t, x: x / w, y: y / w, err: 1 / Math.sqrt(w) }));
}

function together(a, b, step) {
  const there = new Map(b.map(p => [p.t, p]));
  let sum = 0;
  for (const p of a) {
    const q = there.get(p.t);
    if (!q) continue;
    const v = p.err ** 2 + q.err ** 2 + SPREAD ** 2, d2 = (p.x - q.x) ** 2 + (p.y - q.y) ** 2;
    sum += Math.max(AGAINST, Math.log(ROOM / (TAU * v)) - d2 / (2 * v));
  }
  return sum * step;
}

function heading(p, end) {
  const k = p.filter(q => end ? q.t >= p.at(-1).t - 1 : q.t <= p[0].t + 1), a = k[0], b = k.at(-1), span = b.t - a.t;
  return span > 0.3 ? [(b.x - a.x) / span, (b.y - a.y) / span] : [0, 0];
}

function across(a, b, lookA, lookB) {
  const p = a.at(-1), q = b[0], gap = q.t - p.t;
  if (!(gap > 0 && gap <= GAP) || Math.hypot(q.x - p.x, q.y - p.y) > FAST * gap + 1) return -Infinity;
  const keep = Math.min(gap, 2), u = heading(a, true), v = heading(b, false);
  const miss = (Math.hypot(p.x + u[0] * keep - q.x, p.y + u[1] * keep - q.y) + Math.hypot(q.x - v[0] * keep - p.x, q.y - v[1] * keep - p.y)) / 2;
  const s = p.err ** 2 + q.err ** 2 + SPREAD ** 2 + (DRIFT * gap) ** 2;
  let odds = Math.log(ARRIVE / (TAU * s)) - miss ** 2 / (2 * s);
  if (lookA && lookB) odds += STEEP * (lookA.reduce((n, x, i) => n + Math.sqrt(x * lookB[i]), 0) - ALIKE);
  return odds;
}

/** rows: [camera, track, t, x, y, err]. looks: Map of "camera track" -> histogram. Returns a person number for every row. */
export function join(rows, looks = new Map()) {
  if (!rows.length) return [];
  const groups = new Map();
  for (const r of rows) (groups.get(`${r[0]} ${r[1]}`) ?? groups.set(`${r[0]} ${r[1]}`, []).get(`${r[0]} ${r[1]}`)).push(r.slice(2));
  const keys = [...groups.keys()].sort((a, b) => { const [c, i] = a.split(" "), [d, j] = b.split(" "); return c - d || i - j; });
  const cam = keys.map(k => k.split(" ")[0]), seen = keys.map(k => groups.get(k)), n = keys.length;
  const times = [...new Set(rows.map(r => r[2]))].sort((a, b) => a - b);
  let step = times.length > 1 ? Infinity : 1;
  for (let i = 1; i < times.length; i++) step = Math.min(step, times[i] - times[i - 1]);

  // 1. overlapping views
  let paths = seen.map(path);
  const S = keys.map(() => new Float64Array(n).fill(-Infinity)), who = keys.map((_, i) => i);
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) {
    const a = paths[i], b = paths[j], both = Math.min(a.at(-1).t, b.at(-1).t) >= Math.max(a[0].t, b[0].t);
    S[i][j] = S[j][i] = !both ? 0 : cam[i] === cam[j] ? -Infinity : together(a, b, step);
  }
  for (;;) {
    let best = 0, i = -1, j = -1;
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) if (S[a][b] > best) { best = S[a][b]; i = a; j = b; }
    if (i < 0) break;
    for (let k = 0; k < n; k++) S[k][i] = S[i][k] += S[j][k];
    S[i][i] = -Infinity;
    for (let k = 0; k < n; k++) S[j][k] = S[k][j] = -Infinity;
    for (let k = 0; k < n; k++) if (who[k] === j) who[k] = i;
  }

  // 2. gaps
  for (;;) {
    const ids = [...new Set(who)].sort((a, b) => a - b), of = ids.map(p => keys.map((_, k) => k).filter(k => who[k] === p));
    paths = of.map(ks => path(ks.flatMap(k => seen[k])));
    const look = of.map(ks => {
      const has = ks.filter(k => looks.get(keys[k])), total = has.reduce((s, k) => s + seen[k].length, 0);
      return total ? Array.from(looks.get(keys[has[0]]), (_, b) => has.reduce((s, k) => s + seen[k].length * looks.get(keys[k])[b], 0) / total) : null;
    });
    const odds = paths.map((a, i) => paths.map((b, j) => across(a, b, look[i], look[j])));
    const pairs = assign(odds.map(r => r.map(x => -Math.max(x, 0)))).filter(([i, j]) => odds[i][j] > 0).sort((a, b) => paths[a[1]][0].t - paths[b[1]][0].t || a[0] - b[0]);
    if (!pairs.length) break;
    for (const [i, j] of pairs) {
      for (let k = 0; k < n; k++) if (who[k] === ids[j]) who[k] = ids[i];
      ids[j] = ids[i];
    }
  }

  const first = new Map();
  who.forEach((p, k) => { for (const r of seen[k]) first.set(p, Math.min(first.get(p) ?? Infinity, r[0])); });
  const name = new Map([...first].sort((a, b) => a[1] - b[1] || a[0] - b[0]).map(([p], k) => [p, k + 1]));
  const number = new Map(keys.map((k, i) => [k, name.get(who[i])]));
  return rows.map(r => number.get(`${r[0]} ${r[1]}`));
}

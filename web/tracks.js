// Reading the paths that export.py wrote. Times are counted in moments, ten to the second, and may lie between two.

const between = (list, width, k) => {
  const n = list.length / width - 1;
  if (k < 0 || k > n) return null;
  const a = Math.floor(k), b = Math.min(a + 1, n), f = k - a;
  return Array.from({ length: width }, (_, i) => list[a * width + i] * (1 - f) + list[b * width + i] * f);
};
export const at = (person, k) => between(person.at, 2, k - person.start);       // spot on the plan, or null
export const boxAt = (spell, k) => between(spell.box, 4, k - spell.start);      // x, y, width, height in the camera, or null

// A hand-over: a camera picks the person up that had not seen them for a second, after another camera had them.
// The same rule as in score.py.
export function handovers(person, rate) {
  const last = new Map(), out = [];
  for (const s of [...person.seen].sort((a, b) => a.start - b.start)) {
    const others = [...last].filter(([c]) => c !== s.cam).sort((a, b) => Math.min(b[1], s.start) - Math.min(a[1], s.start));
    const mine = last.get(s.cam) ?? -Infinity;
    if (others.length && s.start - mine > rate && Math.min(others[0][1], s.start) >= mine) out.push({ k: s.start, from: others[0][0], to: s.cam });
    last.set(s.cam, Math.max(mine, s.start + s.box.length / 4 - 1));
  }
  return out;
}

// Everyone who crosses the line from a to b, in order: {k, i, way}. way is 1 when they go to the line's right-hand side, seen from a.
// A person has to get `clear` past the line before it counts, so someone standing on it is not counted again and again.
export function crossings(people, [a, b], clear = 6) {
  const dx = b[0] - a[0], dy = b[1] - a[1], length = Math.hypot(dx, dy), out = [];
  if (length < 1) return out;
  people.forEach((p, i) => {
    let from = null;                                     // the last spot that was clearly on one side
    for (let j = 0; j * 2 < p.at.length; j++) {
      const x = p.at[2 * j], y = p.at[2 * j + 1], off = (dx * (y - a[1]) - dy * (x - a[0])) / length;
      if (Math.abs(off) < clear) continue;
      if (from && from.off * off < 0) {
        const f = from.off / (from.off - off), px = from.x + (x - from.x) * f, py = from.y + (y - from.y) * f;
        const along = ((px - a[0]) * dx + (py - a[1]) * dy) / length;
        if (along >= 0 && along <= length) out.push({ k: p.start + Math.round(from.j + (j - from.j) * f), i, way: off > 0 ? 1 : -1 });
      }
      from = { x, y, off, j };
    }
  });
  return out.sort((q, r) => q.k - r.k);
}

// How many seconds people spent in each square of the plan, `size` plan pixels wide.
export function dwell(people, [w, h], size, rate) {
  const cols = Math.ceil(w / size), rows = Math.ceil(h / size), time = new Float32Array(cols * rows);
  for (const p of people) for (let j = 0; j < p.at.length; j += 2) {
    const x = Math.floor(p.at[j] / size), y = Math.floor(p.at[j + 1] / size);
    if (x >= 0 && y >= 0 && x < cols && y < rows) time[y * cols + x] += 1 / rate;
  }
  return { cols, rows, time };
}

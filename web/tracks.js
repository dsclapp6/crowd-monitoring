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

// Whom to show first: the person who changes cameras most, a few seconds before that begins.
export function most(scene) {
  let best = { i: 0, from: 0, score: -1 };
  scene.people.forEach((p, i) => {
    const h = handovers(p, scene.rate), score = new Set(p.seen.map((s) => s.cam)).size * 3 + h.length;
    if (h.length && score > best.score) best = { i, from: Math.max(0, Math.max(p.start, h[0].k - 4 * scene.rate) / scene.rate), score };
  });
  return best;
}

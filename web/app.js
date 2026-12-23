import { makePlayer } from "./player.js";
import { at, boxAt, crossings, dwell, handovers } from "./tracks.js";

const $ = (s) => document.querySelector(s);
const canvas = $("#over"), g = canvas.getContext("2d"), video = $("#video"), lanes = $("#lanes");
const COLORS = ["#ffb000", "#3ec1ff", "#ff6f91", "#6fe06a", "#c79bff", "#ff8a3d", "#36e0c2", "#f7e04b", "#ff7be0", "#8fb4ff", "#d3f26b", "#ffa9a0"];
const FIRST = 8;          // shown first: this person walks the farthest and crosses five cameras
let mode = "person", line = [[1340, 415], [1450, 415]], passed = [], drag = null, heat, spot;   // spots are in plan pixels
let scene, plan, chosen, hand = [], boxes, hits = [], small = false;

const color = (i) => COLORS[i % COLORS.length];

/* Where every picture goes: four cameras along the top, two on the right and the plan in the corner they leave.
   On a phone the plan comes first and the cameras follow in pairs. */
function layout() {
  const { width: w, height: h } = canvas.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2), s = 4;
  if (!w) return;
  canvas.width = Math.round(w * d), canvas.height = Math.round(h * d);
  g.setTransform(d, 0, 0, d, 0, 0);
  small = w < 600;
  if (small) {
    const cw = (w - s) / 2, ch = (cw * 9) / 16, top = h - 3 * ch - 2 * s;
    boxes = { plan: [0, 0, w, top - s], cams: [0, 1, 2, 3, 4, 5].map((i) => [(i % 2) * (cw + s), top + (i >> 1) * (ch + s), cw, ch]) };
  } else {
    const cw = (w - 3 * s) / 4, ch = (cw * 9) / 16, x = 3 * (cw + s);
    boxes = { plan: [0, ch + s, x - s, h - ch - s], cams: [0, 1, 2, 3, 4, 5].map((i) => (i < 4 ? [i * (cw + s), 0, cw, ch] : [x, (i - 3) * (ch + s), cw, ch])) };
  }
}

function tag(text, x, y, fill, big) {
  g.font = `700 ${big ? 14 : 11}px Mona, sans-serif`;
  const w = g.measureText(text).width + 8, h = big ? 19 : 15;
  g.fillStyle = fill;
  g.fillRect(x, y - h, w, h);
  g.fillStyle = "#111314";
  g.fillText(text, x + 4, y - (big ? 5 : 4));
}

function inside([x, y, w, h], paint) {
  g.save();
  g.beginPath();
  g.rect(x, y, w, h);
  g.clip();
  g.translate(x, y);
  paint(w, h);
  g.restore();
}

function draw(t) {
  const me = mode === "person" ? chosen : -1;           // nobody is singled out in the other two modes
  if (!scene || !boxes) return;
  const k = Math.min(t, scene.seconds) * scene.rate, now = [];
  hits = [];
  g.clearRect(0, 0, canvas.width, canvas.height);
  scene.people.forEach((p, i) => p.seen.forEach((s) => { const b = boxAt(s, k); if (b) now.push({ i, cam: s.cam, b }); }));
  now.sort((a, b) => (a.i === me) - (b.i === me) || a.b[1] + a.b[3] - b.b[1] - b.b[3]);
  const fresh = me < 0 ? [] : hand.filter((h) => k >= h.k && k < h.k + 1.8 * scene.rate);      // hand-overs of the last moments
  const has = new Set(now.filter((n) => n.i === me).map((n) => n.cam));

  scene.cams.forEach((c, n) => inside(boxes.cams[n], (w, h) => {
    const z = w / 640, [X, Y] = boxes.cams[n], come = fresh.find((q) => q.to === n);
    g.drawImage(video, (n % 3) * 640, n > 2 ? 360 : 0, 640, 360, 0, 0, w, h);
    for (const { i, b } of now.filter((q) => q.cam === n)) {
      const mine = i === me, r = b.map((v) => v * z);
      g.strokeStyle = color(i);
      g.globalAlpha = mine ? 1 : 0.55;
      g.lineWidth = mine ? 4 : 1.5;
      g.strokeRect(...r);
      tag(i + 1, Math.min(Math.max(r[0] - (mine ? 2 : 0.75), 0), w - 24), Math.max(r[1], mine ? 19 : 15), color(i), mine);
      g.globalAlpha = 1;
      hits.push({ i, x: X + r[0], y: Y + r[1], w: r[2], h: r[3], size: r[2] * r[3] });
    }
    if (has.has(n)) { g.strokeStyle = color(me); g.lineWidth = come ? 14 : 6; g.strokeRect(0, 0, w, h); }
    g.font = "600 12px Mona, sans-serif";
    const name = `Camera ${c.name}` + (come ? `, taking over from ${scene.cams[come.from].name}` : ""), at = h - 7;
    g.fillStyle = come ? color(me) : "rgba(17,19,20,.75)";
    g.fillRect(3, h - 21, g.measureText(name).width + 10, 18);
    g.fillStyle = come ? "#111314" : "#fff";
    g.fillText(name, 8, at);
  }));

  inside(boxes.plan, (w, h) => {
    const [pw, ph] = scene.plan, z = Math.min(w / pw, h / ph), ox = (w - pw * z) / 2, oy = (h - ph * z) / 2, [X, Y] = boxes.plan;
    const pt = (q) => [ox + q[0] * z, oy + q[1] * z];
    g.drawImage(plan, ox, oy, pw * z, ph * z);
    scene.cams.forEach((c, n) => {
      g.beginPath();
      c.view.forEach((q, j) => g[j ? "lineTo" : "moveTo"](...pt(q)));
      g.closePath();
      g.fillStyle = has.has(n) ? color(me) : "#fff";
      g.globalAlpha = has.has(n) ? 0.24 : 0.13;
      g.fill();
      g.globalAlpha = has.has(n) ? 1 : 0.35;
      g.strokeStyle = g.fillStyle;
      g.lineWidth = 1;
      g.stroke();
      g.globalAlpha = 1;
    });
    planAt = { x: X + ox, y: Y + oy, z };
    if (mode === "busy") { g.imageSmoothingEnabled = true; g.drawImage(heat, ox, oy, heat.width * heat.size * z, heat.height * heat.size * z); }
    const p = mode === "person" && scene.people[me];
    if (p) {                                             // the whole path faint, what has been walked so far solid
      for (const [upto, a] of [[Infinity, 0.35], [k, 1]]) {
        g.beginPath();
        for (let j = 0; j * 2 < p.at.length && p.start + j <= upto; j++) g[j ? "lineTo" : "moveTo"](...pt([p.at[2 * j], p.at[2 * j + 1]]));
        g.strokeStyle = color(me);
        g.globalAlpha = a;
        g.lineWidth = small ? 2 : 3;
        g.lineJoin = "round";
        g.stroke();
      }
      g.globalAlpha = 1;
    }
    scene.cams.forEach((c, n) => {
      const [x, y] = pt(c.view[0]);
      g.fillStyle = has.has(n) ? color(me) : "#fff";
      g.fillRect(x - 8, y - 8, 16, 16);
      g.fillStyle = "#111314";
      g.font = "700 12px Mona, sans-serif";
      g.textAlign = "center";
      g.fillText(c.name, x, y + 4);
      g.textAlign = "left";
    });
    const order = scene.people.map((_, i) => i).filter((i) => i !== me).concat(me);
    for (const i of order) {
      const q = scene.people[i], spot = q && at(q, k);
      if (!spot) continue;
      g.globalAlpha = mode === "busy" ? 0.3 : 1;
      const [x, y] = pt(spot), mine = i === me, r = mine ? 11 : small ? 5 : 8, lost = q.unseen.some(([a, b]) => k >= a && k < b);
      g.beginPath();
      g.arc(x, y, r, 0, 7);
      g.fillStyle = lost ? "#111314" : color(i);
      g.fill();
      g.strokeStyle = lost ? color(i) : mine ? "#fff" : "#111314";
      g.lineWidth = mine ? 2.5 : 1.5;
      g.stroke();
      if (mine || !small) {
        g.font = `700 ${mine ? 12 : 9}px Mona, sans-serif`;
        g.textAlign = "center";
        g.fillStyle = lost ? color(i) : "#111314";
        g.fillText(i + 1, x, y + (mine ? 4 : 3));
        g.textAlign = "left";
      }
      g.globalAlpha = 1;
      hits.push({ i, x: X + x - 14, y: Y + y - 14, w: 28, h: 28, size: (mine ? 1 : 0) + 1 });
    }
  });
  if (mode === "count") drawLine(k);
  tell(k, [...has]);
}

let planAt;
/* The counting line: people cross it one way or the other, and the arrows say which way is which. */
function drawLine(k) {
  const pt = (q) => [planAt.x + q[0] * planAt.z, planAt.y + q[1] * planAt.z], [a, b] = line.map(pt), long = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  const nx = -(b[1] - a[1]) / long, ny = (b[0] - a[0]) / long, mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
  const flash = passed.some((c) => k >= c.k && k < c.k + 0.6 * scene.rate);
  g.lineCap = "round";
  for (const [w, c] of [[flash ? 13 : 8, "#0b0c0d"], [flash ? 9 : 4, "#fff"]]) { g.lineWidth = w; g.strokeStyle = c; g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke(); }
  g.lineCap = "butt";
  for (const q of [a, b]) { g.beginPath(); g.arc(...q, 7, 0, 7); g.fillStyle = "#fff"; g.fill(); g.lineWidth = 2; g.strokeStyle = "#0b0c0d"; g.stroke(); }
  for (const way of [1, -1]) {
    const n = passed.filter((c) => c.way === way && c.k <= k).length, x = mx + nx * way * 26, y = my + ny * way * 26;
    g.font = "700 15px Mona, sans-serif"; g.textAlign = "center";
    const w = Math.max(24, g.measureText(n).width + 12);
    g.fillStyle = way > 0 ? "#45cfc2" : "#ffb000"; g.fillRect(x - w / 2, y - 12, w, 24);
    g.fillStyle = "#0b0c0d"; g.fillText(n, x, y + 5.5); g.textAlign = "left";
  }
}

/* The heat picture: seconds spent in each half-meter square, whole recording. */
function makeHeat() {
  const size = scene.meter / 2, d = dwell(scene.people, scene.plan, size, scene.rate), c = document.createElement("canvas"), x = c.getContext("2d");
  c.width = d.cols; c.height = d.rows; c.size = size;
  let soft = d.time;                                     // evened out over neighboring squares for the picture only
  for (let pass = 0; pass < 3; pass++) soft = soft.map((_, i) => [0, 0, 0, 0, -1, -1, 1, 1, -d.cols, -d.cols, d.cols, d.cols, -d.cols - 1, 1 - d.cols, d.cols - 1, d.cols + 1].reduce((m, q) => m + (soft[i + q] ?? 0) / 16, 0));
  const top = [...soft].sort((a, b) => b - a)[12], img = x.createImageData(d.cols, d.rows);
  soft.forEach((t, i) => { const f = Math.min(1, t / top) ** 0.7; img.data.set(f < 0.5 ? [70 + 370 * f, 40 + 60 * f, 130 - 60 * f, 440 * f] : [255, 70 + 340 * (f - 0.5), 100 - 40 * f, 225], i * 4); });
  x.putImageData(img, 0, 0);
  heat = c; heat.d = d;
}

let said;
function tell(k, cams) {
  if (mode === "count") {
    const past = passed.filter((c) => c.k <= k).length, say = `${past} of ${passed.length} crossings so far.`;
    if (say !== said) $("#where").textContent = said = say;
    $("#head").style.transform = `translateX(${(k / scene.rate / scene.seconds) * 100}%)`;
    return;
  }
  if (mode === "busy") {
    const x = spot && Math.floor(spot[0] / heat.size), y = spot && Math.floor(spot[1] / heat.size), t = spot ? heat.d.time[y * heat.d.cols + x] ?? 0 : null;
    const say = t == null ? "Point at the plan to read a spot." : `This half-meter square: ${t.toFixed(1)} seconds of people in it.`;
    if (say !== said) $("#where").textContent = said = say;
    $("#head").style.transform = `translateX(${(k / scene.rate / scene.seconds) * 100}%)`;
    return;
  }
  $("#head").style.transform = `translateX(${(k / scene.rate / scene.seconds) * 100}%)`;
  const p = scene.people[chosen], end = p.start + p.at.length / 2 - 1, names = cams.sort().map((c) => scene.cams[c].name);
  const say = names.length > 1 ? `In view of cameras ${names.slice(0, -1).join(", ")} and ${names.at(-1)}.` : names.length ? `In view of camera ${names[0]}.`
    : k < p.start ? "Has not come into view yet." : k > end ? "Has left the cameras' view." : "Hidden from every camera. The hollow dot is an estimate.";
  if (say !== said) $("#where").textContent = said = say;
}

function setMode(m) {
  mode = m; said = null;
  document.querySelectorAll("#modes button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.mode === m));
  for (const id of ["#before", "#after"]) $(id).hidden = m !== "person";
  $("#next").hidden = m === "busy";
  $("#next").textContent = m === "count" ? "Next crossing" : "Next hand-over";
  $(".who h2 i").hidden = m !== "person";
  if (m === "person") return select(chosen);
  if (m === "busy") { $("#person").textContent = "Where people spent their time"; $("#count").textContent = "All 90 seconds added up."; }
  else count();
  marks();
}
function count() {
  passed = crossings(scene.people, line, scene.meter * 0.3);
  $("#person").textContent = "Counting line";
  $("#count").textContent = "Drag on the plan to draw your own.";
  $("#next").disabled = !passed.length;
  said = null; marks();
}
/* In these two modes the lanes under the plan show every camera's busiest moments, or each crossing. */
function marks() {
  const n = scene.seconds * scene.rate, L = scene.cams.length;
  const inside = mode === "count" ? passed.map((c) => `<path class="cross ${c.way > 0 ? "" : "back"}" d="M${c.k} 0V${L}"/>`).join("")
    : scene.cams.map((_, cam) => { const load = new Float32Array(n + 1); scene.people.forEach((p) => p.seen.forEach((s) => { if (s.cam === cam) for (let j = 0; j < s.box.length / 4; j++) if (s.start + j <= n) load[s.start + j]++; }));
      return Array.from({ length: Math.ceil(n / 5) }, (_, j) => `<rect x="${j * 5}" y="${cam + 0.1}" width="5" height=".8" class="load" fill-opacity="${Math.min(1, load[j * 5] / 12).toFixed(2)}"/>`).join(""); }).join("");
  lanes.innerHTML = scene.cams.map((c) => `<div><span>Camera ${c.name}</span></div>`).join("") + `<svg viewBox="0 0 ${n} ${L}" preserveAspectRatio="none" aria-hidden="true">${inside}</svg><b id="head"></b>`;
}

function select(i) {
  if (mode !== "person") { mode = "person"; chosen = i; return setMode("person"); }
  chosen = i;
  const p = scene.people[i];
  hand = handovers(p, scene.rate);
  const n = scene.seconds * scene.rate, count = new Set(p.seen.map((s) => s.cam)).size;
  document.documentElement.style.setProperty("--person", color(i));
  $("#person").textContent = `Person ${i + 1}`;
  $("#count").textContent = `Seen by ${count} camera${count === 1 ? "" : "s"}, with ${hand.length} hand-over${hand.length === 1 ? "" : "s"} between them.`;
  $("#next").disabled = !hand.length;
  const L = scene.cams.length;
  lanes.innerHTML = scene.cams.map((c) => `<div><span>Camera ${c.name}</span></div>`).join("") +
    `<svg viewBox="0 0 ${n} ${L}" preserveAspectRatio="none" aria-hidden="true">${p.seen.map((s) => `<rect x="${s.start}" y="${s.cam + 0.2}" width="${s.box.length / 4}" height=".6"/>`).join("")}${hand.map((h) => `<path class="hand" d="M${h.k} ${h.from + 0.5}V${h.to + 0.5}"/>`).join("")}</svg><b id="head"></b>`;
}

const player = makePlayer({ video, controls: $("#controls"), draw });

(async () => {
  try {
    const picture = new Image();
    picture.src = "clips/hospital.jpg";
    const [data] = await Promise.all([fetch("clips/hospital.json").then((r) => { if (!r.ok) throw Error(r.status); return r.json(); }), picture.decode()]);
    await player.load("clips/hospital.mp4", { fps: data.fps, play: false });
    scene = data;
    plan = picture;
    makeHeat();
    select(FIRST - 1);
    player.seek(Math.max(0, hand[0].k / data.rate - 2.5));
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) video.play().catch(() => {});
    $("#wait").hidden = true;
  } catch {
    $("#wait").textContent = "The scene did not load. Check your connection and load the page again.";
  }
})();

const under = (e) => {
  const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, give = e.pointerType === "touch" ? 8 : 2;
  return hits.filter((h) => x > h.x - give && x < h.x + h.w + give && y > h.y - give && y < h.y + h.h + give)
    .sort((a, b) => a.size - b.size || Math.hypot(a.x + a.w / 2 - x, a.y + a.h / 2 - y) - Math.hypot(b.x + b.w / 2 - x, b.y + b.h / 2 - y))[0];
};
const onPlan = (e) => {
  if (!planAt) return null;
  const r = canvas.getBoundingClientRect(), q = [(e.clientX - r.left - planAt.x) / planAt.z, (e.clientY - r.top - planAt.y) / planAt.z];
  return q[0] >= 0 && q[1] >= 0 && q[0] <= scene.plan[0] && q[1] <= scene.plan[1] ? q : null;
};
canvas.onclick = (e) => { if (mode === "person" || !onPlan(e)) { const h = under(e); if (h) select(h.i); } };
canvas.onpointerdown = (e) => {
  const q = mode === "count" && onPlan(e);
  if (!q) return;
  const near = line.findIndex((end) => Math.hypot(end[0] - q[0], end[1] - q[1]) * planAt.z < 16);   // take hold of an end, or start a new line
  drag = near >= 0 ? { end: near, was: line } : { end: 1, was: line };
  if (near < 0) line = [q, q];
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = (e) => {
  const q = onPlan(e);
  if (drag) { if (q) { line = line.map((end, i) => (i === drag.end ? q : end)); count(); } return; }
  spot = mode === "busy" ? q : null;
  canvas.style.cursor = q && mode !== "person" ? "crosshair" : under(e) ? "pointer" : "default";
};
canvas.onpointerup = canvas.onpointercancel = () => {
  if (drag && Math.hypot(line[1][0] - line[0][0], line[1][1] - line[0][1]) < scene.meter / 2) line = drag.was;   // a tap keeps the old line
  if (drag) count();
  drag = null;
};
canvas.onpointerleave = () => { spot = null; };
$("#modes").onclick = (e) => { const b = e.target.closest("button"); if (b && scene) setMode(b.dataset.mode); };

// Previous and next go through the people on the plan at this moment, so the choice is always someone to be seen.
const turn = (d) => {
  if (!scene) return;
  const k = player.time * scene.rate, here = scene.people.map((_, i) => i).filter((i) => i === chosen || at(scene.people[i], k));
  select(here[(here.indexOf(chosen) + d + here.length) % here.length]);
};
$("#before").onclick = () => turn(-1);
$("#after").onclick = () => turn(1);
$("#next").onclick = () => {
  if (mode === "count") {
    const t = (player.time + 1.1) * scene.rate, c = passed.find((q) => q.k > t) ?? passed[0];
    player.seek(Math.max(0, c.k / scene.rate - 1));
    return video.play().catch(() => {});
  }
  const t = player.time + 2.1;
  const h = hand.find((q) => q.k / scene.rate > t) ?? hand[0];
  player.seek(Math.max(0, h.k / scene.rate - 2));
  video.play().catch(() => {});
};
lanes.onpointerdown = (e) => {
  if (!scene) return;
  const go = (q) => { const left = lanes.querySelector("svg").getBoundingClientRect(); player.seek((Math.min(Math.max(q.clientX - left.left, 0), left.width) / left.width) * scene.seconds); };
  go(e);
  lanes.setPointerCapture(e.pointerId);
  lanes.onpointermove = go;
  lanes.onpointerup = lanes.onpointercancel = () => { lanes.onpointermove = null; };
};

new ResizeObserver(layout).observe(canvas);
document.fonts.load("700 12px Mona");

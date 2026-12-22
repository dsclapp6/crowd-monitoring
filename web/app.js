import { makePlayer } from "./player.js";
import { at, boxAt, handovers, most } from "./tracks.js";

const $ = (s) => document.querySelector(s);
const canvas = $("#over"), g = canvas.getContext("2d"), video = $("#video"), lanes = $("#lanes");
const COLORS = ["#ffb000", "#3ec1ff", "#ff6f91", "#6fe06a", "#c79bff", "#ff8a3d", "#36e0c2", "#f7e04b", "#ff7be0", "#8fb4ff", "#d3f26b", "#ffa9a0"];
const SCENES = [
  { id: "hospital", name: "Hospital lobby, simulated", note: "The hospital and the people in it are a computer simulation made by NVIDIA, so the true position of everyone is known and the result can be measured." },
  { id: "warehouse", name: "Warehouse, real people", note: "Real people in a real building, recorded by NVIDIA. Faces are blurred. No true positions were published with it, so this result is not measured." },
];
let scene, plan, me, boxes, hits = [], small = false;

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
  g.font = `700 ${big ? 14 : 11}px Schibsted, sans-serif`;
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
  if (!scene || !boxes) return;
  const k = Math.min(t, scene.seconds) * scene.rate, now = [];
  hits = [];
  g.clearRect(0, 0, canvas.width, canvas.height);
  scene.people.forEach((p, i) => p.seen.forEach((s) => { const b = boxAt(s, k); if (b) now.push({ i, cam: s.cam, b }); }));
  now.sort((a, b) => (a.i === me) - (b.i === me) || a.b[1] + a.b[3] - b.b[1] - b.b[3]);
  const has = new Set(now.filter((n) => n.i === me).map((n) => n.cam));

  scene.cams.forEach((c, n) => inside(boxes.cams[n], (w, h) => {
    const z = w / 640, [X, Y] = boxes.cams[n];
    g.drawImage(video, (n % 3) * 640, n > 2 ? 360 : 0, 640, 360, 0, 0, w, h);
    for (const { i, b } of now.filter((q) => q.cam === n)) {
      const mine = i === me, r = b.map((v) => v * z);
      g.strokeStyle = color(i);
      g.globalAlpha = mine ? 1 : 0.75;
      g.lineWidth = mine ? 4 : 1.5;
      g.strokeRect(...r);
      tag(i + 1, Math.min(Math.max(r[0] - (mine ? 2 : 0.75), 0), w - 24), Math.max(r[1], mine ? 19 : 15), color(i), mine);
      g.globalAlpha = 1;
      hits.push({ i, x: X + r[0], y: Y + r[1], w: r[2], h: r[3], size: r[2] * r[3] });
    }
    if (has.has(n)) { g.strokeStyle = color(me); g.lineWidth = 6; g.strokeRect(0, 0, w, h); }
    g.font = "600 12px Schibsted, sans-serif";
    const name = `Camera ${c.name}`, at = h - 7;
    g.fillStyle = "rgba(17,19,20,.75)";
    g.fillRect(3, h - 21, g.measureText(name).width + 10, 18);
    g.fillStyle = "#fff";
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
      g.globalAlpha = has.has(n) ? 0.34 : 0.13;
      g.fill();
      g.globalAlpha = has.has(n) ? 1 : 0.35;
      g.strokeStyle = g.fillStyle;
      g.lineWidth = 1;
      g.stroke();
      g.globalAlpha = 1;
    });
    const p = scene.people[me];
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
      g.font = "700 12px Schibsted, sans-serif";
      g.textAlign = "center";
      g.fillText(c.name, x, y + 4);
      g.textAlign = "left";
    });
    const order = scene.people.map((_, i) => i).filter((i) => i !== me).concat(me);
    for (const i of order) {
      const q = scene.people[i], spot = q && at(q, k);
      if (!spot) continue;
      const [x, y] = pt(spot), mine = i === me, r = mine ? 11 : small ? 5 : 8, lost = q.unseen.some(([a, b]) => k >= a && k < b);
      g.beginPath();
      g.arc(x, y, r, 0, 7);
      g.fillStyle = lost ? "#111314" : color(i);
      g.fill();
      g.strokeStyle = lost ? color(i) : mine ? "#fff" : "#111314";
      g.lineWidth = mine ? 2.5 : 1.5;
      g.stroke();
      if (mine || !small) {
        g.font = `700 ${mine ? 12 : 9}px Schibsted, sans-serif`;
        g.textAlign = "center";
        g.fillStyle = lost ? color(i) : "#111314";
        g.fillText(i + 1, x, y + (mine ? 4 : 3));
        g.textAlign = "left";
      }
      hits.push({ i, x: X + x - 14, y: Y + y - 14, w: 28, h: 28, size: (mine ? 1 : 0) + 1 });
    }
  });
  tell(k, [...has]);
}

let said;
function tell(k, cams) {
  $("#head").style.transform = `translateX(${(k / scene.rate / scene.seconds) * 100}%)`;
  const p = scene.people[me], end = p.start + p.at.length / 2 - 1, names = cams.sort().map((c) => scene.cams[c].name);
  const say = names.length > 1 ? `In view of cameras ${names.slice(0, -1).join(", ")} and ${names.at(-1)}.` : names.length ? `In view of camera ${names[0]}.`
    : k < p.start ? "Has not come into view yet." : k > end ? "Has left the cameras' view." : "Hidden from every camera. The hollow dot is an estimate.";
  if (say !== said) $("#where").textContent = said = say;
}

function select(i) {
  me = i;
  const p = scene.people[i], n = scene.seconds * scene.rate, hand = handovers(p, scene.rate), count = new Set(p.seen.map((s) => s.cam)).size;
  document.documentElement.style.setProperty("--person", color(i));
  $("#person").textContent = `Person ${i + 1}`;
  $("#count").textContent = `Seen by ${count} camera${count === 1 ? "" : "s"}, with ${hand.length} hand-over${hand.length === 1 ? "" : "s"} between them.`;
  $("#next").disabled = !hand.length;
  const L = scene.cams.length;
  lanes.innerHTML = scene.cams.map((c) => `<div><span>Camera ${c.name}</span></div>`).join("") +
    `<svg viewBox="0 0 ${n} ${L}" preserveAspectRatio="none" aria-hidden="true">${p.seen.map((s) => `<rect x="${s.start}" y="${s.cam + 0.2}" width="${s.box.length / 4}" height=".6"/>`).join("")}${hand.map((h) => `<path class="hand" d="M${h.k} ${h.from + 0.5}V${h.to + 0.5}"/>`).join("")}</svg><b id="head"></b>`;
}

const player = makePlayer({ video, controls: $("#controls"), draw });

async function open(id) {
  const s = SCENES.find((q) => q.id === id);
  document.querySelectorAll("#clips button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === id));
  $("#wait").hidden = false;
  $("#wait").textContent = "Loading";
  try {
    const picture = new Image();
    picture.src = `clips/${id}.jpg`;
    const [data] = await Promise.all([fetch(`clips/${id}.json`).then((r) => { if (!r.ok) throw Error(r.status); return r.json(); }), picture.decode()]);
    scene = undefined;
    if (!(await player.load(`clips/${id}.mp4`, { fps: data.fps, play: false }))) return;
    scene = data;
    plan = picture;
    const best = most(data);
    select(best.i);
    player.seek(best.from);
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) video.play().catch(() => {});
    $("#note").textContent = s.note;
    $("#wait").hidden = true;
  } catch {
    $("#wait").textContent = "This scene did not load. Check your connection and pick it again.";
  }
}

$("#clips").innerHTML = SCENES.map((s) => `<li><button type="button" data-id="${s.id}" aria-pressed="false"><img src="clips/${s.id}-thumb.jpg" alt="" width="76" height="43">${s.name}</button></li>`).join("");
$("#clips").onclick = (e) => { const b = e.target.closest("button"); if (b) open(b.dataset.id); };

const under = (e) => {
  const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, give = e.pointerType === "touch" ? 8 : 2;
  return hits.filter((h) => x > h.x - give && x < h.x + h.w + give && y > h.y - give && y < h.y + h.h + give)
    .sort((a, b) => a.size - b.size || Math.hypot(a.x + a.w / 2 - x, a.y + a.h / 2 - y) - Math.hypot(b.x + b.w / 2 - x, b.y + b.h / 2 - y))[0];
};
canvas.onclick = (e) => { const h = under(e); if (h) select(h.i); };
canvas.onpointermove = (e) => { canvas.style.cursor = under(e) ? "pointer" : "default"; };

// Previous and next go through the people on the plan at this moment, so the choice is always someone to be seen.
const turn = (d) => {
  if (!scene) return;
  const k = player.time * scene.rate, here = scene.people.map((_, i) => i).filter((i) => i === me || at(scene.people[i], k));
  select(here[(here.indexOf(me) + d + here.length) % here.length]);
};
$("#before").onclick = () => turn(-1);
$("#after").onclick = () => turn(1);
$("#next").onclick = () => {
  const hand = handovers(scene.people[me], scene.rate), t = player.time + 2.1;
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
document.fonts.load("700 12px Schibsted");
open(SCENES[0].id);

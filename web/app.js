// The page: reads the video frame by frame, shows the result, and lets the visitor move the line, the area and the floor.
import { Floor, Tracker, analyze, heat, homography, locate, tiles } from "./core.js";

const $ = id => document.getElementById(id);
const FILES = { "ort/webgpu.wasm.gz": 7101248, "ort/cpu.wasm.gz": 3792479, "models/people.onnx": 21397202, "models/density.onnx": 6758943 };
// Chosen on two labeled videos, see the README. tall: how many pixels high the network should see a typical person.
const SURE = 0.5, TALL = 120, FAST = { fps: 25 / 3, tiles: 12 }, SLOW = { fps: 5, tiles: 4 };
const INK = "#1a1c22", ACCENT = "#7440cf";

const video = $("video"), scene = $("scene"), plan = $("plan"), curve = $("curve");
const pic = document.createElement("canvas");        // the frame being shown while the video is not playing
let src = null, raw = null, place = null, result = null, floorMap = null, at = 0, playing = false, job = null, busy = false;
let line = [], area = [], ground = [], trails = new Map(), plot = null, peakHeat = 0.15, settle = 0;

// ---------- reading a video ----------

const wait = ms => new Promise(ok => setTimeout(ok, ms));
const once = (el, name, ms = 10000) => new Promise((ok, no) => {
  const stop = () => { clearTimeout(timer); el.removeEventListener(name, good); el.removeEventListener("error", bad); };
  const good = () => { stop(); ok(); }, bad = () => { stop(); no(new Error("unreadable")); }, timer = setTimeout(bad, ms);
  el.addEventListener(name, good); el.addEventListener("error", bad);
});

/** A clip from this site, fetched whole: jumping around in it needs a server that sends parts of files, and not all do. */
const whole = async url => url.startsWith("blob:") ? url : URL.createObjectURL(await (await fetch(url)).blob());

/** Wait for the first picture. The short play is for iPhones, which may not decode anything until asked to play. */
function ready() {
  video.preload = "auto";
  video.load();
  return Promise.all([once(video, "loadeddata", 30000), video.play().then(() => video.pause(), () => {})]);
}

async function open(url, name) {
  halt();
  video.src = url;
  await ready();
  if (!isFinite(video.duration)) {                   // some recorders leave the length out; looking for the end reveals it
    video.currentTime = 1e7;
    await once(video, "seeked").catch(() => {});
  }
  if (!video.videoWidth) throw new Error("unreadable");
  return { url, name, w: video.videoWidth, h: video.videoHeight, start: 0, duration: isFinite(video.duration) ? video.duration : video.currentTime };
}

/** The picture at a moment of the video, at most 1920 pixels on the long side. */
async function grab(t) {
  t = Math.min(t, Math.max(0, video.duration - 0.01));
  if (Math.abs(video.currentTime - t) > 1e-4 || video.readyState < 2) {
    const shown = "requestVideoFrameCallback" in video ? new Promise(ok => video.requestVideoFrameCallback(ok)) : null;
    const there = once(video, "seeked");
    video.currentTime = t;
    await there;
    if (shown) await Promise.race([shown, wait(150)]);       // the new frame can arrive a moment after "seeked"
  }
  const c = document.createElement("canvas");
  [c.width, c.height] = [raw?.w ?? src.w, raw?.h ?? src.h];
  const g = c.getContext("2d"), dot = probe.getContext("2d", { willReadFrequently: true });
  for (let tries = 0; tries < 40; tries++) {         // a browser can call a frame ready and still draw nothing: a real frame is never see-through
    g.drawImage(video, 0, 0, c.width, c.height);
    dot.clearRect(0, 0, 1, 1); dot.drawImage(c, 0, 0, 1, 1);
    if (dot.getImageData(0, 0, 1, 1).data[3]) return c;
    await wait(50);
  }
  throw new Error("unreadable");
}
const probe = document.createElement("canvas");
probe.width = probe.height = 1;

/** Has the camera itself moved between two pictures? Returns the best-fitting shift as a share of the width. */
function shift(a, b) {
  const W = 96, H = 54, R = 8;
  let best = Infinity, move = 0;
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
    let sum = 0;
    for (let y = R; y < H - R; y += 2) for (let x = R; x < W - R; x += 2) sum += Math.abs(a[y * W + x] - b[(y + dy) * W + x + dx]);
    if (sum < best - 1e-9 || (sum === best && Math.hypot(dx, dy) < move * W)) { best = sum; move = Math.hypot(dx, dy) / W; }
  }
  return move;
}
const small = document.createElement("canvas");
[small.width, small.height] = [96, 54];
function thumb(im) {
  const g = small.getContext("2d", { willReadFrequently: true });
  g.drawImage(im, 0, 0, 96, 54);
  const d = g.getImageData(0, 0, 96, 54).data;
  return Float32Array.from({ length: 96 * 54 }, (_, i) => d[4 * i] + d[4 * i + 1] + d[4 * i + 2]);
}

// ---------- the networks, in their own thread ----------

let worker = null, gpu = false, waiting = null;
const ask = (message, move = []) => new Promise((ok, no) => { waiting = { ok, no }; worker.postMessage(message, move); });

async function engine(cpuOnly = false) {
  if (worker) return;
  worker = new Worker("worker.js", { type: "module" });
  worker.onerror = () => waiting?.no(new Error("this browser could not start the network"));
  worker.onmessage = ({ data }) => {
    if (data.type === "loading") return progress(data.share, "Downloading the networks, once");
    data.type === "failed" ? waiting.no(new Error(data.text)) : waiting.ok(data);
  };
  try {
    gpu = (await ask({ type: "load", cpuOnly, sizes: FILES })).gpu;
    if (gpu) {                                       // some graphics drivers load the network and then fail to run it
      const blank = await createImageBitmap(new ImageData(64, 64));
      await ask({ type: "look", im: blank, n: 0, tile: 64, withDensity: false }, [blank]);
    }
  } catch (e) {
    worker.terminate(); worker = null;
    if (cpuOnly) throw e;
    return engine(true);
  }
}

const look = async (canvas, n, tile, withDensity) => {
  const im = await createImageBitmap(canvas);
  return ask({ type: "look", im, n, tile, withDensity }, [im]);
};

/** Tile size that shows people large enough: measured on three frames, with the whole picture and with halves. */
async function chooseTile(start, seconds, most) {
  const { w, h } = raw, side = Math.max(w, h), tall = [];
  for (const share of [0, 0.5, 0.95]) {
    const im = await grab(start + share * seconds);
    for (const tile of [side, Math.round(side / 2)]) tall.push(...(await look(im, 0, tile, false)).boxes.filter(b => b[4] > 0.5).map(b => b[3] - b[1]));
    if (job.stop) break;
  }
  if (!tall.length) return side;
  tall.sort((a, b) => a - b);
  let tile = Math.min(side, Math.max(256, 640 * tall[tall.length >> 1] / TALL));
  while (tile < side && tiles(w, h, Math.round(tile)).length > most) tile = Math.min(side, tile * 1.05);
  return Math.round(tile);
}

async function run(start, seconds) {
  const mine = job = { stop: false };
  halt(); busy = true;
  clearWarning();
  $("stop").hidden = false; $("live").hidden = $("setup").hidden = true;
  progress(0, "Getting ready");
  try {
    await engine();
    const speed = gpu ? FAST : SLOW, s = Math.min(1, 1920 / Math.max(src.w, src.h));
    const count = Math.max(1, Math.floor(Math.min(seconds, src.duration - start) * speed.fps));
    src.start = start;
    raw = { fps: speed.fps, w: Math.round(src.w * s), h: Math.round(src.h * s), count: 0, found: [], boxes: [], dense: new Map() };
    floorMap = null; result = null;
    defaults();
    progress(0, "Looking for people");
    const tile = await chooseTile(start, seconds, speed.tiles), tracker = new Tracker(raw.fps, SURE), began = performance.now();
    let next = grab(start), before = null, moved = 0, checks = 0;
    for (let n = 0; n < count && !mine.stop; n++) {
      const im = await next, every = Math.round(raw.fps);
      next = n + 1 < count ? grab(start + (n + 1) / raw.fps) : null;
      next?.catch(() => {});                         // reported when its turn comes
      const { boxes, dens } = await look(im, n, tile, n % every === 0);
      if (n % every === 0) {
        const now = thumb(im);
        if (before) { checks++; moved += shift(before, now) > 0.015; }
        before = now;
      }
      raw.boxes.push(boxes);
      if (dens) raw.dense.set(n, dens);
      for (const r of tracker.update(boxes)) raw.found.push([n, ...r]);
      raw.count = n + 1;
      [pic.width, pic.height] = [im.width, im.height];
      pic.getContext("2d").drawImage(im, 0, 0);
      at = n;
      locateAll(true);
      const left = (performance.now() - began) / (n + 1) * (count - n - 1) / 1000;
      progress((n + 1) / count, `Following people${n > 4 ? `, about ${left < 90 ? `${Math.ceil(left / 5) * 5} s` : `${Math.ceil(left / 60)} min`} left` : ""}`);
    }
    await next?.catch(() => {});
    if (mine !== job) return;
    finish(checks > 1 && moved / checks >= 0.5);
  } catch (e) {
    console.warn(e);
    warn(e.message === "unreadable" ? "The browser stopped being able to read this video. Try saving it as an MP4 (H.264) and dropping it in again."
      : `That did not work: ${e.message}. Reload the page to try again, or use a shorter or smaller video.`);
    say("Stopped.");
  } finally {
    if (mine === job) { busy = false; $("bar").hidden = $("stop").hidden = true; $("live").hidden = false; $("setup").hidden = !src?.own; }
  }
}

function finish(moving) {
  locateAll(false);
  show(0);
  const people = new Set(place.rows.map(r => r[1])).size;
  if (!people && !result.frames.some(f => f.estimate)) {
    warn("No people found here. This works on video from a fixed camera that looks down at an angle, where each person is at least about 40 pixels tall. It does not work on cartoons, or from straight above.");
    return say("Done, but nobody was found.");
  }
  say(`Done: ${(raw.count / raw.fps).toFixed(0)} s of video. Press play, or drag the line and the area.`);
  if (moving) warn("The camera seems to move in this video. Trails, crossings and the floor plan assume it stands still, so do not trust them here.");
}

// ---------- results ----------

function locateAll(live) {
  place = locate(raw.found, { fps: raw.fps, w: raw.w, h: raw.h, floor: floorMap, live });
  trails = new Map();
  for (const r of place.rows) trails.has(r[1]) ? trails.get(r[1]).push(r) : trails.set(r[1], [r]);
  const xs = place.rows.filter(r => r[7] !== null).map(r => r[7]).sort((a, b) => a - b), ys = place.rows.filter(r => r[7] !== null).map(r => r[8]).sort((a, b) => a - b);
  const q = (v, p) => v[Math.floor((v.length - 1) * p)];
  // a few people at the far edge would stretch the plan to nothing, so it covers the middle 96%
  plot = xs.length ? [Math.floor(q(xs, .02)) - 1, Math.floor(q(ys, .02)) - 1, Math.ceil(q(xs, .98)) + 1, Math.ceil(q(ys, .98)) + 1] : [0, 0, 10, 10];
  if (plot[2] - plot[0] > 120) plot = [-60, plot[1], 60, plot[3]];
  if (plot[3] - plot[1] > 120) plot[1] = plot[3] - 120;
  refresh();
  $("planNote").textContent = { set: "Seen from straight above, in the meters you set.",
    guessed: "Seen from straight above. The floor is guessed from how tall people look, so distances are rough.",
    flat: "This view does not show how the floor slants, so the plan is the picture itself with a rough scale. Set the floor below to fix that." }[src.guessed ? "guessed" : place.kind];
}

function refresh() {
  result = analyze(raw, place, { line, area, limit: +$("limit").value });
  heats.clear();
  peakHeat = 0.15;
  for (let n = 0; n < raw.count; n += Math.round(raw.fps)) peakHeat = Math.max(peakHeat, ...soften(n).grid);
  draw(); drawCurve();
}

const heats = new Map();
/** Density squares around frame n, each averaged with its neighbors. */
function soften(n) {
  if (heats.has(n)) return heats.get(n);
  const { grid, cols, rows } = heat(result, raw, n, plot), out = new Float32Array(grid.length), K = [1, 2, 1];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    let sum = 0;
    for (let i = -1; i < 2; i++) for (let j = -1; j < 2; j++) sum += (grid[Math.min(rows - 1, Math.max(0, r + i)) * cols + Math.min(cols - 1, Math.max(0, c + j))]) * K[i + 1] * K[j + 1];
    out[r * cols + c] = sum / 16;
  }
  const got = { grid: out, cols, rows };
  heats.set(n, got);
  return got;
}

// ---------- drawing ----------

const RAMP = [[60, 25, 120], [116, 64, 207], [188, 140, 255], [246, 236, 255]];
/** A see-through picture of the density, W wide: where(x, y) says which floor spot each pixel shows. */
const glass = document.createElement("canvas");
function glow(g, n, w, h, W, strength, where) {
  const H = Math.max(1, Math.round(W * h / w)), { grid, cols, rows } = soften(n), [x0, y0] = plot;
  [glass.width, glass.height] = [W, H];
  const c = glass.getContext("2d"), im = c.createImageData(W, H), cell = (r, q) => r >= 0 && q >= 0 && r < rows && q < cols ? grid[r * cols + q] : 0;
  for (let j = 0, o = 0; j < H; j++) for (let i = 0; i < W; i++, o += 4) {
    const p = where((i + .5) / W, (j + .5) / H);
    if (!p) continue;
    const x = p[0] - x0 - .5, y = p[1] - y0 - .5, a = Math.floor(x), b = Math.floor(y), u = x - a, v = y - b;
    const level = Math.min(1, ((cell(b, a) * (1 - u) + cell(b, a + 1) * u) * (1 - v) + (cell(b + 1, a) * (1 - u) + cell(b + 1, a + 1) * u) * v) / peakHeat);
    if (level <= 0.01) continue;
    const k = Math.min(RAMP.length - 2, Math.floor(level * 3)), f = level * 3 - k;
    for (let z = 0; z < 3; z++) im.data[o + z] = RAMP[k][z] + (RAMP[k + 1][z] - RAMP[k][z]) * f;
    im.data[o + 3] = 255 * strength * Math.sqrt(level);
  }
  c.putImageData(im, 0, 0);
  g.imageSmoothingEnabled = true;
  g.drawImage(glass, 0, 0, w, h);
}

const soft = document.createElement("canvas");
/** Blur the top of every box found around this moment, doubtful ones too. The sample clip comes blurred already. */
function blurHeads(g, source, w, h, n) {
  [soft.width, soft.height] = [Math.round(w / h * 60), 60];
  soft.getContext("2d").drawImage(source, 0, 0, soft.width, 60);
  g.save();
  g.beginPath();
  const s = w / raw.w;
  for (let i = Math.max(0, n - 1); i <= Math.min(raw.boxes.length - 1, n + 2); i++) for (const [x0, y0, x1, y1, c] of raw.boxes[i]) {
    if (c < 0.2) continue;
    const r = Math.max(0.1 * (y1 - y0), 0.26 * (x1 - x0)) * s, x = (x0 + x1) / 2 * s, y = y0 * s + r * .9;
    g.moveTo(x + r * 1.2, y);
    g.ellipse(x, y, r * 1.2, r * 1.35, 0, 0, 7);
  }
  g.clip();
  g.drawImage(soft, 0, 0, w, h);
  g.restore();
}

function fit(canvas, most = 1600) {
  const k = Math.min(devicePixelRatio || 1, 2), w = Math.round(Math.min(most, canvas.clientWidth * k)), h = Math.round(w * canvas.clientHeight / (canvas.clientWidth || 1));
  if (w && (canvas.width !== w || canvas.height !== h)) [canvas.width, canvas.height] = [w, h];
  return [canvas.getContext("2d"), canvas.width, canvas.height];
}

/** Everyone at moment f: position between the two nearest frames, recent path, and color by walking direction. */
function people(f) {
  const n = Math.floor(f), u = f - n, out = [], back = Math.round(2.5 * raw.fps), later = new Map((result.frames[n + 1]?.rows ?? []).map(r => [r[1], r]));
  for (const r of result.frames[n]?.rows ?? []) {
    const q = later.get(r[1]) ?? r, mix = i => r[i] === null || q[i] === null ? r[i] : r[i] + (q[i] - r[i]) * u, all = trails.get(r[1]) ?? [], past = all.filter(p => p[0] <= n && p[0] > n - back);
    const old = past[Math.max(0, past.length - 1 - Math.round(raw.fps))], dt = old ? (n - old[0]) / raw.fps : 0;
    const vx = dt ? (r[7] - old[7]) / dt : 0, vy = dt ? (r[8] - old[8]) / dt : 0;
    const color = Math.hypot(vx, vy) < 0.25 || r[7] === null ? "#c9ced8" : `hsl(${Math.round(Math.atan2(vy, vx) * 180 / Math.PI + 360) % 360} 90% 68%)`;
    out.push({ id: r[1], box: [2, 3, 4, 5].map(mix), x: mix(7), y: mix(8), past, color });
  }
  return out;
}

/** Break a path where it leaps: the person was lost there, and no path was seen. */
function path(g, points, jump) {
  g.beginPath();
  points.forEach(([x, y], i) => i && Math.hypot(x - points[i - 1][0], y - points[i - 1][1]) < jump ? g.lineTo(x, y) : g.moveTo(x, y));
  g.stroke();
}

function draw() {
  if (!src) return;
  const [g, w, h] = fit(scene), source = playing ? video : pic;
  if (source.width || source.videoWidth) g.drawImage(source, 0, 0, w, h);
  else { g.fillStyle = "#0d0e11"; g.fillRect(0, 0, w, h); }
  if (!result || !raw.count) { drawPlan([]); return; }
  const s = w / raw.w, n = Math.min(Math.floor(at), raw.count - 1), who = people(Math.min(at, raw.count - 1)), f = result.frames[n];
  if ($("showBlur").checked && src.own) blurHeads(g, source, w, h, n);
  if ($("showHeat").checked && place.rows.length) glow(g, n, w, h, 200, 0.5, (x, y) => place.floor.toFloor(x * raw.w, y * raw.h));
  const k = Math.max(1, w / 900);
  if (area.length) {
    g.beginPath(); area.forEach(([x, y]) => g.lineTo(x * s, y * s)); g.closePath();
    g.fillStyle = f.over ? "rgba(224,40,52,.34)" : "rgba(255,255,255,.06)"; g.fill();
    g.strokeStyle = f.over ? "#ff5b63" : "#fff"; g.lineWidth = (f.over ? 4 : 2) * k; g.stroke();
  }
  if ($("showTrails").checked) for (const p of who) {
    g.strokeStyle = g.fillStyle = p.color; g.lineWidth = 2 * k; g.lineJoin = "round";
    const tall = (p.box[3] - p.box[1]) * s, head = [(p.box[0] + p.box[2]) / 2 * s, p.box[1] * s];
    path(g, [...smooth(p.past.map(r => [(r[2] + r[4]) / 2 * s, r[3] * s])), head], tall * 0.6);
    g.beginPath(); g.arc(...head, 3.5 * k, 0, 7); g.fill();
    if (who.length <= 40) { g.lineWidth = 1.5 * k; g.strokeRect(p.box[0] * s, p.box[1] * s, (p.box[2] - p.box[0]) * s, tall); }
  }
  if (line.length) drawLine(g, line.map(([x, y]) => [x * s, y * s]), k, p => place.floor.toImage(...p).map(v => v * s));
  if ($("floor").open) {
    g.setLineDash([8 * k, 6 * k]); g.strokeStyle = "#fff"; g.lineWidth = 2 * k;
    g.beginPath(); ground.forEach(([x, y]) => g.lineTo(x * s, y * s)); g.closePath(); g.stroke(); g.setLineDash([]);
  }
  drawPlan(who, n);
  numbers(n);
}

const smooth = p => p.map((_, i) => { const a = p.slice(Math.max(0, i - 1), i + 2); return [0, 1].map(k => a.reduce((s, q) => s + q[k], 0) / a.length); });

/** The line with an arrow that points to the "in" side. turn: floor meters -> canvas pixels. */
function drawLine(g, [a, b], k, turn) {
  g.lineCap = "round";
  for (const [color, width] of [["#fff", 7], [ACCENT, 4]]) { g.strokeStyle = color; g.lineWidth = width * k; g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke(); }
  if (!result.gate) return;
  const [[x0, y0], [x1, y1]] = result.gate, len = Math.hypot(x1 - x0, y1 - y0) || 1, mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  const from = turn([mx, my]), to = turn([mx - (y1 - y0) / len, my + (x1 - x0) / len]), d = Math.hypot(to[0] - from[0], to[1] - from[1]) || 1, ux = (to[0] - from[0]) / d, uy = (to[1] - from[1]) / d;
  const tip = [from[0] + ux * 34 * k, from[1] + uy * 34 * k];
  g.fillStyle = ACCENT; g.strokeStyle = "#fff"; g.lineWidth = 2 * k;
  g.beginPath(); g.moveTo(...tip); g.lineTo(from[0] + ux * 14 * k - uy * 11 * k, from[1] + uy * 14 * k + ux * 11 * k); g.lineTo(from[0] + ux * 14 * k + uy * 11 * k, from[1] + uy * 14 * k - ux * 11 * k); g.closePath(); g.fill(); g.stroke();
  const label = [from[0] + ux * 52 * k, from[1] + uy * 52 * k];
  g.font = `700 ${15 * k}px Overpass, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.lineWidth = 4 * k; g.strokeStyle = ACCENT; g.strokeText("in", ...label); g.fillStyle = "#fff"; g.fillText("in", ...label);
}

function drawPlan(who, n = 0) {
  const [g, w, h] = fit(plan), css = getComputedStyle(document.documentElement), ink = css.getPropertyValue("--ink"), soft = css.getPropertyValue("--soft");
  g.clearRect(0, 0, w, h);
  if (!plot || !result) return;
  const k = w / (plan.clientWidth || w), pad = 14 * k, [x0, y0, x1, y1] = plot, s = Math.min((w - 2 * pad) / (x1 - x0), (h - 2 * pad - 24 * k) / (y1 - y0)), ox = (w - (x1 - x0) * s) / 2, oy = (h - 24 * k - (y1 - y0) * s) / 2;
  const px = ([x, y]) => [ox + (x - x0) * s, oy + (y - y0) * s];
  g.save();
  g.beginPath(); g.rect(ox, oy, (x1 - x0) * s, (y1 - y0) * s); g.clip();
  g.fillStyle = "#16181d"; g.fillRect(0, 0, w, h);
  if ($("showHeat").checked) { g.save(); g.translate(ox, oy); glow(g, n, (x1 - x0) * s, (y1 - y0) * s, 120, 0.95, (x, y) => [x0 + x * (x1 - x0), y0 + y * (y1 - y0)]); g.restore(); }
  if (result.ground) {
    g.beginPath(); result.ground.forEach(p => g.lineTo(...px(p))); g.closePath();
    const over = result.frames[n]?.over;
    if (over) { g.fillStyle = "rgba(224,40,52,.35)"; g.fill(); }
    g.strokeStyle = over ? "#ff5b63" : "#fff"; g.lineWidth = 1.5 * k; g.stroke();
  }
  for (const p of who) if (p.x !== null) {
    g.strokeStyle = g.fillStyle = p.color; g.lineWidth = 1.2 * k;
    if ($("showTrails").checked) path(g, smooth(p.past.filter(r => r[7] !== null).map(r => px([r[7], r[8]]))), 1.2 * s);
    g.beginPath(); g.arc(...px([p.x, p.y]), 3.4 * k, 0, 7); g.fill();
  }
  if (result.gate) drawLine(g, result.gate.map(px), k * .7, px);
  g.restore();
  const step = [1, 2, 5, 10, 20, 50].find(m => m * s > 46 * k) ?? 50;       // scale bar
  g.strokeStyle = ink; g.fillStyle = soft; g.lineWidth = 2 * k;
  const by = oy + (y1 - y0) * s + 14 * k;
  g.beginPath(); g.moveTo(ox, by); g.lineTo(ox + step * s, by); g.stroke();
  g.font = `${14 * k}px Overpass, sans-serif`; g.textAlign = "left"; g.textBaseline = "middle"; g.fillText(`${step} m`, ox + step * s + 8 * k, by + k);
}

/** The timeline is the size of the crowd; red where the area is too full. */
function drawCurve() {
  const [g, w, h] = fit(curve), css = getComputedStyle(document.documentElement);
  g.clearRect(0, 0, w, h);
  if (!result) return;
  const size = f => Math.max(f.estimate ?? 0, f.rows.length), top = Math.max(1, ...result.frames.map(size)), step = w / result.frames.length;
  result.frames.forEach((f, i) => {
    g.fillStyle = css.getPropertyValue(f.over ? "--red" : "--accent"); g.globalAlpha = i <= at ? 1 : .42;
    const tall = Math.max(2, size(f) / top * (h - 4));
    g.fillRect(i * step, h - tall, Math.max(1, step - (step > 4 ? 1 : 0)), tall);
  });
  g.globalAlpha = 1; g.fillStyle = css.getPropertyValue("--ink");
  g.fillRect(Math.min(w - 3, Math.max(0, (at + .5) * step)), 0, 3, h);
}

function numbers(n) {
  const f = result.frames[n], about = v => `~${Math.round(v)}`, crossed = way => result.crossings.filter(c => c.n <= n && c.way === way).length;
  const write = (id, text) => { if ($(id).textContent !== String(text)) $(id).textContent = text; };
  write("now", f.estimate === null ? f.rows.length : about(Math.max(f.estimate, f.rows.length)));
  write("nowNote", f.estimate === null ? "followed one by one" : `estimated; ${f.rows.length} followed one by one`);
  write("in", crossed("in")); write("out", crossed("out"));
  const held = Math.max(f.inArea, f.areaEstimate ?? 0);
  write("inside", !result.ground ? "?" : f.areaEstimate === null ? f.inArea : about(held));
  $("inside").classList.toggle("full", f.over);
  write("areaNote", result.ground ? `${(held / (result.m2 || 1)).toFixed(1)} per square meter, in about ${Math.round(result.m2)} m²` : "Part of the area is above the horizon. Drag its corners down onto the floor.");
  write("clock", `${(n / raw.fps).toFixed(1)} s`);
  const key = result.alerts.map(a => a.n).join();
  if ($("alerts").dataset.key !== key) {
    $("alerts").dataset.key = key;
    $("alerts").replaceChildren(...(result.alerts.length ? result.alerts.slice(0, 4).map(a => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "plain"; b.textContent = `${(a.n / raw.fps).toFixed(1)} s: ${a.estimate ? "~" : ""}${Math.round(a.people)} people`;
      b.onclick = () => show(a.n);
      const row = document.createElement("span"); row.append(b, " "); return row;
    }) : ["Not reached for 2 s in a row."]));
  }
}

// ---------- playing ----------

const halt = () => { playing = false; video.pause(); $("play").setAttribute("aria-label", "Play"); $("playIcon").setAttribute("d", "M5 3l12 7-12 7z"); };

let asked = 0;
/** Show frame n, standing still. */
async function show(n) {
  halt();
  if (!raw?.count || busy) return;
  at = Math.min(raw.count - 1, Math.max(0, n));
  $("seek").value = at;
  draw(); drawCurve();
  const mine = ++asked;
  await settle;                                      // one jump at a time; only the latest one is shown
  if (mine !== asked) return;
  settle = (async () => {
    if (!video.src) { video.src = src.url = await whole(src.url); await ready(); }
    const im = await grab(src.start + at / raw.fps);
    if (mine !== asked || playing) return;
    [pic.width, pic.height] = [im.width, im.height];
    pic.getContext("2d").drawImage(im, 0, 0);
    draw();
  })().catch(() => {});
}

async function play() {
  if (playing) return show(at);
  if (!raw?.count || busy) return;
  const from = at >= raw.count - 1.5 ? 0 : at;
  try {
    asked++;
    await settle;
    if (!video.src) { say("Loading the sample video"); video.src = src.url = await whole(src.url); await ready(); say(src.name); }
    video.currentTime = src.start + from / raw.fps;
    await once(video, "seeked").catch(() => {});
    await video.play();
  } catch { return warn("The video would not play. Press play once more."); }
  playing = true;
  $("play").setAttribute("aria-label", "Pause"); $("playIcon").setAttribute("d", "M4 3h4v14H4zM12 3h4v14h-4z");
  const tick = () => {
    if (!playing) return;
    at = (video.currentTime - src.start) * raw.fps;
    if (at >= raw.count - 1 || video.ended) return show(raw.count - 1);
    at = Math.max(0, at);
    $("seek").value = at;
    draw(); drawCurve();
    requestAnimationFrame(tick);
  };
  tick();
}

// ---------- line, area and floor handles ----------

function defaults() {
  const { w, h } = raw, p = (...v) => v.map(([x, y]) => [x * w, y * h]);
  line = p([.5, .42], [.5, .92]);
  area = p([.56, .5], [.82, .5], [.9, .8], [.54, .8]);
  ground = p([.35, .5], [.65, .5], [.75, .8], [.25, .8]);
  handles();
}

function handles() {
  const box = $("handles"), make = (points, kind, label) => points.map((p, i) => {
    const b = document.createElement("button"), name = `${label} ${i + 1} of ${points.length}`;
    b.type = "button"; b.className = `handle ${kind}`;
    b.setAttribute("aria-label", `${name}. Move with the arrow keys.`);
    const put = (x, y) => {
      p[0] = Math.min(raw.w, Math.max(0, x)); p[1] = Math.min(raw.h, Math.max(0, y));
      b.style.left = `${100 * p[0] / raw.w}%`; b.style.top = `${100 * p[1] / raw.h}%`;
    };
    put(...p);
    b.onpointerdown = e => { b.setPointerCapture(e.pointerId); e.preventDefault(); b.focus({ preventScroll: true }); };
    b.onpointermove = e => {
      if (!b.hasPointerCapture(e.pointerId)) return;
      const r = $("stage").getBoundingClientRect();
      put((e.clientX - r.left) / r.width * raw.w, (e.clientY - r.top) / r.height * raw.h);
      changed(kind);
    };
    b.onkeydown = e => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!d) return;
      e.preventDefault();
      const step = raw.w * (e.shiftKey ? .05 : .01);
      put(p[0] + d[0] * step, p[1] + d[1] * step);
      changed(kind);
    };
    return b;
  });
  box.replaceChildren(...($("floor").open ? make(ground, "ground", "Floor corner") : [...make(area, "area", "Area corner"), ...make(line, "line", "Line end")]));
}

let due = 0;
function changed(kind) {
  if (!raw?.count || busy) return draw();
  cancelAnimationFrame(due);
  due = requestAnimationFrame(() => kind === "ground" ? setFloor() : refresh());
}

function setFloor() {
  const W = +$("wide").value, D = +$("deep").value;
  if (!(W > 0 && D > 0)) return;
  const H = homography(ground, [[0, 0], [W, 0], [W, D], [0, D]]);
  if (!H) return warn("Three of those corners are on one line. Spread them out.");
  clearWarning();
  floorMap = new Floor(H, [0, 1].map(k => ground.reduce((s, p) => s + p[k], 0) / 4));
  src.guessed = false;
  locateAll(false);
}

// ---------- page ----------

const say = text => { $("status").textContent = text; };
const warn = text => { $("warn").textContent = text; $("warn").hidden = false; };
const clearWarning = () => { $("warn").hidden = true; };
function progress(share, text) {
  $("bar").hidden = false;
  $("bar").firstElementChild.style.width = `${100 * share}%`;
  $("bar").setAttribute("aria-valuenow", Math.round(100 * share));
  say(`${text}.`);
}
/** The stage keeps the video's shape; a tall phone video is kept from filling the whole screen. */
function shape(w, h) {
  $("stage").style.aspectRatio = `${w} / ${h}`;
  $("stage").style.maxWidth = `min(100%, ${Math.round(72 * w / h)}vh)`;
}
const pace = () => { $("seek").max = Math.max(1, raw.count - 1); $("seek").value = at; };

async function take(file) {
  if (!file) return;
  if (job) job.stop = true;
  job = null; busy = false;
  clearWarning();
  $("bar").hidden = $("stop").hidden = true;
  say("Opening the video.");
  if (src?.own) URL.revokeObjectURL(src.url);
  const url = URL.createObjectURL(file);
  try {
    src = { ...await open(url, file.name), own: true };
  } catch {
    URL.revokeObjectURL(url);
    say("That file could not be opened.");
    warn("This browser cannot read that file. MP4 (H.264) works everywhere. Videos from newer iPhones open in Safari, or after choosing Most Compatible under Settings, Camera, Formats.");
    return sample();
  }
  raw = { w: src.w, h: src.h, fps: 1, count: 0, found: [], boxes: [], dense: new Map() };
  result = place = plot = floorMap = null; at = 0;
  $("handles").replaceChildren();
  shape(src.w, src.h);
  $("planNote").textContent = "The floor plan appears here as people are found.";
  $("setup").hidden = false;
  $("start").max = Math.max(0, src.duration - 2).toFixed(1); $("start").value = 0; $("startText").textContent = "0.0 s";
  $("cost").textContent = worker ? "" : `The first run downloads ${Math.round((FILES["ort/webgpu.wasm.gz"] + FILES["models/people.onnx"] + FILES["models/density.onnx"]) / 1e6)} MB of networks. They stay in this browser.`;
  say(`${file.name}: ${src.duration.toFixed(0)} s. The camera should stand still.`);
  await preview(0);
}

async function preview(t) {
  const mine = ++asked, im = await grab(t).catch(() => null);
  if (!im || mine !== asked) return;
  [pic.width, pic.height] = [im.width, im.height];
  pic.getContext("2d").drawImage(im, 0, 0);
  draw();
}

async function sample() {
  halt();
  const [info, bytes, poster] = await Promise.all([fetch("sample/sample.json").then(r => r.json()), fetch("sample/boxes.bin").then(r => r.arrayBuffer()),
    new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = "sample/poster.jpg"; })]);
  if (src?.own && !$("setup").hidden) return;        // the visitor was faster
  src = { url: "sample/shibuya.mp4", name: "Sample: Shibuya Crossing, Tokyo. Your own video never leaves this device.", w: info.w, h: info.h, start: 0, duration: info.seconds, guessed: true };
  const v = new Uint16Array(bytes);
  let o = 0;
  raw = { ...info, count: info.sizes.length, found: [], dense: new Map(info.dense.map(([n, rows, cols, step, people]) => [n, { rows, cols, step, people: people.map(p => p / 1000) }])) };
  raw.boxes = info.sizes.map(k => Array.from({ length: k }, () => { const b = [v[o] / 10, v[o + 1] / 10, v[o + 2] / 10, v[o + 3] / 10, v[o + 4] / 1000]; o += 5; return b; }));
  const tracker = new Tracker(raw.fps, SURE);
  raw.boxes.forEach((boxes, n) => { for (const r of tracker.update(boxes)) raw.found.push([n, ...r]); });
  floorMap = new Floor(info.H, [info.w / 2, info.h * .8]);
  video.removeAttribute("src");
  shape(info.w, info.h);
  [pic.width, pic.height] = [poster.width, poster.height];
  pic.getContext("2d").drawImage(poster, 0, 0);
  defaults();
  line = info.line; area = info.area; $("limit").value = info.limit;
  handles();
  at = info.posterFrame;
  locateAll(false); pace();
}

$("pick").onchange = e => { take(e.target.files[0]); e.target.value = ""; };
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => { e.preventDefault(); take(e.dataTransfer.files[0]); });
$("start").oninput = e => { $("startText").textContent = `${(+e.target.value).toFixed(1)} s`; preview(+e.target.value); };
$("setup").onsubmit = async e => { e.preventDefault(); if (!busy) { await run(+$("start").value, +$("length").value); pace(); } };
$("live").onclick = async () => {
  if (busy) return;
  clearWarning();
  say("Loading the street crossing.");
  try { src = await open(await whole("sample/crossing.mp4"), "Sample: a street crossing in Tyumen."); } catch { return warn("The sample video could not be loaded."); }
  shape(src.w, src.h);
  await run(0, 10); pace();
};
$("stop").onclick = () => { if (job) job.stop = true; say("Stopping."); };
$("play").onclick = play;
$("seek").oninput = e => show(Math.round(+e.target.value));
$("swap").onclick = () => { line.reverse(); handles(); changed("line"); };
$("limit").oninput = () => changed("area");
$("wide").oninput = $("deep").oninput = () => changed("ground");
$("guess").onclick = () => { floorMap = null; src.guessed = false; if (raw?.count && !busy) locateAll(false); };
$("floor").ontoggle = () => { if (raw && ground.length) { handles(); draw(); } };
for (const id of ["showTrails", "showHeat", "showBlur"]) $(id).onchange = draw;
new ResizeObserver(() => { draw(); drawCurve(); }).observe($("views"));
document.fonts.ready.then(draw);
sample().catch(() => say("Choose a video to start. The sample could not be loaded."));

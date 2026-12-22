// The page: reads the video frame by frame, draws everyone as a trail of light, and tips the street up into a map.
import { Floor, Tracker, analyze, areaOf, homography, invert, locate, tiles } from "./core.js";

const $ = id => document.getElementById(id);
const FILES = { "ort/webgpu.wasm.gz": 7101248, "ort/cpu.wasm.gz": 3792479, "models/people.onnx": 21397202, "models/density.onnx": 6758943 };
// Chosen on two labeled videos, see the README. tall: how many pixels high the network should see a typical person.
const SURE = 0.5, TALL = 120, FAST = { fps: 25 / 3, tiles: 12 }, SLOW = { fps: 5, tiles: 4 };
const PINK = [255, 63, 164], NIGHT = [20, 16, 21];
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const EXPOSE = still ? 1e9 : 5;                       // seconds of path each trail keeps, like a long exposure

const video = $("video"), glCanvas = $("gl"), ink = $("ink");
const pic = document.createElement("canvas");        // the frame being shown while the video is not playing
let src = null, raw = null, place = null, result = null, floorMap = null, at = 0, playing = false, job = null, busy = false;
let line = [], area = [], ground = [], trails = new Map(), plot = null, settle = 0, tool = null, tilt = 0, autoTilt = !still;

// ---------- reading a video ----------

const wait = ms => new Promise(ok => setTimeout(ok, ms));
const once = (el, name, ms = 10000) => new Promise((ok, no) => {
  const stop = () => { clearTimeout(timer); el.removeEventListener(name, good); el.removeEventListener("error", bad); };
  const good = () => { stop(); ok(); }, bad = () => { stop(); no(new Error("unreadable")); }, timer = setTimeout(bad, ms);
  el.addEventListener(name, good); el.addEventListener("error", bad);
});

/** Wait for the first picture. The short play is for iPhones, which may not decode anything until asked to play. */
function ready() {
  video.preload = "auto";
  video.load();
  return Promise.all([once(video, "loadeddata", 30000), video.play().then(() => video.pause(), () => {})]);
}

async function open(url, name) {
  halt();
  video.loop = false;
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

let worker = null, gpu = false, waiting = null, engineFile = "ort/cpu.wasm.gz";
navigator.gpu?.requestAdapter().then(a => { if (a && !a.info?.isFallbackAdapter) engineFile = "ort/webgpu.wasm.gz"; }, () => {});      // only for the size shown; worker.js decides the same way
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
  const { w, h } = raw, side = Math.max(w, h), tall = [], mine = job;
  for (const share of [0, 0.5, 0.95]) {
    const im = await grab(start + share * seconds);
    for (const tile of [side, Math.round(side / 2)]) tall.push(...(await look(im, 0, tile, false)).boxes.filter(b => b[4] > 0.5).map(b => b[3] - b[1]));
    if (mine !== job || mine.stop) break;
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
  $("stop").hidden = false; $("live").hidden = $("setup").hidden = true;
  progress(0, "Getting ready");
  try {
    await engine();
    if (mine !== job) return;                        // another video was opened meanwhile: leave its data alone
    const speed = gpu ? FAST : SLOW, s = Math.min(1, 1920 / Math.max(src.w, src.h));
    const count = Math.max(1, Math.floor(Math.min(seconds, src.duration - start) * speed.fps));
    src.start = start;
    raw = { fps: speed.fps, w: Math.round(src.w * s), h: Math.round(src.h * s), count: 0, found: [], boxes: [], dense: new Map() };
    floorMap = null; result = null;
    defaults();
    progress(0, "Looking for people");
    const tile = await chooseTile(start, seconds, speed.tiles);
    if (mine !== job) return;
    const tracker = new Tracker(raw.fps, SURE), began = performance.now();
    let next = grab(start), before = null, moved = 0, checks = 0;
    for (let n = 0; n < count && !mine.stop; n++) {
      const im = await next, every = Math.round(raw.fps);
      next = n + 1 < count ? grab(start + (n + 1) / raw.fps) : null;
      next?.catch(() => {});                         // reported when its turn comes
      const { boxes, dens } = await look(im, n, tile, n % every === 0);
      if (mine !== job) return;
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
    busy = false;
    finish(checks > 1 && moved / checks >= 0.5);
  } catch (e) {
    console.warn(e);
    if (mine === job) say(e.message === "unreadable" ? "The browser stopped reading the video. Try an MP4."
      : "The count broke off. Reload the page and try a shorter video.");
  } finally {
    if (mine === job) { busy = false; $("bar").hidden = $("stop").hidden = true; $("live").hidden = false; $("setup").hidden = true; }
  }
}

function finish(moving) {
  if (!raw.count) return say("Counting stopped before the first frame.");
  locateAll(false);
  pace();
  const people = new Set(place.rows.map(r => r[1])).size;
  $("stage").setAttribute("data-result", ""); view = null;       // the tools are showing now
  title.textContent = `${people} ${people === 1 ? "person" : "people"} followed.`;
  if (!people && !result.frames.some(f => f.estimate)) return say("Film closer, from a camera that stays still.");
  say(moving ? "Camera movement makes the trails and map unreliable." : "");
  autoTilt = !still; began = 0;
  play();
}

// ---------- results ----------

function locateAll(live) {
  place = locate(raw.found, { fps: raw.fps, w: raw.w, h: raw.h, floor: floorMap, live });
  trails = new Map();
  for (const r of place.rows) {
    r.at = r[7] === null ? null : place.floor.toImage(r[7], r[8]);     // where the feet are in the picture
    trails.has(r[1]) ? trails.get(r[1]).push(r) : trails.set(r[1], [r]);
  }
  for (const path of trails.values()) {               // feet wobble a little from frame to frame; light trails should not
    const at = path.map(r => r.at);
    path.forEach((r, i) => {
      if (!r.at) return;
      const near = at.slice(Math.max(0, i - 2), i + 3).filter(Boolean);
      r.at = [0, 1].map(k => near.reduce((s, p) => s + p[k], 0) / near.length);
    });
  }
  // the map covers the street from the nearer three quarters of everyone's feet down to the bottom edge: farther off,
  // a pixel covers meters of ground and the map would stretch into a long thin wedge
  const feet = place.rows.filter(r => r.at).map(r => r.at[1]).sort((a, b) => a - b);
  const top = feet.length ? Math.min(raw.h * .8, feet[Math.floor(feet.length * .25)]) : null;
  const corners = top === null ? [] : [[0, top], [raw.w, top], [raw.w, raw.h], [0, raw.h]].map(p => place.floor.toFloor(...p));
  plot = corners.length && corners.every(Boolean) ? { top, corners } : null;
  view = null;
  refresh();
}

function refresh() {
  result = analyze(raw, place, { line, area: tool === "area" || tool === "alert" ? area : null, limit: tool === "alert" ? +$("limit").value : 0 });
  draw();
}

// ---------- from the street to the map ----------
// The street view and the map are two ways to turn picture points into screen points. Between them the page blends the two
// matrices, which keeps straight lines straight, so the street seems to tip up rather than melt.

let view = null;                                      // the two matrices for the current size
const mul = (a, b) => a.map(r => [0, 1, 2].map(j => r[0] * b[0][j] + r[1] * b[1][j] + r[2] * b[2][j]));
const apply = (m, [x, y]) => { const z = m[2][0] * x + m[2][1] * y + m[2][2]; return z > 1e-9 ? [(m[0][0] * x + m[0][1] * y + m[0][2]) / z, (m[1][0] * x + m[1][1] * y + m[1][2]) / z] : null; };
const ease = t => t * t * (3 - 2 * t);

function size(canvas) {
  const k = Math.min(devicePixelRatio || 1, 2), w = Math.round(canvas.clientWidth * k), h = Math.round(canvas.clientHeight * k);
  if (w && (canvas.width !== w || canvas.height !== h)) { [canvas.width, canvas.height] = [w, h]; view = null; }
  return [canvas.width, canvas.height, k];
}

function views(W, H) {
  const narrow = W / H < 0.9, s = raw.h > raw.w && !narrow ? H / raw.h      // an upright video on a wide screen shows whole, not just its middle
    : Math.max(W / raw.w, Math.min(H / raw.h, 1.75 * W / raw.w));
  const street = [[s, 0, (W - raw.w * s) / 2], [0, s, (H - raw.h * s) * (narrow ? $("stage").hasAttribute("data-result") ? .42 : .34 : .5)], [0, 0, 1]];
  if (!plot) return { street, map: street };
  // turn the floor so the far side is up and left stays left, then fit the map into the free part of the screen
  const H0 = place.floor.H, [far0, far1, near1, near0] = plot.corners;
  const mid = [0, 1].map(k => (far0[k] + far1[k] + near0[k] + near1[k]) / 4);
  let ux = (far0[0] + far1[0] - near0[0] - near1[0]) / 2, uy = (far0[1] + far1[1] - near0[1] - near1[1]) / 2;
  const len = Math.hypot(ux, uy) || 1; ux /= len; uy /= len;
  let R = [[-uy, ux], [-ux, -uy]];                    // away from the camera becomes up
  if (R[0][0] * (near1[0] - near0[0]) + R[0][1] * (near1[1] - near0[1]) < 0) R = [[uy, -ux], R[1]];      // and left stays left
  const corners = plot.corners.map(([x, y]) => [R[0][0] * x + R[0][1] * y, R[1][0] * x + R[1][1] * y]);
  const bx = Math.min(...corners.map(c => c[0])), by = Math.min(...corners.map(c => c[1])), bw = Math.max(...corners.map(c => c[0])) - bx, bh = Math.max(...corners.map(c => c[1])) - by;
  const heading = $("intro"), count = $("count"), panel = $("panel").hidden ? $("tools") : $("panel");
  const k = W / ink.clientWidth, pad = 18;
  const right = ink.clientWidth - pad, above = count.offsetTop - pad;
  let left = heading.offsetLeft + heading.offsetWidth + pad, end = right, bottom = above, top = panel.offsetTop + panel.offsetHeight + pad;
  const fit = (x, y) => Math.min((x - left) / bw, (y - top) / bh);
  if (matchMedia("(max-width:760px)").matches) {     // the count sits above the picture, the words below it
    left = pad;
    top = Math.max(top, count.offsetTop + count.offsetHeight + pad);
    bottom = heading.offsetTop - pad;
  } else if (fit(count.offsetLeft - pad, $("time").offsetTop - pad) > fit(right, above)) {
    end = count.offsetLeft - pad;
    bottom = $("time").offsetTop - pad;
  }
  const m = fit(end, bottom) * k;
  const ox = (left + end) * k / 2 - (bx + bw / 2) * m, oy = (top + bottom) * k / 2 - (by + bh / 2) * m;
  let map = mul([[R[0][0] * m, R[0][1] * m, ox], [R[1][0] * m, R[1][1] * m, oy], [0, 0, 1]], H0);
  const c = place.floor.toImage(...mid), z = map[2][0] * c[0] + map[2][1] * c[1] + map[2][2];
  map = map.map(row => row.map(v => v / z));          // same scale of w as the street view near the middle, so the blend is even
  return { street, map, clip: [left * k, top * k, (end - left) * k, (bottom - top) * k] };
}

function matrix(W, H) {
  view ??= views(W, H);
  const e = ease(tilt);
  return view.street.map((row, i) => row.map((v, j) => v * (1 - e) + view.map[i][j] * e));
}

// ---------- drawing the picture: WebGL, so the street can bend ----------

const gl = glCanvas.getContext("webgl", { alpha: false, antialias: true, preserveDrawingBuffer: true });
let prog = null, quad = null, texture = null;
if (gl) {
  const shader = (type, text) => { const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); return s; };
  prog = gl.createProgram();
  gl.attachShader(prog, shader(gl.VERTEX_SHADER, `attribute vec2 p;uniform mat3 M;uniform vec2 size,view;varying vec2 uv;
    void main(){vec3 q=M*vec3(p,1.);uv=p/size;gl_Position=vec4((2.*q.x/view.x-q.z),(q.z-2.*q.y/view.y),0.,q.z);}`));
  gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, `precision mediump float;uniform sampler2D tex;uniform float alpha;varying vec2 uv;
    void main(){if(uv.x<0.||uv.y<0.||uv.x>1.||uv.y>1.)discard;gl_FragColor=vec4(texture2D(tex,uv).rgb,alpha);}`));
  gl.linkProgram(prog);
  quad = gl.createBuffer(); texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
}

const frame = document.createElement("canvas");     // the picture as shown, heads blurred when the video is the visitor's own
function picture() {
  const source = playing ? video : pic;
  if (!(source.videoWidth || source.width)) return null;
  if (!src.own) return source;
  [frame.width, frame.height] = [raw.w, raw.h];
  const g = frame.getContext("2d");
  g.drawImage(source, 0, 0, raw.w, raw.h);
  if (raw.count) blurHeads(g, frame, raw.w, raw.h, Math.min(Math.floor(at), raw.count - 1));
  return frame;
}

function paint(M, W, H, e) {
  if (!gl) return paint2d(M, W, H, e);
  gl.viewport(0, 0, W, H);
  gl.clearColor(...NIGHT.map(v => v / 255), 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  const im = picture();
  if (!im || !raw) return;
  gl.useProgram(prog);
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, im);
  gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.uniform2f(gl.getUniformLocation(prog, "size"), raw.w, raw.h);
  gl.uniform2f(gl.getUniformLocation(prog, "view"), W, H);
  const draw = (buffer, M, count, alpha) => {
    const p = gl.getAttribLocation(prog, "p");
    gl.enableVertexAttribArray(p); gl.vertexAttribPointer(p, 2, gl.FLOAT, false, 0, 0);
    gl.uniformMatrix3fv(gl.getUniformLocation(prog, "M"), false, M.flatMap((_, j) => M.map(r => r[j])));
    gl.uniform1f(gl.getUniformLocation(prog, "alpha"), alpha);
    gl.drawArrays(gl.TRIANGLES, 0, count);
  };
  const rect = y => { gl.bindBuffer(gl.ARRAY_BUFFER, quad); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, y, raw.w, y, 0, raw.h, raw.w, y, raw.w, raw.h, 0, raw.h]), gl.DYNAMIC_DRAW); };
  // one quad is enough: the GPU divides by depth per pixel, so the picture bends exactly as the matrix says
  if (e < .5 || !plot) { rect(0); draw(quad, view.street, 6, plot ? 1 - e * 2 : 1); }   // the buildings and sky fade as the floor tips up
  if (plot && e > 0) { rect(plot.top); draw(quad, M, 6, 1 - .6 * e); }
}

/** Without WebGL: the street stays as it is and fades out towards the map. */
function paint2d(M, W, H, e) {
  const g = glCanvas.getContext("2d"), im = picture();
  g.fillStyle = `rgb(${NIGHT})`; g.fillRect(0, 0, W, H);
  if (!im) return;
  g.globalAlpha = 1 - .8 * e;
  const [[s, , x], [, , y]] = view.street;
  g.drawImage(im, x, y, raw.w * s, raw.h * s);
  g.globalAlpha = 1;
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

// ---------- drawing the light ----------

function draw() {
  if (!src || !raw) return;
  const [W, H, k] = size(ink);
  size(glCanvas);
  const M = matrix(W, H), e = ease(tilt);
  paint(M, W, H, e);
  const g = ink.getContext("2d");
  g.clearRect(0, 0, W, H);
  if (!result || !raw.count) return;
  const n = Math.min(Math.floor(at), raw.count - 1), f = result.frames[n], P = p => p && apply(M, p);
  g.save();
  if (e === 1 && view.clip) { g.beginPath(); g.rect(...view.clip); g.clip(); }
  if (e > .02 && plot) grid(g, M, k, e);
  if (area.length && (tool === "area" || tool === "alert")) {
    const pts = area.map(p => apply(M, p));
    if (pts.every(Boolean)) {
      g.beginPath(); pts.forEach(p => g.lineTo(...p)); g.closePath();
      g.fillStyle = `rgba(${PINK},${f.over ? .38 : .1})`; g.fill();
      g.strokeStyle = `rgb(${PINK})`; g.lineWidth = (f.over ? 4 : 2) * k; g.stroke();
    }
  }
  light(g, n, P, k, e);
  if (tool === "line" && line.length) {
    const [a, b] = line.map(p => apply(M, p));
    if (a && b) {
      g.lineCap = "round";
      for (const [color, w] of [["#141015", 8], ["#f3edf1", 3]]) { g.strokeStyle = color; g.lineWidth = w * k; g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke(); }
      if (result.gate) arrow(g, M, k);
    }
  }
  if (tool === "floor") {
    const pts = ground.map(p => apply(M, p));
    if (pts.every(Boolean)) { g.setLineDash([8 * k, 6 * k]); g.strokeStyle = "#f3edf1"; g.lineWidth = 2 * k; g.beginPath(); pts.forEach(p => g.lineTo(...p)); g.closePath(); g.stroke(); g.setLineDash([]); }
  }
  g.restore();
  place2(M, k);
  numbers(n);
}

/** Each person's path over the last few seconds, brightest where they are now, added up like light. */
function light(g, n, P, k, e) {
  const fps = raw.fps, back = EXPOSE * fps, now = at, later = new Map((result.frames[n + 1]?.rows ?? []).map(r => [r[1], r]));
  g.globalCompositeOperation = "lighter";
  g.lineCap = g.lineJoin = "round";
  for (const r of result.frames[n]?.rows ?? []) {
    const path = (trails.get(r[1]) ?? []).filter(p => p[0] <= n && p[0] > n - back && p.at), q = later.get(r[1]);
    const u = now - n, head = r.at && q?.at ? [r.at[0] + (q.at[0] - r.at[0]) * u, r.at[1] + (q.at[1] - r.at[1]) * u] : r.at;
    const far = p => plot && p && p[1] < plot.top;
    const spot = p => far(p) ? apply(view.street, p) : P(p), fade = Math.max(0, 1 - 2 * e);      // past the mapped floor, people stay with the buildings and fade with them
    const pts = [...path.map(p => [spot(p.at), p[0], far(p.at)]), [spot(head), now, far(head)]];
    for (let i = 1; i < pts.length; i++) {
      const [a, ta] = pts[i - 1], [b] = pts[i];
      if (!a || !b || Math.hypot(b[0] - a[0], b[1] - a[1]) > 60 * k) continue;      // a leap means the person was lost there
      const age = Math.min(1, (now - ta) / back), off = pts[i - 1][2] || pts[i][2] ? fade : 1;
      g.strokeStyle = `rgba(${PINK},${(0.9 * (1 - age) ** 1.4 * off).toFixed(3)})`; g.lineWidth = 2.4 * k;
      g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke();
    }
    const h = spot(head);
    if (h) { g.fillStyle = `rgba(255,214,236,${far(head) ? fade : 1})`; g.beginPath(); g.arc(...h, 3.2 * k, 0, 7); g.fill(); }
  }
  g.globalCompositeOperation = "source-over";
}

/** Meter squares on the floor, showing as the street tips up. */
function grid(g, M, k, e) {
  const edge = plot.corners.map(p => apply(M, place.floor.toImage(...p)));
  if (!edge.every(Boolean)) return;
  const xs = plot.corners.map(p => p[0]), ys = plot.corners.map(p => p[1]), [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const step = Math.max(x1 - x0, y1 - y0) > 40 ? 5 : 1;
  g.save();
  g.beginPath(); edge.forEach(p => g.lineTo(...p)); g.closePath(); g.clip();
  g.strokeStyle = `rgba(243,237,241,${(.12 * e).toFixed(3)})`; g.lineWidth = k;
  g.beginPath();
  for (let x = Math.ceil(x0 / step) * step; x <= x1; x += step) seg(g, M, [x, y0], [x, y1]);
  for (let y = Math.ceil(y0 / step) * step; y <= y1; y += step) seg(g, M, [x0, y], [x1, y]);
  g.stroke();
  g.restore();
}
function seg(g, M, a, b) {
  const p = apply(M, place.floor.toImage(...a)), q = apply(M, place.floor.toImage(...b));
  if (p && q) { g.moveTo(...p); g.lineTo(...q); }
}

/** An arrow from the middle of the line towards the side that counts as "in". */
function arrow(g, M, k) {
  const [[x0, y0], [x1, y1]] = result.gate, len = Math.hypot(x1 - x0, y1 - y0) || 1, mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  const from = apply(M, place.floor.toImage(mx, my)), to = apply(M, place.floor.toImage(mx - (y1 - y0) / len, my + (x1 - x0) / len));
  if (!from || !to) return;
  const d = Math.hypot(to[0] - from[0], to[1] - from[1]) || 1, ux = (to[0] - from[0]) / d, uy = (to[1] - from[1]) / d, a = 30 * k;
  g.fillStyle = "#f3edf1";
  g.beginPath(); g.moveTo(from[0] + ux * a, from[1] + uy * a);
  g.lineTo(from[0] + ux * 12 * k - uy * 10 * k, from[1] + uy * 12 * k + ux * 10 * k); g.lineTo(from[0] + ux * 12 * k + uy * 10 * k, from[1] + uy * 12 * k - ux * 10 * k);
  g.closePath(); g.fill();
}

function numbers(n) {
  const f = result.frames[n], about = v => `~${Math.round(v)}`, crossed = way => result.crossings.filter(c => c.n <= n && c.way === way).length;
  const write = (id, text) => { if ($(id).textContent !== String(text)) $(id).textContent = text; };
  write("now", f.estimate === null ? f.rows.length : about(Math.max(f.estimate, f.rows.length)));
  write("in", crossed("in")); write("out", crossed("out"));
  const held = Math.max(f.inArea, f.areaEstimate ?? 0);
  write("inside", !result.ground ? "?" : f.areaEstimate === null ? f.inArea : about(held));
  write("areaNote", result.ground ? `${(held / (result.m2 || 1)).toFixed(1)} per square meter in ${Math.round(result.m2)}\u00a0m²` : "Drag the corners down onto the floor.");
  $("seek").value = at;
  const key = tool === "alert" ? result.alerts.map(a => a.n).join() : "";
  if ($("alerts").dataset.key !== key) {
    $("alerts").dataset.key = key;
    $("alerts").replaceChildren(...(result.alerts.length ? result.alerts.slice(0, 3).map(a => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = `${(a.n / raw.fps).toFixed(1)} s: ${a.estimate ? "~" : ""}${Math.round(a.people)} people`;
      b.onclick = () => show(a.n);
      const row = document.createElement("span"); row.append(b, " "); return row;
    }) : ["Not reached for 2 seconds."]));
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
  draw();
  const mine = ++asked;
  await settle;                                      // one jump at a time; only the latest one is shown
  if (mine !== asked) return;
  settle = (async () => {
    const im = await grab(src.start + at / raw.fps);
    if (mine !== asked || playing) return;
    [pic.width, pic.height] = [im.width, im.height];
    pic.getContext("2d").drawImage(im, 0, 0);
    draw();
  })().catch(() => {});
}

async function play(auto = false) {
  if (playing && !auto) return show(at);
  if (!raw?.count || busy) return;
  const from = at >= raw.count - 1.5 ? 0 : at, mine = src, link = video.src, gone = () => src !== mine || video.src !== link || busy;   // another video came in meanwhile
  try {
    asked++;
    await settle;
    if (gone()) return;
    video.currentTime = src.start + from / raw.fps;
    await once(video, "seeked").catch(() => {});
    if (gone()) return;
    await video.play();
    if (gone()) return;
  } catch {
    if (gone()) return;
    if (auto) return loop();                         // a browser that blocks playing on its own still gets the tilt
    return say("Press play to retry playback.");
  }
  playing = true;
  $("play").setAttribute("aria-label", "Pause"); $("playIcon").setAttribute("d", "M4 3h4v14H4zM12 3h4v14h-4z");
  loop();
}

// the clip goes round and round: the trails then read like a long exposure of the street
let ticking = false, began = 0;
function loop() {
  if (ticking) return;
  ticking = true;
  const tick = time => {
    began ||= time;
    if (autoTilt && time - began > 3500) tilt = Math.min(1, tilt + 1 / 110);      // the one big moment: the street tips up, then stays
    if (autoTilt && tilt >= 1) autoTilt = false;
    $("tilt").value = tilt;
    if (playing) {
      at = (video.currentTime - src.start) * raw.fps;
      if (at >= raw.count - 1 || video.ended) { at = 0; video.currentTime = src.start; video.play().catch(() => {}); }
      at = Math.max(0, at);
    }
    draw();
    if (playing || autoTilt) requestAnimationFrame(tick); else ticking = false;
  };
  requestAnimationFrame(tick);
}

// ---------- tools ----------

function defaults() {
  const { w, h } = raw, p = (...v) => v.map(([x, y]) => [x * w, y * h]);
  line = p([.5, .55], [.5, .95]);
  area = p([.38, .6], [.62, .6], [.68, .9], [.32, .9]);
  ground = p([.35, .6], [.65, .6], [.75, .9], [.25, .9]);
}

function pick(name) {
  tool = tool === name ? null : name;
  for (const b of document.querySelectorAll("#tools button")) b.setAttribute("aria-pressed", b.dataset.tool === tool);
  $("panel").hidden = !tool;
  for (const d of $("panel").children) d.hidden = d.dataset.for !== tool;
  handles();
  if (raw?.count) refresh();
}

function handles() {
  const box = $("handles"), points = { line, area, alert: area, floor: ground }[tool];
  if (!points || !raw?.count) return box.replaceChildren();
  const kind = tool === "alert" ? "area" : tool === "floor" ? "ground" : tool, label = { line: "Line end", area: "Area corner", ground: "Floor corner" }[kind];
  box.replaceChildren(...points.map((p, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = `handle ${kind}`;
    b.setAttribute("aria-label", `${label} ${i + 1} of ${points.length}. Move with the arrow keys.`);
    const put = (x, y) => { p[0] = Math.min(raw.w, Math.max(0, x)); p[1] = Math.min(raw.h, Math.max(0, y)); };
    b.onpointerdown = e => { b.setPointerCapture(e.pointerId); e.preventDefault(); b.focus({ preventScroll: true }); };
    b.onpointermove = e => {
      if (!b.hasPointerCapture(e.pointerId)) return;
      const r = ink.getBoundingClientRect(), k = ink.width / r.width, q = apply(invert(matrix(ink.width, ink.height)), [(e.clientX - r.left) * k, (e.clientY - r.top) * k]);
      if (q) { put(...q); changed(kind); }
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
  }));
  place2();
}

/** Keep the handles on their points as the view tips. */
function place2(M = ink.width && raw ? matrix(ink.width, ink.height) : null, k = ink.width / (ink.clientWidth || 1)) {
  const points = { line, area, alert: area, floor: ground }[tool];
  if (!M || !points) return;
  [...$("handles").children].forEach((b, i) => {
    const q = apply(M, points[i]);
    b.hidden = !q;
    if (q) { b.style.left = `${q[0] / k}px`; b.style.top = `${q[1] / k}px`; }
  });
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
  const turns = ground.map((p, i) => { const q = ground[(i + 1) % 4], r = ground[(i + 2) % 4]; return Math.sign((q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0])); });
  if (!H || turns.some(t => t !== turns[0])) return say("Spread the corners apart to mark the floor.");
  const long = Math.max(...ground.map((p, i) => Math.hypot(p[0] - ground[(i + 1) % 4][0], p[1] - ground[(i + 1) % 4][1])));
  if (areaOf(ground) < .02 * long * long) return say("Spread the corners apart to mark the floor.");
  if (place.line && ground.some(p => place.line[0] * p[1] + place.line[1] <= 0)) return say("Put the corners on the ground.");      // up there a person would have no height: above the horizon
  const before = floorMap;
  floorMap = new Floor(H, [0, 1].map(k => ground.reduce((s, p) => s + p[k], 0) / 4));
  locateAll(false);
  say(plot ? "" : "Put the corners on the ground.");
  if (!plot) { floorMap = before; locateAll(false); }        // no map comes out of this floor: keep the last one that works
}

// ---------- page ----------

const say = text => { $("say").textContent = text; }, intro = $("say").textContent;
const title = document.querySelector("h1"), headline = title.textContent;
function resetResult() {
  $("stage").removeAttribute("data-result");
  title.textContent = headline;
  if (tool) pick(null);
}
function progress(share, text) {
  $("bar").hidden = false;
  $("bar").firstElementChild.style.width = `${100 * share}%`;
  $("bar").setAttribute("aria-valuenow", Math.round(100 * share));
  say(`${text}.`);
}
const pace = () => { $("seek").max = Math.max(1, raw.count - 1); $("seek").value = at; };

async function take(file) {
  if (!file) return;
  halt(); autoTilt = false; $("now").textContent = 0;
  if (job) job.stop = true;
  job = null; busy = false;
  $("bar").hidden = $("stop").hidden = true; $("live").hidden = false;
  resetResult();
  $("setup").hidden = true;
  say("Opening the video.");
  if (src?.own) URL.revokeObjectURL(src.url);
  const url = URL.createObjectURL(file);
  try {
    src = { ...await open(url, file.name), own: true };
  } catch {
    URL.revokeObjectURL(url);
    return sample("This browser can't read that file. Try an MP4.");
  }
  raw = { w: Math.round(src.w * Math.min(1, 1920 / Math.max(src.w, src.h))), h: Math.round(src.h * Math.min(1, 1920 / Math.max(src.w, src.h))), fps: 1, count: 0, found: [], boxes: [], dense: new Map() };
  result = place = plot = floorMap = null; at = 0; view = null;
  $("handles").replaceChildren();
  $("setup").hidden = false;
  $("start").max = Math.max(0, src.duration - 2).toFixed(1); $("start").value = 0; $("startText").textContent = "0 s";
  say(worker ? "Choose where to start." : `Choose where to start. The first run downloads ${Math.round((FILES[engineFile] + FILES["models/people.onnx"] + FILES["models/density.onnx"]) / 1e6)} MB.`);
  await preview(0);
}
async function preview(t) {
  const mine = ++asked, im = await grab(t).catch(() => null);
  if (!im || mine !== asked) return;
  [pic.width, pic.height] = [im.width, im.height];
  pic.getContext("2d").drawImage(im, 0, 0);
  view = null; tilt = 0; $("tilt").value = 0;
  const [W, H] = size(ink);
  size(glCanvas);
  paint(matrix(W, H), W, H, 0);
  ink.getContext("2d").clearRect(0, 0, W, H);
}

const SAMPLE = "sample/madero.mp4";
let clip = null;
/** The sample clip, fetched whole: Safari only plays from a server that can send parts of a file, and the live one sends all of it. */
const street = () => clip ??= fetch(SAMPLE).then(r => { if (!r.ok) throw new Error(r.status); return r.blob(); }).then(b => URL.createObjectURL(b)).catch(e => { clip = null; throw e; });
async function sample(message = intro) {
  halt();
  const [info, bytes, poster] = await Promise.all([fetch("sample/sample.json").then(r => r.json()), fetch("sample/boxes.bin").then(r => r.arrayBuffer()),
    new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = "sample/poster.jpg"; })]);
  if (src?.own && !$("setup").hidden) return;        // the visitor was faster
  say(message);
  src = { url: SAMPLE, w: info.w, h: info.h, start: 0, duration: info.seconds };
  const v = new Uint16Array(bytes);
  let o = 0;
  raw = { ...info, count: info.sizes.length, found: [], dense: new Map(info.dense.map(([n, rows, cols, step, people]) => [n, { rows, cols, step, people: people.map(p => p / 1000) }])) };
  raw.boxes = info.sizes.map(k => Array.from({ length: k }, () => { const b = [v[o] / 10, v[o + 1] / 10, v[o + 2] / 10, v[o + 3] / 10, v[o + 4] / 1000]; o += 5; return b; }));
  const tracker = new Tracker(raw.fps, SURE);
  raw.boxes.forEach((boxes, n) => { for (const r of tracker.update(boxes)) raw.found.push([n, ...r]); });
  floorMap = null;
  [pic.width, pic.height] = [poster.width, poster.height];
  pic.getContext("2d").drawImage(poster, 0, 0);
  defaults();
  at = still ? info.posterFrame : 0;
  if (still) { tilt = 1; $("tilt").value = 1; }
  locateAll(false); pace(); handles();
  if (still) return;
  const mine = src, before = video.src, url = await street().catch(() => null);
  if (!url || src !== mine || video.src !== before || busy) return;      // no clip, or the visitor was faster
  video.muted = true;
  video.src = url;
  video.preload = "auto";
  await once(video, "canplay", 30000).catch(() => {});
  if (src === mine && video.src === url && !busy) { playing = false; play(true); }
}

$("pick").onchange = e => { take(e.target.files[0]); e.target.value = ""; };
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => { e.preventDefault(); take(e.dataTransfer.files[0]); });
$("start").oninput = e => { $("startText").textContent = `${(+e.target.value).toFixed(1)} s`; preview(+e.target.value); };
$("setup").onsubmit = async e => { e.preventDefault(); if (!busy) { await run(+$("start").value, +$("length").value); pace(); } };
$("live").onclick = async () => {
  if (busy) return;
  resetResult();
  say("Loading the street.");
  try {
    src = await open(await street(), "street");
  } catch { return say("The street didn't load. Reload the page to try again."); }
  await run(0, 10); pace();
};
$("stop").onclick = () => { if (job) job.stop = true; say("Stopping."); };
$("play").onclick = () => play();
$("seek").oninput = e => show(+e.target.value);
$("tilt").oninput = e => { autoTilt = false; tilt = +e.target.value; draw(); };
$("swap").onclick = () => { line.reverse(); changed("line"); };
$("limit").oninput = () => changed("area");
$("wide").oninput = $("deep").oninput = () => changed("ground");
for (const b of document.querySelectorAll("#tools button")) b.onclick = () => pick(b.dataset.tool);

// dragging sideways across the street tips it up into the map
let drag = null;
ink.onpointerdown = e => { drag = { x: e.clientX, from: tilt }; autoTilt = false; ink.setPointerCapture(e.pointerId); };
ink.onpointermove = e => { if (drag && ink.hasPointerCapture(e.pointerId)) { tilt = Math.min(1, Math.max(0, drag.from + (e.clientX - drag.x) / (ink.clientWidth * .5))); $("tilt").value = tilt; draw(); } };
ink.onpointerup = ink.onpointercancel = () => { drag = null; };

const resize = new ResizeObserver(() => { view = null; draw(); });
for (const id of ["stage", "intro", "count", "tools", "panel", "time"]) resize.observe($(id));
sample().catch(() => say("Choose a video to start."));

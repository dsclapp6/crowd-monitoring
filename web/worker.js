// Runs the two networks away from the page, so the page stays smooth. Pictures come in, boxes and density maps go out.
import { merge, tiles } from "./core.js";

const SIDE = 640;                                   // the person network always looks at a square this big
let ort, people, density, gpu = false;
const canvas = new OffscreenCanvas(SIDE, SIDE);
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const ask = { executionProviders: [], graphOptimizationLevel: "all" };

/** Download with progress. Kept in the browser's cache, so a second visit does not download again. */
async function get(url, onBytes) {
  const store = await caches.open("crowd-1").catch(() => null), hit = await store?.match(url);
  const res = hit ?? await fetch(url);
  if (!res.ok) throw new Error(`could not download ${url}`);
  const parts = [], reader = res.body.getReader();
  for (let r; !(r = await reader.read()).done;) { parts.push(r.value); onBytes(r.value.length); }
  const blob = new Blob(parts);
  if (!hit) await store?.put(url, new Response(blob)).catch(() => {});          // a full disk must not stop the tool
  return blob;
}

async function load({ cpuOnly, sizes }) {
  const adapter = cpuOnly ? null : await navigator.gpu?.requestAdapter().catch(() => null);
  gpu = !!adapter && !adapter.info?.isFallbackAdapter;
  const engine = gpu ? "webgpu" : "cpu", names = [`ort/${engine}.wasm.gz`, "models/people.onnx", "models/density.onnx"];
  let done = 0;
  const total = names.reduce((s, n) => s + sizes[n], 0);
  const [wasm, net, dens] = await Promise.all(names.map(n => get(n, b => postMessage({ type: "loading", share: Math.min(1, (done += b) / total) }))));
  ort = await import(`./ort/${engine}.js`);
  ort.env.wasm.wasmBinary = await new Response(wasm.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  ort.env.wasm.wasmPaths = { mjs: new URL(`ort/${engine}.glue.js`, import.meta.url).href };
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  ort.env.logLevel = "error";
  ask.executionProviders = [gpu ? "webgpu" : "wasm"];
  people = await ort.InferenceSession.create(await net.arrayBuffer(), ask);
  // the density network runs once a second, and its picture size varies: the processor handles that best
  density = await ort.InferenceSession.create(await dens.arrayBuffer(), { ...ask, executionProviders: ["wasm"] });
  postMessage({ type: "ready", gpu });
}

/** RGBA bytes -> the 3 x height x width numbers from 0 to 1 that the networks want. */
function tensor(data, w, h) {
  const n = w * h, x = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) { x[i] = data[j] / 255; x[n + i] = data[j + 1] / 255; x[2 * n + i] = data[j + 2] / 255; }
  return new ort.Tensor("float32", x, [1, 3, h, w]);
}

async function look(im, tile) {
  const [x0, y0, x1, y1] = tile, w = x1 - x0, h = y1 - y0, s = SIDE / Math.max(w, h);
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, SIDE, SIDE);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(im, x0, y0, w, h, 0, 0, w * s, h * s);
  const x = tensor(ctx.getImageData(0, 0, SIDE, SIDE).data, SIDE, SIDE), out = await people.run({ x });
  const p = out.person.data, b = out.box.data, boxes = [];
  for (let i = 0; i < p.length; i++) if (p[i] >= 0.1) {
    const [cx, cy, bw, bh] = [0, 1, 2, 3].map(k => b[4 * i + k] * SIDE / s);
    if (cx < w && cy < h) boxes.push([cx - bw / 2, cy - bh / 2, Math.min(w, cx + bw / 2), Math.min(h, cy + bh / 2), p[i]]);
  }
  x.dispose(); out.person.dispose(); out.box.dispose();
  return { tile, boxes };
}

async function estimate(im) {
  const s = Math.min(1, 1600 / Math.max(im.width, im.height)), w = Math.round(im.width * s), h = Math.round(im.height * s);
  const W = Math.ceil(w / 32) * 32, H = Math.ceil(h / 32) * 32, c = new OffscreenCanvas(W, H), g = c.getContext("2d");
  g.fillRect(0, 0, W, H);
  g.imageSmoothingQuality = "high";
  g.drawImage(im, 0, 0, w, h);
  const x = tensor(g.getImageData(0, 0, W, H).data, W, H), { people: out } = await density.run({ x });
  const [, rows, cols] = out.dims, data = Float32Array.from(out.data);
  x.dispose(); out.dispose();
  return { people: data, rows, cols, step: 16 / s };
}

let queue = Promise.resolve();                       // one job at a time
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      if (data.type === "load") return await load(data);
      const { im, n, tile, withDensity } = data, parts = [];
      for (const t of tiles(im.width, im.height, tile)) parts.push(await look(im, t));
      const boxes = merge(parts, im.width, im.height), dens = withDensity ? await estimate(im) : null;
      im.close();
      postMessage({ type: "found", n, boxes, dens });
    } catch (e) {
      postMessage({ type: "failed", n: data.n, text: String(e?.message ?? e) });
    }
  });
};

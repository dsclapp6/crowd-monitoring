// Called by web_check.py: boxes in on stdin, the website's answer out.
import fs from "node:fs";
import { Tracker, Floor, analyze, locate } from "./web/core.js";

const job = JSON.parse(fs.readFileSync(0, "utf8")), tracker = new Tracker(job.fps, job.conf);
const found = job.boxes.flatMap((boxes, n) => tracker.update(boxes).map(r => [n, ...r]));
const dense = new Map(job.dens.map(([n, rows, cols, people]) => [n, { rows, cols, people, step: 16 }]));
const place = locate(found, { fps: job.fps, w: job.w, h: job.h, floor: new Floor(job.H, job.middle) });
const got = analyze({ fps: job.fps, count: job.boxes.length, dense }, place, { line: job.line, area: job.area, limit: 0, density: job.density });
const count = way => got.crossings.filter(c => c.way === way).length;
process.stdout.write(JSON.stringify({ rows: got.rows, counts: { in: count("in"), out: count("out") },
  estimates: [...got.blocks.keys()].map(n => [n, got.frames[n].areaEstimate]) }));

// Checks the page's counting line on made-up walks:  node check-web.mjs
import assert from "node:assert/strict";
import { crossings, dwell } from "./web/tracks.js";

const line = [[50, 0], [50, 100]], walk = (...x) => ({ start: 10, at: x.flatMap((v) => [v, 50]) });
const ways = (...people) => crossings(people, line).map((c) => c.way);
assert.equal(ways(walk(10, 30, 70, 90)).length, 1);
assert.notDeepEqual(ways(walk(10, 90)), ways(walk(90, 10)));            // each direction is told apart
assert.equal(ways(walk(10, 48, 52, 49, 53, 48, 90)).length, 1);         // wavering on the line counts once
assert.equal(ways(walk(10, 48, 52, 49, 10)).length, 0);                 // turning back doesn't count
assert.equal(crossings([{ start: 0, at: [10, 200, 90, 200] }], line).length, 0);   // passing beyond its end
assert.equal(crossings([walk(10, 90)], line)[0].k, 11);
const d = dwell([walk(5, 5, 15)], [20, 100], 10, 10);
assert(Math.abs(d.time[5 * d.cols] - 0.2) < 1e-6 && Math.abs(d.time[5 * d.cols + 1] - 0.1) < 1e-6);
console.log("ok");

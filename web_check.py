"""Checks that the website's JavaScript does the same as the Python: both get the same stored boxes.
  python web_check.py            needs Node.js, and at least one finished run in out/ (see crowd.py)"""
import json
import subprocess
import sys

import numpy as np

from analytics import Analyzer, Floor
from concourse import concourse
from crowd import ROOT, density_estimates, get_fps, load_config, track
from join import clothes, join

def ask(job):
    done = subprocess.run(["node", ROOT / "web_check.mjs"], input=json.dumps(job), capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stderr)
    return json.loads(done.stdout)


worst = 0
for name in "pets", "mot20", "dense", "shibuya":
    saved = ROOT / f"out/{name}/raw.npz"
    if not saved.exists():
        print(f"{name}: no saved boxes, skipped")
        continue
    cfg = load_config(ROOT / f"configs/{name}.json")
    cfg |= {"anchor": [0.5, 1.0]}
    raw, fps, floor = dict(np.load(saved)), get_fps(cfg), Floor(cfg["floor"])
    first = int(raw["frames"][0])
    raw["frames"], raw["index"], raw["dens_t"] = raw["frames"] - first, raw["index"] - first, raw["dens_t"] - first
    rows = track(raw, cfg, fps, floor)
    x0, y0, x1, y1 = floor.area
    mid_left, mid_right = [x0, (y0 + y1) / 2], [x1, (y0 + y1) / 2]
    line, zone = (cfg["lines"] or [{"name": "middle", "a": mid_left, "b": mid_right}])[0], next(z for z in cfg["zones"] if len(z["polygon"]) > 2)
    an = Analyzer(floor.area, [], [line])
    for n in raw["frames"]:
        now = rows[(rows[:, 0] == n) & np.isfinite(rows[:, 7])]
        an.step(n / fps, now[:, 1], now[:, 7:9])
    est = density_estimates(raw, rows, {**cfg, "zones": [zone]}, floor)
    mid = floor.to_image([[(x0 + x1) / 2, (y0 + y1) / 2]])[0].tolist()
    job = {"fps": fps, "h": int(raw["shape"][0]), "w": int(raw["shape"][1]), "conf": cfg["conf"], "H": floor.H.tolist(), "middle": mid,
           "line": floor.to_image([line["a"], line["b"]]).tolist(), "area": floor.to_image(zone["polygon"]).tolist(), "density": cfg["density"],
           "boxes": [np.round(raw["dets"][raw["index"] == n].astype(float), 6).tolist() for n in raw["frames"]],
           "dens": [[int(n), d.shape[0], d.shape[1], d.ravel().astype(float).tolist()] for n, d in zip(raw["dens_t"], raw["dens"])]}
    js = ask(job)
    theirs = np.array(js["rows"], float)                               # null becomes nan
    order = lambda r: r[np.lexsort((r[:, 2], r[:, 1], r[:, 0]))]
    a, b = order(rows), order(theirs)
    same = len(a) == len(b) and (a[:, :2] == b[:, :2]).all()
    apart = np.nanmax(abs(a[:, 2:] - b[:, 2:])) if same else np.inf
    shown = dict(js["estimates"])                                      # the page holds each estimate until the next one
    estimates = max((abs(e[1][zone["name"]] - shown.get(n, np.inf)) for n, e in est.items()), default=0)
    print(f"{name}: {len(a)} / {len(b)} rows, {len(np.unique(a[:, 1]))} / {len(np.unique(b[:, 1]))} people, "
          f"largest difference {apart:.1e}, crossings {an.counts[line['name']]} / {js['counts']}, area estimate off by {estimates:.1e}")
    worst = max(worst, apart, estimates, 0 if an.counts[line["name"]] == js["counts"] else np.inf)

rng = np.random.default_rng(0)
im = rng.integers(0, 256, (90, 60, 3), np.uint8)
im[:, 30:] = im[:, 30:] // 40 * 40                      # flat colors and exact ties too
boxes = [[3.3, 2.5, 40.5, 88.1], [30, 5, 58, 70], [-10, -5, 20, 50], [50, 60, 80, 120], [5, 5, 8, 9]]
for seed in range(3):
    rows, looks, _ = concourse(seed)
    get = lambda known: join(rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2], rows[:, 3:5], rows[:, 5], known)
    js = ask({"join": {"rows": rows.tolist(), "looks": [[f"{c} {k}", v.tolist()] for (c, k), v in looks.items()],
                       "picture": {"w": 60, "h": 90, "rgba": np.dstack([im[..., ::-1], np.full(im.shape[:2], 255, np.uint8)]).ravel().tolist(), "boxes": boxes}}})
    same = (get(looks) == js["who"]).all() and (get({}) == js["motion"]).all()
    colors = max(np.inf if (a is None) != (b is None) else 0 if a is None else abs(a - b).max() for a, b in ((clothes(im, b), l) for b, l in zip(boxes, js["looks"])))
    print(f"joined cameras, hall {seed}: {len(rows)} sightings, {len(set(js['who']))} people, {'same numbers' if same else 'NUMBERS DIFFER'}, clothing off by {colors:.1e}")
    worst = max(worst, colors, 0 if same else np.inf)
assert worst < 0.01, "the website and the Python disagree"
print("the website and the Python agree")

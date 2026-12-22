"""Checks the settings, floor mapping, tracker, ID repair, face blur, density switch, counting, joining cameras and every alert on made-up tracks and pictures, including cases that must stay quiet.
These prove the rules do what they say. They say nothing about accuracy on real video; evaluate.py measures that."""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

import crowd
import evaluate
from analytics import Analyzer, Floor, stitch
from concourse import concourse
from detector import Detector, tiles
from join import agreement, handovers, join
from render import blur_heads, find_faces
from tracker import Tracker

AREA, FPS, BOX = [0, 0, 20, 20], 10, [[5, 5], [15, 5], [15, 15], [5, 15]]
rng = np.random.default_rng(0)


def play(paths, zone=None, lines=(), estimate=None, noise=0.03):
    """paths: {id: function(t) -> (x, y) or None when hidden}. Returns the analyzer after the run."""
    an = Analyzer(AREA, [{"name": "Z", "polygon": BOX, **zone}] if zone else [], lines)
    for n in range(int(play.seconds * FPS)):
        t = n / FPS
        now = {i: p(t) for i, p in paths.items()}
        now = {i: p for i, p in now.items() if p is not None}
        xy = np.array(list(now.values()), float).reshape(-1, 2)
        an.step(t, list(now), xy + rng.normal(0, noise, xy.shape), estimate)
    return an


def kinds(an):
    return [(a["kind"], a["id"]) for a in an.alerts]


def walk(x, y, vx, vy, start=0.0):
    return lambda t: (x + vx * (t - start), y + vy * (t - start)) if t >= start else None


def check(name, ok):
    print("ok  " if ok else "FAIL", name)
    check.failed += not ok


check.failed, play.seconds = 0, 20

# --- floor mapping
img, flo = [[100, 400], [540, 400], [420, 150], [220, 150]], [[0, 10], [10, 10], [10, 0], [0, 0]]
floor = Floor({"image_points": img, "floor_points": flo, "area": [0, 0, 10, 10]})
check("map: the four given points land where they should", np.allclose(floor.to_floor(img), flo, atol=1e-6))
p = rng.uniform(0, 10, (50, 2))
check("map: floor -> picture -> floor returns the same point", np.allclose(floor.to_floor(floor.to_image(p)), p, atol=1e-6))
check("map: middle of the picture quad is not the middle of the floor (perspective)", abs(floor.to_floor([[320, 275]])[0, 1] - 5) > 1)
check("map: a pixel above the horizon has no floor position", np.isnan(floor.to_floor([[320, -2000]])).all())
try:
    Floor({"image_points": img[:3], "floor_points": flo[:3], "area": AREA})
    check("map: three points are refused", False)
except ValueError:
    check("map: three points are refused", True)

# --- ID repair
f = np.r_[0:30, 45:75, 45:75]
ids = np.r_[[1] * 30, [2] * 30, [3] * 30]
xy = np.c_[np.r_[0:30, 45:75, 45:75] * 0.13, np.r_[[5.0] * 60, [12.0] * 30]]
fixed = stitch(f, ids, xy, FPS)
check("repair: hidden for 1.5 s and back on course keeps the ID", set(fixed[30:60]) == {1})
check("repair: someone else appearing 7 m away keeps their own ID", set(fixed[60:]) == {3})
alone = np.r_[0:30, 60:90]                              # rows of the first and the far person
check("repair: nobody but someone 7 m away is not joined", len(set(stitch(f[alone], ids[alone], xy[alone], FPS))) == 2)
check("repair: hidden for 2.5 s while walking on keeps the ID", len(set(stitch(np.r_[0:30, 54:84], np.r_[[1] * 30, [2] * 30], np.c_[np.r_[0:30, 54:84] * 0.13, [5.0] * 60], FPS))) == 1)
check("repair: too long a gap is not joined", len(set(stitch(np.r_[0:30, 90:120], np.r_[[1] * 30, [2] * 30], np.c_[np.r_[0:30, 90:120] * 0.13, [5.0] * 60], FPS))) == 2)
check("repair: two people seen together are never joined", len(set(stitch(np.r_[0:30, 20:50], np.r_[[1] * 30, [2] * 30], np.full((60, 2), 5.0), FPS))) == 2)
three = stitch(np.r_[0:20, 30:50, 60:80], np.r_[[7] * 20, [8] * 20, [9] * 20], np.c_[np.r_[0:20, 30:50, 60:80] * 0.13, [5.0] * 60], FPS)
check("repair: two gaps in a row still give one ID", set(three) == {7})

# --- tracker: boxes 40 wide and 100 tall, at 25 frames a second


def boxes_at(*spots, conf=0.9):
    return np.array([[x - 20, y - 50, x + 20, y + 50, conf] for x, y in spots], float).reshape(-1, 5)


def follow(frames):
    tr = Tracker(25)
    return [tr.update(f) for f in frames]


out = follow([boxes_at((100 + 4 * n, 200), (500 - 4 * n, 230)) for n in range(100)])
who = lambda o, x: int(o[np.argmin(abs(o[:, 0] + 20 - x)), 4])
check("tracker: two people passing each other keep their own IDs", who(out[0], 100) == who(out[-1], 496) and who(out[0], 500) == who(out[-1], 104))
check("tracker: every box gets exactly one ID, none twice", all(len(o) == 2 and len(set(o[:, 4])) == 2 for o in out))
out = follow([boxes_at((100 + 4 * n, 200)) if not 40 <= n < 65 else boxes_at() for n in range(100)])
check("tracker: hidden for one second and back keeps the ID", out[0][0, 4] == out[-1][0, 4])
out = follow([boxes_at((100, 200)) if n < 20 or n >= 120 else boxes_at() for n in range(130)])
check("tracker: gone for four seconds is a new ID", out[0][0, 4] != out[-1][0, 4])
out = follow([boxes_at((100 + 4 * n, 200), conf=0.9 if n < 30 else 0.15) for n in range(60)])
check("tracker: a doubtful box still continues a known person", len(out[-1]) == 1 and out[-1][0, 4] == out[0][0, 4])
check("tracker: doubtful boxes alone never start one", not any(len(o) for o in follow([boxes_at((100, 200), conf=0.15)] * 30)))

one = Tracker(25)
one.update(boxes_at((100, 200)))
check("tracker: the same box is paired", len(one.pair(np.array([0]), boxes_at((100, 200)), 0.4)[0]) == 1)
check("tracker: a box half as tall is not the same person", len(one.pair(np.array([0]), np.array([[80, 150, 120, 205, 0.9]]), 0.45)[0]) == 0)
check("tracker: a box with the head far from the guess is not the same person", len(one.pair(np.array([0]), boxes_at((100, 240)), 0.4)[0]) == 0)

# --- cutting a picture into tiles
parts = tiles(1920, 1080, 640)
cover = np.zeros((1080, 1920), bool)
for x0, y0, x1, y1 in parts:
    cover[y0:y1, x0:x1] = True
check("tiles: cover the whole picture and stay inside it", cover.all() and all(x1 <= 1920 and y1 <= 1080 for *_, x1, y1 in parts))
check("tiles: neighbours overlap by at least a quarter", all(b - a <= 480 for a, b in zip(sorted({p[0] for p in parts}), sorted({p[0] for p in parts})[1:])))

eye = Detector.__new__(Detector)                        # the real cutting and joining, with a stand-in network that finds one white spot
eye.tile = 640
eye.part = lambda im, conf: np.array([[*np.argwhere(im[..., 0] == 255)[0][::-1], *np.argwhere(im[..., 0] == 255)[-1][::-1] + 1, 0.9]]) if (im == 255).any() else np.zeros((0, 5))
spot = np.zeros((1080, 1920, 3), np.uint8)
spot[700:760, 1500:1530] = 255
check("tiles: a person found in a tile lands in the right place, once", np.allclose(eye(spot), [[1500, 700, 1530, 760, 0.9]]))

# --- face blur
im = rng.integers(0, 255, (400, 400, 3), np.uint8)
soft = blur_heads(im, np.array([[100, 100, 180, 300, 0.1]]), [(300, 300, 30, 40)])
check("blur: head of a doubtful box and a found face are blurred, the rest is untouched",
      soft[115:125, 135:145].std() < 0.6 * im[115:125, 135:145].std() and soft[315:325, 310:320].std() < 0.6 * im[315:325, 310:320].std() and (soft[:90] == im[:90]).all())

near = lambda a, b, at: np.abs(cv2.Laplacian(a[at], cv2.CV_32F)).mean() < 0.6 * np.abs(cv2.Laplacian(b[at], cv2.CV_32F)).mean()     # clearly less detail in a than in b
with tempfile.TemporaryDirectory() as tmp:
    # the whole path from pictures to finished video. One head has a box except in frame 5; one face is found in frame 2 only.
    tmp, seen = Path(tmp), {}
    (tmp / "in").mkdir()
    for n in range(10):
        cv2.imwrite(str(tmp / f"in/{n:03d}.jpg"), cv2.resize(rng.integers(0, 255, (60, 80, 3), np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST))
    setup = {"video": str(tmp / "in"), "fps": 10, "density": "off", "floor": {"H": np.diag([1 / 32, 1 / 24, 1]).tolist(), "area": [0, 0, 10, 10]}}
    at = np.array([n for n in range(10) if n != 5])
    raw = {"frames": np.arange(10), "index": at, "dets": np.tile([40.0, 60, 100, 220, 0.9], (9, 1)), "dens_t": np.zeros(0), "dens": np.zeros((0, 15, 20)), "shape": np.array([240, 320])}
    calls, real = iter(range(10**6)), crowd.find_faces
    crowd.find_faces = lambda im: np.array([[220.0, 60, 40, 50]]) if next(calls) == 2 else np.zeros((0, 4))
    for name, more in {"default": {}, "off": {"blur": False}}.items():
        (tmp / f"{name}.json").write_text(json.dumps({**setup, **more}))
        with contextlib.redirect_stdout(io.StringIO()):
            crowd.run(crowd.load_config(tmp / f"{name}.json"), raw, tmp)
        cap = cv2.VideoCapture(str(tmp / "annotated.mp4"))
        seen[name] = [cap.read()[1] for _ in range(10)]
    crowd.find_faces = real
    k = 810 / 240
    part = lambda x0, y0, x1, y1: (slice(int(y0 * k), int(y1 * k)), slice(int(x0 * k), int(x1 * k)))
    head, face, wall = part(62, 66, 78, 84), part(230, 72, 250, 98), part(150, 150, 200, 220)
    pairs = list(zip(seen["default"], seen["off"]))
    check("blur: in the finished video the head is blurred in every frame, also where its box was missed", all(near(a, b, head) for a, b in pairs))
    check("blur: in the finished video a found face is blurred, up to 0.3 s before and after", all(near(a, b, face) for a, b in pairs[:6]))
    check("blur: the rest of the finished video keeps its detail", not any(near(a, b, wall) for a, b in pairs) and not near(*pairs[8], face))

clip = {"video": "data/demo/shibuya.webm", "start": 525, "end": 528}
if (crowd.ROOT / clip["video"]).exists() and (crowd.ROOT / "models/yunet.onnx").exists():
    none = {"dets": np.zeros((0, 5)), "index": np.zeros(0)}
    ims = [im for _, im in crowd.frames(clip)]
    spots = [[(slice(int(y), int(y + h) + 1), slice(int(x), int(x + w) + 1)) for x, y, w, h in find_faces(im).clip(0)] for im in ims]
    soft = [im for _, im in crowd.blurred(clip, none, 25)]
    check(f"blur: every face found in three real frames ({sum(map(len, spots))}) is blurred", min(map(len, spots)) > 0 and all(near(a, b, at) for a, b, f in zip(soft, ims, spots) for at in f))
else:
    print("skip blur on real faces: run get_data.py first")

# --- settings
with tempfile.TemporaryDirectory() as tmp:
    def refused(change, *words):
        """Does this config stop with one line that has these words in it?"""
        f = Path(tmp) / "c.json"
        f.write_text(change if isinstance(change, str) else json.dumps({"video": "x.mp4", **change}))
        try:
            crowd.load_config(f)
        except SystemExit as e:
            return all(w in str(e) for w in words)
        return not words

    zone = {"name": "Z", "polygon": BOX}
    check("settings: a correct zone is accepted", refused({"zones": [{**zone, "max_people": 4, "hold": 1}]}))
    check("settings: a misspelled limit is refused, with the right name", refused({"zones": [{**zone, "max_peple": 4}]}, "max_peple", "max_people"))
    check("settings: misspelled names elsewhere are refused", refused({"tiel": 640}, "'tile'") and refused({"lines": [{"name": "L", "a": [0, 0], "B": [1, 1], "b": [1, 1]}]}, "unknown", "'B'"))
    check("settings: a helper without its alert is refused", refused({"zones": [{**zone, "hold": 3}]}, "does nothing without"))
    check("settings: an area without a name is refused", refused({"zones": [{"polygon": BOX}]}, "missing 'name'"))
    check("settings: three floor points are refused", refused({"floor": {"image_points": img[:3], "floor_points": flo[:3], "area": AREA}}, "at least 4"))
    check("settings: blur written as text is refused", refused({"blur": "false"}, "'blur'", "true or false") and refused({"blur": 0}, "'blur'"))
    check("settings: a negative limit is refused", refused({"zones": [{**zone, "max_people": -1}]}, "'max_people'", "0 or more"))
    check("settings: an area with two corners is refused", refused({"zones": [{**zone, "polygon": BOX[:2]}]}, "'polygon'", "three corners"))
    wrong = {"config": {"video": 5, "name": "", "fps": "25", "start": -1, "end": 1.5, "roi": [9, 0, 1, 5], "tile": 640.5, "imgsz": 0, "conf": 2, "model": None, "anchor": [0.5],
                        "density": "yes", "blur": "true", "floor": [], "lines": {}, "zones": "all"},
             "floor": {"area": [0, 0, 5], "image_points": [[1, 2], [3]], "floor_points": 4, "H": [[1, 0, 0], [0, 1, 0]]},
             "lines": {"name": 1, "a": "0,0", "b": [1, True]},
             "zones": {"name": None, "polygon": [[0, 0], [1, 1], [2, 2]], "max_people": True, "max_density": float("nan"), "hold": "3", "restricted": 1, "loiter_seconds": 0,
                       "loiter_radius": -1, "flow": [0, 0], "run_speed": "fast", "min_people": 0}}
    check("settings: each one has a wrong value to try", all(set(wrong[s]) == {*must, *may} for s, (must, may) in crowd.SETTINGS.items()))
    good = {"floor": {"area": AREA, "H": np.eye(3).tolist()}, "lines": {"name": "L", "a": [0, 0], "b": [1, 1]}, "zones": zone}
    slipped = [k for s, bad in wrong.items() for k, v in bad.items()
               if not refused({k: v} if s == "config" else {s: {**good[s], k: v}} if s == "floor" else {s: [{**good[s], k: v}]}, f"'{k}' should be")]
    check(f"settings: every one is refused with the wrong kind of value {slipped or ''}", not slipped)
    check("settings: a part of the picture is refused with a minus or a fraction", all(refused({"roi": r}, "'roi' should be") for r in ([-5, 0, 9, 9], [0.5, 0, 9, 9])))
    check("settings: a list where an area belongs is refused", refused({"zones": [[0, 0]]}, "curly brackets") and refused("[]", "curly brackets"))
    check("settings: every config that comes with the project is accepted", all(crowd.load_config(f) for f in (crowd.ROOT / "configs").glob("*.json")))
    check("settings: broken JSON is refused", refused("{oops", "not valid JSON"))

    cfg = {"name": "t", "video": "x", "model": "m", "imgsz": 640}
    runs, kept = [], (evaluate.OUT, evaluate.detect, evaluate.get_fps)
    evaluate.OUT, evaluate.get_fps = Path(tmp) / "out/eval", lambda c: 25
    evaluate.OUT.mkdir(parents=True)
    evaluate.detect = lambda c, fps: runs.append(c) or {"made_with": np.array(crowd.made_with(c))}
    with contextlib.redirect_stdout(io.StringIO()):
        for tile in (None, None, 640, 640):
            evaluate.cached({**cfg, "tile": tile}, "t")
    evaluate.OUT, evaluate.detect, evaluate.get_fps = kept
    check("settings: saved boxes are reused only with the settings that made them", [c["tile"] for c in runs] == [None, 640])

# --- feet and density, on a floor where a person 100 pixels tall stands anywhere
low = np.array([[0, i, 0, 100 + i, 40, 200 + i + i * 0.2, 0.9] for i in range(200)])      # height = 100 plus a bit more further down
one = np.array([[n, 999, 0, 150, 40, 260 if n else 200, 0.9] for n in range(4)])          # in frame 0 the legs are hidden
y = crowd.feet(np.r_[low, one], 1000)
check("feet: hidden legs are added back, whole people stay", np.allclose(y, np.r_[low[:, 5], [260] * 4], atol=3))

flat = Floor({"H": np.diag([1 / 32, 1 / 32, 1]).tolist(), "area": [0, 0, 20, 20]})
dens = np.zeros((40, 40))
dens[10, 10:20] = 8                                                                       # 80 heads at row 168
cfg = {"anchor": [0.5, 1], "density": "auto", "zones": [{"name": "feet", "polygon": [[4, 7], [12, 7], [12, 11], [4, 11]]}]}
est = lambda boxed, d=dens: crowd.density_estimates({"dens": [d], "dens_t": [0], "shape": (640, 640)}, low[:boxed], cfg, flat)
check("density: 80 estimated and 50 boxed, the estimate takes over", list(est(50)) == [0] and abs(est(50)[0][0] - 80) < 1e-6)
check("density: 80 estimated and 75 boxed, the boxes stay", not est(75))
check("density: under 60 people the boxes stay", not est(20, dens / 2))
check("density: people are placed at their feet, not their heads", abs(est(50)[0][1]["feet"] - 80) < 1e-6)

# --- counting
gate = [{"name": "gate", "a": [0, 10], "b": [20, 10]}]
an = play({1: walk(5, 5, 0, 1), 2: walk(9, 15, 0, -1), 3: walk(12, 5, 0, 1)}, lines=gate)
check("count: two one way, one the other", an.counts["gate"] == {"in": 2, "out": 1})
check("count: standing on the line and swaying counts nothing", play({1: lambda t: (5, 10 + 0.1 * np.sin(5 * t))}, lines=gate, noise=0.02).counts["gate"] == {"in": 0, "out": 0})
short = [{"name": "gate", "a": [0, 10], "b": [4, 10]}]
check("count: walking past the end of the line counts nothing", play({1: walk(9, 5, 0, 1)}, lines=short).counts["gate"] == {"in": 0, "out": 0})
check("count: hidden while crossing still counts once", play({1: lambda t: None if 4 < t < 6 else (5, 5 + t)}, lines=gate).counts["gate"] == {"in": 1, "out": 0})
check("count: thrown over the line for 0.3 s by a bad box counts nothing", play({1: lambda t: (5, 11 if 5 <= t < 5.3 else 9)}, lines=gate).counts["gate"] == {"in": 0, "out": 0})
check("count: thrown over the line for half a second, then straight back, counts nothing", play({1: lambda t: (5, 11 if 5 <= t < 5.49 else 9)}, lines=gate).counts["gate"] == {"in": 0, "out": 0})
check("count: there and back is one in, one out", play({1: lambda t: (5, 5 + min(t, 20 - t))}, lines=gate).counts["gate"] == {"in": 1, "out": 1})

# --- overcrowding
crowd = {i: (lambda t, i=i: (6 + i % 5 * 1.5, 6 + i // 5 * 1.5)) for i in range(20)}
check("overcrowding: 20 people with a limit of 15 alerts once", kinds(play(crowd, {"max_people": 15})) == [("overcrowding", None)])
check("overcrowding: density limit works in people per m2", kinds(play(crowd, {"max_density": 0.15})) == [("overcrowding", None)])
small = {"polygon": [[5, 5], [13, 5], [13, 11], [5, 11]]}                                 # 48 m2 with all 20 people in it: 0.42 per m2
check("overcrowding: density uses the size of the marked area", kinds(play(crowd, {**small, "max_density": 0.35})) == [("overcrowding", None)] and not play(crowd, {**small, "max_density": 0.5}).alerts)
check("overcrowding: exactly at the limit is quiet", not play(crowd, {"max_people": 20}).alerts)
check("overcrowding: a one-second spike is quiet", not play({i: (lambda t, p=p: p(t) if 5 < t < 6 else None) for i, p in crowd.items()}, {"max_people": 15}).alerts)
check("overcrowding: a crowd outside the zone is quiet", not play({i: (lambda t, i=i: (1 + i % 4 * .5, 1 + i // 4 * .5)) for i in range(20)}, {"max_people": 15}).alerts)
an = play({1: crowd[0]}, {"max_people": 15}, estimate={"Z": 60.0})
check("overcrowding: density estimate alerts and is labelled an estimate", len(an.alerts) == 1 and "density estimate" in an.alerts[0]["text"] and "~60" in an.alerts[0]["text"])

# --- restricted entry
check("restricted: walking in alerts once, with the ID", kinds(play({4: walk(0, 10, 1, 0)}, {"restricted": True})) == [("restricted", 4)])
check("restricted: walking past outside is quiet", not play({4: walk(0, 3, 1, 0)}, {"restricted": True}).alerts)
check("restricted: clipping the edge for 0.2 s is quiet", not play({4: lambda t: (10, 5.5 if 5 <= t < 5.2 else 4)}, {"restricted": True}).alerts)
check("restricted: coming back much later alerts again", len(play({4: lambda t: (10, 8 if t < 3 or t > 14 else 2)}, {"restricted": True}).alerts) == 2)

# --- loitering
LOITER = {"loiter_seconds": 10, "loiter_radius": 1.5}
check("loitering: standing still alerts once", kinds(play({1: lambda t: (10, 10)}, LOITER)) == [("loitering", 1)])
check("loitering: pacing within the radius alerts", kinds(play({1: lambda t: (10 + 0.6 * np.sin(t), 10)}, LOITER)) == [("loitering", 1)])
play.seconds = 12     # short enough that the clock must survive the gap
check("loitering: standing but hidden for 3 s still alerts", kinds(play({1: lambda t: None if 4 < t < 7 else (10, 10)}, LOITER)) == [("loitering", 1)])
play.seconds = 20
check("loitering: strolling slowly through is quiet", not play({1: walk(5, 10, 0.4, 0)}, LOITER).alerts)
check("loitering: standing 8 s then leaving is quiet", not play({1: lambda t: (10 + max(0, t - 8) * 1.2, 10)}, LOITER).alerts)
check("loitering: standing outside the zone is quiet", not play({1: lambda t: (2, 2)}, LOITER).alerts)

# --- against the flow
play.seconds = 40
stream = {i: (lambda t, i=i: (5 + (t * 1.2 + i * 1.0) % 10, 6 + i % 8)) for i in range(10)}
# each lap of the stream is a new person, so nobody jumps back across the zone
stream = {(i * 100 + lap): (lambda t, i=i, lap=lap: (5 + (t * 1.2 + i) % 10, 6 + i % 8) if int((t * 1.2 + i) // 10) == lap else None) for i in range(10) for lap in range(7)}
back = walk(15, 10.5, -1.2, 0, 25)
check("against flow: learned flow, one person going back alerts", kinds(play({**stream, 9999: back}, {"flow": "auto"})) == [("against_flow", 9999)])
check("against flow: everyone going the same way is quiet", not play(stream, {"flow": "auto"}).alerts)
check("against flow: crossing sideways is quiet", not play({**stream, 9999: walk(10, 5, 0, 1.2, 25)}, {"flow": "auto"}).alerts)
two_way = {i + 5000: (lambda t, p=p: None if p(t) is None else (20 - p(t)[0], p(t)[1] + .5)) for i, p in stream.items()}
check("against flow: a two-way street is quiet", not play({**stream, **two_way}, {"flow": "auto"}).alerts)
check("against flow: standing in the stream is quiet", not play({**stream, 9999: lambda t: (10, 10.5)}, {"flow": "auto"}).alerts)
play.seconds = 8
check("against flow: fixed direction works without learning", kinds(play({1: walk(14, 10, -1.2, 0)}, {"flow": [1, 0]})) == [("against_flow", 1)])

# --- sudden dispersal
play.seconds = 16
RUN = {"run_speed": 2.0}


def group(then, n=8):
    """n people milling slowly around the middle until t=10, then moving by then(angle) m/s."""
    def person(i):
        a = 2 * np.pi * i / n
        return lambda t: np.array([10 + np.cos(a), 10 + np.sin(a)]) + 0.3 * np.sin(t / 2 + i) + max(0, t - 10) * np.array(then(a))
    return {i: person(i) for i in range(n)}


an = play(group(lambda a: (3.5 * np.cos(a), 3.5 * np.sin(a))), RUN)
check("dispersal: a still group scattering alerts once", kinds(an) == [("dispersal", None)] and "scattering" in an.alerts[0]["text"])
an = play(group(lambda a: (3.5, 0)), RUN)
check("dispersal: a group bolting one way alerts too", kinds(an) == [("dispersal", None)] and "one direction" in an.alerts[0]["text"])
check("dispersal: a group walking off is quiet", not play(group(lambda a: (1.2 * np.cos(a), 1.2 * np.sin(a))), RUN).alerts)
check("dispersal: one runner in a calm group is quiet", not play({**group(lambda a: (0, 0)), 99: walk(4, 10, 3.5, 0, 10)}, RUN).alerts)
check("dispersal: joggers who were always fast are quiet", not play({i: (lambda t, i=i: (10 + 4 * np.cos(.7 * t + i), 10 + 4 * np.sin(.7 * t + i))) for i in range(6)}, RUN).alerts)
check("dispersal: two people running is too few to call", not play(group(lambda a: (3.5 * np.cos(a), 3.5 * np.sin(a)), n=2), RUN).alerts)

# --- flow and bottlenecks
play.seconds = 60


def squeeze(i):
    """Walk right at 1.5 m/s, but at 0.3 m/s for the two metres before x = 10."""
    start = i * 3.0
    return lambda t: None if t < start else (lambda s: (1.5 * s if 1.5 * s < 8 else 8 + 0.3 * (s - 8 / 1.5) if s < 12 else 10 + 1.5 * (s - 12), 10.5))(t - start)


an = play({i: squeeze(i) for i in range(16)})
check("flow: main direction found (0 degrees, one way)", (an.flow_summary()["heading_deg"] + 10) % 360 < 20 and an.flow_summary()["one_way"] > 0.9)
spots = an.bottlenecks()
check("bottleneck: found where people slow down, and only there", bool(spots) and all(8 <= b["x"] <= 10 for b in spots))
check("bottleneck: four slow people are too few to call", not play({i: squeeze(i) for i in range(4)}).bottlenecks())
check("bottleneck: even walking has none", not play({i: walk(0, 10.5, 1.2, 0, i * 3.0) for i in range(16)}).bottlenecks())
cross = {**{i: walk(0, 10.5, 1.2, 0, i * 3.0) for i in range(16)}, **{i + 50: walk(10.5, 0, 0, 1.2, i * 3.0 + 1.5) for i in range(16)},
         **{i + 90: walk(0.5, 0.5, 0.85, 0.85, i * 3.0 + 0.7) for i in range(16)}}
check("bottleneck: three streams crossing at normal speed is none", not play(cross).bottlenecks())

# --- several cameras
RNG = np.random.default_rng(0)
RED, BLUE = np.eye(4)[0], np.eye(4)[1]


def cameras(people, views, looks=None, noise=0.15, seconds=30, step=0.2):
    """people: {name: place at t}. views: {camera: (x0, x1)}, the strip of floor it sees. Returns true and joined numbers."""
    rows, truth, last = [], [], {}
    for t in np.arange(0, seconds, step):
        for name, place in people.items():
            for c, (x0, x1) in views.items():
                p = place(t)
                if p is None or not x0 <= p[0] <= x1:
                    continue
                if (c, name) not in last or t - last[c, name][0] > 1:           # back in this view: a new track
                    last[c, name] = [t, len(rows)]
                last[c, name][0] = t
                rows.append([c, last[c, name][1], t, *(np.array(p) + RNG.normal(0, noise, 2)), noise])
                truth.append(name)
    r = np.array(rows)
    look = {(int(c), int(k)): looks[truth[int(k)]] for c, k in r[:, :2]} if looks else {}
    return np.array(truth), join(r[:, 0].astype(int), r[:, 1].astype(int), r[:, 2], r[:, 3:5], r[:, 5], look), r


def right(truth, got):
    """Every person has one number, and every number one person."""
    return len(set(zip(truth, got))) == len(set(truth)) == len(set(got))


A, B, C = {1: (0, 11), 2: (9, 20)}, {1: (0, 8), 2: (12, 20)}, {1: (0, 8), 2: (6, 14), 3: (12, 20)}
row = {i: walk(0, 2 + 2 * i, 1.0, 0, i) for i in range(5)}
check("cameras: five people keep their numbers from one view to the next", right(*cameras(row, A)[:2]))
check("cameras: numbers last through three views in a row", right(*cameras(row, C)[:2]))
check("cameras: two people crossing in the overlap are not swapped", right(*cameras({1: walk(2, 5, 1.0, 0), 2: walk(18, 5.8, -1.0, 0)}, A)[:2]))
check("cameras: a gap between the views is bridged", right(*cameras(row, B)[:2]))
two = {1: walk(4, 5, 1.0, 0), 2: walk(4, 5.6, 1.0, 0)}
swap = {1: lambda t: walk(4, 5, 1.0, 0)(t) if t < 6 else (4 + t, 5.6), 2: lambda t: walk(4, 5.6, 1.0, 0)(t) if t < 6 else (4 + t, 5)}
check("cameras: clothing settles who is who after a gap", right(*cameras(swap, B, {1: RED, 2: BLUE})[:2]))
check("cameras: different clothing is not joined across a gap", len(set(cameras({1: lambda t: (t, 5) if t < 8 else None, 2: lambda t: (t, 5) if t > 12 else None}, B, {1: RED, 2: BLUE})[1])) == 2)
check("cameras: nobody crosses a gap faster than they can walk", len(set(cameras({1: lambda t: (t, 5) if t < 8 else None, 2: lambda t: (19, 5) if t > 9 else None}, B, {1: RED, 2: RED})[1])) == 2)
check("cameras: two people in one view are never joined", len(set(cameras({1: lambda t: (5, 5), 2: lambda t: (5.2, 5)}, {1: (0, 20)})[1])) == 2)
truth, got, r = cameras(row, A)
mix = RNG.permutation(len(r))
check("cameras: the order of the rows does not matter", (join(r[mix, 0].astype(int), r[mix, 1].astype(int), r[mix, 2], r[mix, 3:5], r[mix, 5], {}) == got[mix]).all())
halls = []
for seed in range(3):
    r, look, truth = concourse(seed)
    halls.append([agreement(truth, join(r[:, 0].astype(int), r[:, 1].astype(int), r[:, 2], r[:, 3:5], r[:, 5], known)) for known in (look, {})])
check("cameras: a busy made-up hall keeps over 92% of sightings under the right number", min(a for a, _ in halls) > 0.92)
check("cameras: clothing helps on average", np.mean([a - b for a, b in halls]) > 0.01)
cam, when, who = np.array([1, 1, 2, 2, 1, 3]), np.array([0., 1, 1.2, 2, 9, 9.5]), np.zeros(6, int)
check("handovers: all kept when the number never changes", handovers(cam, when, who, np.ones(6, int)) == (3, 3))
check("handovers: a new number in one camera costs the way in and the way out", handovers(cam, when, who, np.array([1, 1, 2, 2, 1, 1])) == (1, 3))
check("handovers: only those across a blind gap when asked", handovers(cam, when, who, np.array([1, 1, 2, 2, 1, 1]), apart=1.0) == (0, 1))
check("handovers: coming back to the same camera is none", handovers(np.ones(2, int), np.array([0., 9]), who[:2], np.array([1, 2])) == (0, 0))
check("handovers: the made-up halls keep over 85%", handovers(r[:, 0].astype(int), r[:, 2], truth, join(r[:, 0].astype(int), r[:, 1].astype(int), r[:, 2], r[:, 3:5], r[:, 5], look))[0] > 0.85 * handovers(r[:, 0].astype(int), r[:, 2], truth, truth)[1])
check("cameras: no sightings, no people", len(join(*[np.zeros(0)] * 3, np.zeros((0, 2)), np.zeros(0), {})) == 0)

print(f"\n{check.failed} failed" if check.failed else "\nall checks passed")
raise SystemExit(bool(check.failed))

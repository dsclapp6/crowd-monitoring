"""Checks the floor mapping, tracker, ID repair, face blur, counting and every alert on made-up tracks, including cases that must stay quiet.
These prove the rules do what they say. They say nothing about accuracy on real video; evaluate.py measures that."""
import numpy as np

from analytics import Analyzer, Floor, stitch
from detector import tiles
from render import blur_heads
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

# --- cutting a picture into tiles
parts = tiles(1920, 1080, 640)
cover = np.zeros((1080, 1920), bool)
for x0, y0, x1, y1 in parts:
    cover[y0:y1, x0:x1] = True
check("tiles: cover the whole picture and stay inside it", cover.all() and all(x1 <= 1920 and y1 <= 1080 for *_, x1, y1 in parts))
check("tiles: neighbours overlap by at least a quarter", all(b - a <= 480 for a, b in zip(sorted({p[0] for p in parts}), sorted({p[0] for p in parts})[1:])))

# --- face blur
im = rng.integers(0, 255, (400, 400, 3), np.uint8)
soft = blur_heads(im, np.array([[100, 100, 180, 300, 0.1]]), [(300, 300, 30, 40)])
check("blur: head of a doubtful box and a found face are blurred, the rest is untouched",
      soft[115:125, 135:145].std() < 0.6 * im[115:125, 135:145].std() and soft[315:325, 310:320].std() < 0.6 * im[315:325, 310:320].std() and (soft[:90] == im[:90]).all())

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
check("bottleneck: even walking has none", not play({i: walk(0, 10.5, 1.2, 0, i * 3.0) for i in range(16)}).bottlenecks())
cross = {**{i: walk(0, 10.5, 1.2, 0, i * 3.0) for i in range(16)}, **{i + 50: walk(10.5, 0, 0, 1.2, i * 3.0 + 1.5) for i in range(16)},
         **{i + 90: walk(0.5, 0.5, 0.85, 0.85, i * 3.0 + 0.7) for i in range(16)}}
check("bottleneck: three streams crossing at normal speed is none", not play(cross).bottlenecks())

print(f"\n{check.failed} failed" if check.failed else "\nall checks passed")
raise SystemExit(bool(check.failed))

"""Small checks of the parts that decide who is who, on made-up walkers whose paths are known. Run: python selfcheck.py"""
import numpy as np

from people import BODY, Camera, follow, link
from score import handovers, score
from track import toward, track

rng = np.random.default_rng(0)


def camera(at, to, focal=1000):
    z = np.array([*to, 1.0]) - at
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    return Camera(np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1.0]]) @ np.c_[R, -R @ at])


def body(cam, xy, size=1.0, noise=2.0, hide=()):
    j = np.zeros((26, 3))
    for g, h in BODY:
        q = cam.P @ [*xy, h * size, 1]
        if q[2] > 1 and 0 < q[0] / q[2] < 1920 and 0 < q[1] / q[2] < 1080:
            for i in g:
                j[i] = [*(q[:2] / q[2] + rng.normal(0, noise, 2)), 0 if i in hide else 0.9]
    return j


# an eye-level camera gets the distance right although the legs are hidden
cam = camera(np.array([0, 0, 1.8]), (10, 0))
spots = np.array([[6, 0.5], [9, -1], [14, 1]])
xy, C, good, _ = cam.place(np.stack([body(cam, s, hide=(13, 14, 15, 16)) for s in spots]))
assert good.all() and np.linalg.norm(xy - spots, axis=1).max() < 1.0, xy
assert np.allclose(Camera(-cam.P).P, cam.P)         # some files flip every sign
box = np.array([[900, 300, 1000, 700.0]] * 3)       # straight ahead, far to the side, behind
assert toward(cam, box, np.array([[8, 0], [8, 6], [-8, 0.0]])).tolist() == [True, False, False]
xy, _, good, _ = cam.place(np.zeros((1, 26, 3)))
assert not good[0]

# six people cross two cameras that overlap a little and a third behind a blind stretch of 4 m: everyone keeps one number
cams = [camera(np.array([-2, -7, 2.6]), (1, 0)), camera(np.array([8, -7, 2.6]), (5, 0)), camera(np.array([24, -7, 2.6]), (24, 0))]
dt, N = 0.1, 260
walk = lambda p, k: np.array([-6 + 1.3 * k * dt - 1.6 * p, -1.5 + 0.7 * (p % 4) + 0.3 * np.sin(k / 20 + p)])
views, who = [], []
for c in cams:
    rows, ids = [], []
    for k in range(N):
        for p in range(6):
            j = body(c, walk(p, k))
            v = j[:, 2] > 0
            if v[list(range(3, 7)) + [11, 12]].all() and rng.random() > 0.05:
                look = np.zeros((3, 72))
                look[:, [p * 5, p * 5 + 1]] = 0.5
                rows.append((k, np.r_[j[v, :2].min(0) - 5, j[v, :2].max(0) + 5], look, j))
                ids.append(p)
    k, box, look, j = map(np.array, zip(*rows))
    xy, C, good, _ = c.place(j)
    views.append(dict(cam=c, k=k, box=box, conf=np.full(len(k), 0.9), look=look, joints=j, xy=xy, C=C, good=good))
    who.append(np.array(ids))
person, paths = track(views, dt)
assert len(paths) == 6, len(paths)
for p in range(6):
    n = np.concatenate([q[w == p] for q, w in zip(person, who)])
    assert len(np.unique(n[n >= 0])) == 1 and (n >= 0).mean() > 0.97, (p, np.unique(n))
off = [np.linalg.norm(xy - np.array([walk(w, q) for q in k]), axis=1)[g == 0] for p, (k, xy, g) in enumerate(paths)
       for w in [who[0][person[0] == p][0]]]
assert np.median(np.concatenate(off)) < 0.15, np.median(np.concatenate(off))

# the score: perfect paths, then two numbers that swap half way
truth = np.array([(k, p, *walk(p, k)) for k in range(100) for p in (0, 1)])
assert score(truth, truth)["idf1"] == 1 and score(truth, truth)["changes"] == 0
bad = truth.copy()
bad[truth[:, 0] >= 50, 1] = 1 - bad[truth[:, 0] >= 50, 1]
s = score(truth, bad)
assert abs(s["idf1"] - 0.5) < 0.01 and s["changes"] == 2, s

# handovers: one kept, one lost after a gap
t = np.array([0, 1, 2, 10.0])
assert handovers(np.array([0, 1, 1, 2]), t, np.zeros(4), np.array([5, 5, 5, 6])) == (1, 2)
assert handovers(np.array([0, 1, 1, 2]), t, np.zeros(4), np.array([5, 5, 5, 6]), apart=2) == (0, 1)
print("all checks passed")

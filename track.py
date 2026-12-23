"""Turns what find.py saw into one path per person across all cameras, and scores it if the true positions are known.

  python track.py data/hospital      -> data/hospital/tracks.npz"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import people
from people import Camera, alone, follow, link, smooth
from score import handovers, score


def load(folder):
    """The cameras by name, and what each one saw with its place on the floor."""
    cal = {s["id"]: s for s in json.loads((folder / "calibration.json").read_text())["sensors"]}
    files = sorted((folder / "found").glob("*.npz"))
    raw = [dict(np.load(f)) for f in files]
    for r in raw:                       # a camera that saw nobody still counts
        r["rows"], r["joints"], r["looks"] = r["rows"].reshape(-1, 6), r["joints"].reshape(-1, 26, 3), r["looks"].reshape(-1, 3, 72)
    step, fps = int(raw[0]["step"]), float(raw[0]["fps"])
    first = int(min(r["rows"][:, 0].min(initial=np.inf) for r in raw))
    names, views = [f.stem for f in files], []
    for n, r in zip(names, raw):
        rows = r["rows"]
        cam = Camera(cal[n]["cameraMatrix"])
        xy, C, good, _ = cam.place(r["joints"])
        views.append(dict(cam=cam, k=((rows[:, 0] - first) // step).astype(int), box=rows[:, 1:5], conf=rows[:, 5],
                          xy=xy, C=C, good=good, look=r["looks"].astype(float), joints=r["joints"]))
    return names, views, first, step, fps


def pieces(views, dt):
    """The short piece of track that every sighting belongs to, numbered through all cameras; -1 for a person drawn twice."""
    of, new = [], 0
    for v in views:
        one = np.flatnonzero(alone(v["k"], v["box"], v["joints"], v["conf"]))
        o = np.full(len(v["k"]), -1)
        o[one] = follow(*(v[q][one] for q in ("k", "box", "joints", "look", "xy", "C", "good")), dt) + new
        new = max(new, o.max(initial=-1) + 1)
        of.append(o)
    return of


def toward(cam, box, spot):
    """Whether each box lies in the direction of its person's spot on the floor, give or take half the box's height."""
    x, slack = cam.pixel(spot, 1.0)[:, 0], (box[:, 3] - box[:, 1]) / 2
    return (x > box[:, 0] - slack) & (x < box[:, 2] + slack)        # behind the camera x is nan, which is never inside


def track(views, dt, least=2.0, of=None):
    """Returns the person of every row per camera (-1 for none), and per person their moments and floor path."""
    of = of or pieces(views, dt)
    c = np.concatenate([np.full(len(o), i) for i, o in enumerate(of)])
    n = np.concatenate(of)
    f = {q: np.concatenate([v[q] for v in views]) for q in ("k", "xy", "C", "good", "look")}
    box = np.concatenate([v["box"] for v in views])
    size, usable = np.bincount(n[n >= 0]), np.bincount(n[n >= 0], f["good"][n >= 0])
    ids = np.flatnonzero((size >= 4) & (usable >= 2))
    number = np.full(len(size), -1)
    number[ids] = np.arange(len(ids))
    r = np.flatnonzero((n >= 0) & (number[n] >= 0))
    group = link(f["k"][r], c[r], *(f[q][r] for q in ("xy", "C", "good", "look")), number[n[r]], dt, len(views))
    person, paths = np.full(len(n), -1), []
    for g in np.unique(group):
        r = np.isin(n, ids[group == g])
        # a piece that could hardly be placed may have been joined to somebody who stands elsewhere: such boxes lose their number
        u = r & f["good"]
        k, X, _ = smooth(f["k"][u], f["xy"][u], f["C"][u], dt)
        w = np.flatnonzero(r)
        spot = X[(f["k"][w] - k[0]).clip(0, len(k) - 1), :2]
        for i, v in enumerate(views):
            m = c[w] == i
            r[w[m]] = toward(v["cam"], box[w[m]], spot[m])
        u = r & f["good"]
        if not u.any():
            continue
        clear = np.sqrt(np.quantile(np.trace(f["C"][u], axis1=1, axis2=2), 0.1))
        if len(np.unique(f["k"][r])) * dt < least or clear > people.SURE:   # too brief or too far off to be told from a mistake
            continue
        person[r] = len(paths)
        k, X, _ = smooth(f["k"][u], f["xy"][u], f["C"][u], dt)
        seen = np.unique(f["k"][r])
        near = np.abs(k - seen[np.searchsorted(seen, k).clip(0, len(seen) - 1)]) * dt
        before = np.abs(k - seen[(np.searchsorted(seen, k, "right") - 1).clip(0)]) * dt
        paths.append((k, X[:, :2], near + before))          # last: how long the gap is that this moment lies in, 0 if seen
    return np.split(person, np.cumsum([len(o) for o in of])[:-1]), paths


def compare(folder, names, views, person, paths, first, step, fps):
    """Against the true positions: only people that at least one of these cameras shows."""
    truth = json.loads((folder / "ground_truth.json").read_text().replace("object_", "object ").replace("3d_location", "3d location")
                       .replace("2d_bounding_box_visible", "2d bounding box visible"))      # the two editions spell these differently
    # scene 088 numbers its cameras from 0 in the truth and from 907 in the videos; checked by overlap, every camera has one clear match
    called = {n: n for n in names}
    if not any(n in o["2d bounding box visible"] for f in truth.values() for o in f for n in names):
        base = min(int(s["id"][-4:]) for s in json.loads((folder / "calibration.json").read_text())["sensors"])
        called = {n: f"Camera_{int(n[-4:]) - base:04d}" for n in names}
    rows, hand, hidden = [], [], []
    last = max(v["k"].max(initial=0) for v in views)
    for k in range(last + 1):
        for o in truth[str(first + k * step)]:
            box = {n: o["2d bounding box visible"][called[n]] for n in names if called[n] in o["2d bounding box visible"]}
            if o["object type"] == "Person" and any(b[3] - b[1] >= 40 for b in box.values()):
                rows.append((k, o["object id"], *o["3d location"][:2]))
            else:
                hidden.append((k, *o["3d location"][:2]))
            hand += [(k, i, o["object id"], *box[n]) for i, n in enumerate(names) if n in box]
    truth, hand = np.array(rows), np.array(hand)
    found = np.array([(k, i, *p) for i, (ks, xy, gap) in enumerate(paths) for k, p, g in zip(ks, xy, gap) if g * step / fps <= 1])
    # half-hidden people are often missing from the truth's visible boxes. A path that is right about one is neither right nor wrong
    hidden, keep = np.array(hidden), np.ones(len(found), bool)
    for k in np.unique(found[:, 0]):
        f, a, b = np.flatnonzero(found[:, 0] == k), truth[truth[:, 0] == k, 2:], hidden[hidden[:, 0] == k, 1:]
        near = lambda q: np.linalg.norm(found[f, None, 2:] - q[None], axis=2).min(1, initial=np.inf)
        keep[f] = (near(a) < 1) | (near(b) >= 1)
    out = score(truth, found[keep])
    # per camera: which true person is each box? Their numbers are then followed from camera to camera
    cam, t, who, got = [], [], [], []
    for i, v in enumerate(views):
        for k in range(last + 1):
            a, b = hand[(hand[:, 0] == k) & (hand[:, 1] == i)], np.flatnonzero((v["k"] == k) & (person[i] >= 0))
            if not len(a) or not len(b):
                continue
            q, p = a[:, None, 3:7], v["box"][b][None]
            wh = (np.minimum(q[..., 2:], p[..., 2:]) - np.maximum(q[..., :2], p[..., :2])).clip(0).prod(-1)
            over = wh / ((q[..., 2:] - q[..., :2]).prod(-1) + (p[..., 2:] - p[..., :2]).prod(-1) - wh)
            for x, y in zip(*linear_sum_assignment(-over)):
                if over[x, y] > 0.4:
                    cam.append(i), t.append(k * step / fps), who.append(a[x, 2]), got.append(person[i][b[y]])
    cam, t, who, got = map(np.array, (cam, t, who, got))
    out["handovers"] = handovers(cam, t, who, got)
    out["handovers after a gap"] = handovers(cam, t, who, got, apart=2.0)
    out["people"], out["numbers"] = len(np.unique(truth[:, 1])), len(paths)
    return out, truth


def main(folder):
    folder = Path(folder)
    names, views, first, step, fps = load(folder)
    person, paths = track(views, step / fps)
    np.savez_compressed(folder / "tracks.npz", names=names, first=first, step=step, fps=fps, **{f"person_{n}": p for n, p in zip(names, person)},
                        path=np.concatenate([np.c_[np.full(len(k), i), k, xy, g] for i, (k, xy, g) in enumerate(paths)]))
    print(f"{len(paths)} people in {len(names)} cameras")
    if (folder / "ground_truth.json").exists():
        result, _ = compare(folder, names, views, person, paths, first, step, fps)
        for k, v in result.items():
            print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
        (folder / "score.json").write_text(json.dumps({k: v if isinstance(v, (tuple, list)) else round(float(v), 4) for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

"""Joins the tracks of several cameras into people. Each camera is followed on its own first (tracker.py); this decides
which of those tracks are the same person, looking at the whole recording at once.

1. Where views overlap: tracks of two cameras that keep standing on the same spot of the floor belong together.
2. Across gaps: a person who left every view is paired with one who appears later, by motion and clothing,
   with one best overall pairing of all departures and arrivals.

Every piece of evidence is a log-odds score: above 0 speaks for the same person, below 0 against."""
import numpy as np
from scipy.optimize import linear_sum_assignment

SPREAD = 0.25           # m, how far apart two cameras put the same person, on top of each camera's own error
ROOM = 30.0             # m2, floor per person someone else could be standing on: the bigger, the more a near match says
AGAINST = -4.0          # the most one second may speak against a match, so that a short mistake cannot undo a long one
ARRIVE = 120.0          # m2, the same for gaps: larger, since a stranger must also turn up at the right moment
GAP = 20.0              # s, how long someone may be out of every view
FAST = 2.5              # m/s, nobody walks faster between two views
DRIFT = 0.6             # m per second of gap, how wrong the guess "kept walking" gets
ALIKE, STEEP = 0.80, 12.0       # clothing likeness that says nothing either way, and how fast it starts to count


def clothes(im, box, bins=(8, 3, 3)):
    """Colors of the upper and the lower body, as two histograms. The head is left out. im: BGR. None if the box is too small."""
    (h, w), (x0, y0, x1, y1), parts = im.shape[:2], box[:4], []
    near = lambda v: int(np.floor(v + 0.5))
    for top, end in ((0.18, 0.48), (0.52, 0.85)):
        c = im[max(0, near(y0 + top * (y1 - y0))):max(0, min(h, near(y0 + end * (y1 - y0)))),
               max(0, near(x0 + 0.25 * (x1 - x0))):max(0, min(w, near(x0 + 0.75 * (x1 - x0))))].reshape(-1, 3).astype(float)
        if len(c) < 12:
            return None
        blue, green, red = c.T
        high = c.max(1)
        d = high - c.min(1)
        z = np.maximum(d, 1)
        hue = np.where(high == red, (green - blue) / z, np.where(high == green, 2 + (blue - red) / z, 4 + (red - green) / z)) % 6
        q = [np.minimum(v * n // of, n - 1).astype(int) for v, n, of in ((hue, bins[0], 6), (d / np.maximum(high, 1) * 255, bins[1], 256), (high, bins[2], 256))]
        q[0][q[1] == 0] = 0                                     # gray has no hue worth trusting
        n = np.bincount((q[0] * bins[1] + q[1]) * bins[2] + q[2], minlength=np.prod(bins))
        parts.append(n / n.sum() / 2)
    return np.concatenate(parts)


def paths(t, xy, err):
    """One place per moment, from all the cameras that saw it, trusting the closer ones more."""
    u, k = np.unique(t, return_inverse=True)
    w = 1 / err ** 2
    s = np.bincount(k, w)
    return u, np.c_[np.bincount(k, w * xy[:, 0]), np.bincount(k, w * xy[:, 1])] / s[:, None], 1 / np.sqrt(s)


def together(a, b, step):
    """Score of two tracks seen at the same time by different cameras."""
    t, i, j = np.intersect1d(a[0], b[0], return_indices=True)
    if not len(t):
        return 0.0
    var = a[2][i] ** 2 + b[2][j] ** 2 + SPREAD ** 2
    d2 = ((a[1][i] - b[1][j]) ** 2).sum(1)
    odds = np.log(ROOM / (2 * np.pi * var)) - d2 / (2 * var)
    return float(np.maximum(odds, AGAINST).sum() * step)       # counted per second: neighboring frames repeat each other


def heading(p, end):
    """Speed over the last (or first) second of a path."""
    t, xy = p[0], p[1]
    k = t >= t[-1] - 1 if end else t <= t[0] + 1
    span = t[k][-1] - t[k][0]
    return (xy[k][-1] - xy[k][0]) / span if span > 0.3 else np.zeros(2)


def across(a, b, look_a, look_b):
    """Score of one path ending before the other begins."""
    gap = b[0][0] - a[0][-1]
    away = np.linalg.norm(b[1][0] - a[1][-1])
    if not 0 < gap <= GAP or away > FAST * gap + 1:
        return -np.inf
    keep = min(gap, 2.0)                                        # people turn: only the first moments follow the old heading
    miss = (np.linalg.norm(a[1][-1] + heading(a, True) * keep - b[1][0]) + np.linalg.norm(b[1][0] - heading(b, False) * keep - a[1][-1])) / 2
    var = a[2][-1] ** 2 + b[2][0] ** 2 + SPREAD ** 2 + (DRIFT * gap) ** 2
    odds = np.log(ARRIVE / (2 * np.pi * var)) - miss ** 2 / (2 * var)
    if look_a is not None and look_b is not None:
        odds += STEEP * (np.sqrt(look_a * look_b).sum() - ALIKE)
    return odds


def join(cam, track, t, xy, err, looks):
    """cam, track, t (seconds), xy (m), err (m): one entry per sighting. looks: {(cam, track): histogram}.
    Returns the person number of every sighting, counted from 1 in order of appearance."""
    keys, idx = np.unique(np.c_[cam, track], axis=0, return_inverse=True)
    idx = idx.ravel()
    n = len(keys)
    if not n:
        return np.zeros(0, int)
    step = float(np.min(np.diff(np.unique(t)))) if len(np.unique(t)) > 1 else 1.0
    rows = [np.flatnonzero(idx == k) for k in range(n)]
    path = [paths(t[r], xy[r], err[r]) for r in rows]

    # 1. overlapping views: join the best scoring pair until no pair scores above 0
    S = np.full((n, n), -np.inf)
    for i in range(n):
        for j in range(i):
            both = min(path[i][0][-1], path[j][0][-1]) >= max(path[i][0][0], path[j][0][0])
            S[i, j] = S[j, i] = -np.inf if both and keys[i, 0] == keys[j, 0] else together(path[i], path[j], step) if both else 0.0
    who = np.arange(n)
    while True:
        i, j = np.unravel_index(np.argmax(S), S.shape)
        if S[i, j] <= 0:
            break
        i, j = min(i, j), max(i, j)
        S[i] += S[j]                                            # evidence adds up, and one impossible pair forbids the join
        S[:, i] = S[i]
        S[i, i] = S[j] = S[:, j] = -np.inf
        who[who == j] = i

    # 2. gaps: one best pairing of everyone who left with everyone who came, repeated while it finds more
    while True:
        ids = np.unique(who)
        path, look = [], []
        for p in ids:
            r = np.concatenate([rows[k] for k in np.flatnonzero(who == p)])
            path.append(paths(t[r], xy[r], err[r]))
            h = [(len(rows[k]), looks[tuple(keys[k])]) for k in np.flatnonzero(who == p) if looks.get(tuple(keys[k])) is not None]
            look.append(sum(m * v for m, v in h) / sum(m for m, _ in h) if h else None)
        odds = np.array([[across(a, b, la, lb) for b, lb in zip(path, look)] for a, la in zip(path, look)])
        a, b = linear_sum_assignment(-np.maximum(odds, 0))
        pairs = sorted((path[j][0][0], i, j) for i, j in zip(a, b) if odds[i, j] > 0)
        if not pairs:
            break
        for _, i, j in pairs:                                   # in order of time, so a chain of joins ends at its first link
            who[who == ids[j]] = ids[i]
            ids[j] = ids[i]

    first = {p: min(t[rows[k]].min() for k in np.flatnonzero(who == p)) for p in np.unique(who)}
    name = {p: k + 1 for k, p in enumerate(sorted(first, key=lambda p: (first[p], p)))}
    return np.array([name[p] for p in who])[idx]


def agreement(truth, got):
    """The share of sightings under the right number, with one number per person (IDF1 when every sighting is found)."""
    n = np.zeros((truth.max() + 1, got.max() + 1))
    np.add.at(n, (truth, got), 1)
    return n[linear_sum_assignment(-n)].sum() / len(truth)


def handovers(cam, t, truth, got, rest=1.0, apart=-np.inf):
    """Every time a person turns up in a camera that had not seen them for `rest` seconds, while or after another camera did:
    do they keep the number they had there? Returns how many were kept and how many there were.
    apart: count only handovers after the person was out of every view for at least this many seconds."""
    kept = total = 0
    for p in np.unique(truth):
        r = np.flatnonzero(truth == p)
        r = r[np.lexsort((cam[r], t[r]))]
        seen, before = {}, {}                                   # camera -> last time; camera -> number there
        for k in r:
            c = cam[k]
            others = [o for o in seen if o != c]
            if t[k] - seen.get(c, -np.inf) > rest and others:
                last = max(others, key=lambda o: (seen[o], o))
                if seen[last] >= seen.get(c, -np.inf) and t[k] - seen[last] >= apart:          # otherwise they only came back to the same camera
                    total += 1
                    kept += got[k] == before[last]
            seen[c], before[c] = t[k], got[k]
    return kept, total

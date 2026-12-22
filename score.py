"""Compares found paths with where people really were.

A person counts as found where a path is within 1 m of them. Numbers are then matched once for the whole recording:
IDF1 is the share of person-moments under the right number (2 x right / (true + found)), the usual measure for this."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def score(truth, found, near=1.0):
    """truth, found: rows of moment, person, x, y. Returns IDF1, the share of true moments found, changes of number
    along a true person's path, and the middle floor error in meters."""
    ids = [np.unique(a[:, 1], return_inverse=True)[1] for a in (truth, found)]
    pairs, dist, hits, was, changes = np.zeros([i.max() + 1 for i in ids]), [], 0, {}, 0
    for k in np.unique(truth[:, 0]):
        a, b = np.flatnonzero(truth[:, 0] == k), np.flatnonzero(found[:, 0] == k)
        if not len(b):
            continue
        D = np.linalg.norm(truth[a, None, 2:4] - found[None, b, 2:4], axis=2)
        i, j = np.nonzero(D < near)
        np.add.at(pairs, (ids[0][a[i]], ids[1][b[j]]), 1)
        held = np.array([[was.get(ids[0][x]) == ids[1][y] for y in b] for x in a])      # a match that lasts is kept
        i, j = linear_sum_assignment(np.where(D < near, D - 2 * held, 10))
        for x, y in zip(i, j):
            if D[x, y] < near:
                p, q = ids[0][a[x]], ids[1][b[y]]
                changes += p in was and was[p] != q
                was[p] = q
                hits += 1
                dist.append(D[x, y])
    i, j = linear_sum_assignment(-pairs)
    return dict(idf1=2 * pairs[i, j].sum() / (len(truth) + len(found)), found=hits / len(truth), real=hits / len(found),
                changes=int(changes), error=float(np.median(dist)))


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
                if seen[last] >= seen.get(c, -np.inf) and t[k] - max(seen.values()) >= apart:   # else only back to the same camera
                    total += 1
                    kept += got[k] == before[last]
            seen[c], before[c] = t[k], got[k]
    return int(kept), total

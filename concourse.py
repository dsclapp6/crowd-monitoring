"""A made-up hall with people walking between shops and doors, seen by five cameras whose views overlap a little.
Used by selfcheck.py and web_check.py to try join.py where the answer is known. It says nothing about real video."""
import numpy as np

HALL = (30, 16)         # m
CAMERAS = np.array([[0, 0, 11, 9], [9.5, 0, 20.5, 9], [19, 0, 30, 9], [0, 8, 14, 16], [16, 8, 30, 16]], float)    # floor each one sees; a gap at x = 14 to 16


def concourse(seed=0, people=30, seconds=90, step=0.2, styles=10):
    """Returns rows of camera, track, t, x, y, error; the clothing of every track; and who each row really is."""
    rng = np.random.default_rng(seed)
    style = rng.dirichlet(np.full(144, 0.05), styles)
    rows, truth, looks, track, last = [], [], {}, 0, {}
    for who in range(people):
        t, end = rng.uniform(0, 20), seconds - rng.uniform(0, 20)
        at, goal, stay = rng.uniform((0, 0), HALL), rng.uniform((0, 0), HALL), 0.0
        speed, wear = rng.uniform(0.7, 1.6), style[rng.integers(styles)]
        slip = rng.normal(0, 0.12, (len(CAMERAS), 2))                       # every camera is a little off, always the same way
        while t < end:
            if np.linalg.norm(goal - at) < 0.3:
                goal, stay = rng.uniform((0, 0), HALL), rng.choice([0, 0, rng.uniform(1, 8)])
            if stay > 0:
                stay -= step
            else:
                at = at + (goal - at) / np.linalg.norm(goal - at) * speed * step + rng.normal(0, 0.02, 2)
            for c, (x0, y0, x1, y1) in enumerate(CAMERAS):
                if not (x0 <= at[0] <= x1 and y0 <= at[1] <= y1) or rng.random() < 0.1:
                    continue
                if t - last.get((c, who), (-9, 0))[0] > 1 or rng.random() < 0.004:      # back in view, or the camera lost the thread
                    track += 1
                    looks[c, track] = 0.75 * wear + 0.25 * rng.dirichlet(np.full(144, 0.3))
                    last[c, who] = (t, track)
                last[c, who] = (t, last[c, who][1])
                far = 0.08 + 0.02 * np.hypot(at[0] - (x0 + x1) / 2, at[1] - (0 if y0 == 0 else 16))
                rows.append([c, last[c, who][1], round(round(t / step) * step, 6), *(at + slip[c] + rng.normal(0, far, 2)), far])
                truth.append(who)
            t += step
    return np.array(rows), looks, np.array(truth)


def agreement(truth, got):
    """IDF1 when every sighting is found: the share of sightings under the right number, with one number per person."""
    from scipy.optimize import linear_sum_assignment
    n = np.zeros((truth.max() + 1, got.max() + 1))
    np.add.at(n, (truth, got), 1)
    return n[linear_sum_assignment(-n)].sum() / len(truth)

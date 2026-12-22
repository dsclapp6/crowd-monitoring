"""Follows people through a building with several fixed cameras whose places are known.

Every camera's sightings feed one set of tracks on the floor, so a person seen by two cameras is one track from the start:
1. place     an upright body is fitted to the joints in view: a spot on the floor, with how wrong it may be in each direction
2. follow    ten times a second, every camera's sightings are paired with the people already being followed
3. link      pieces of track are put together over the whole recording, by place, walk and clothing colors
4. smooth    each path is worked out again from everything seen before and after"""
import numpy as np
from scipy.optimize import linear_sum_assignment

SEEN = 0.35                     # how sure the pose model must be of a joint
BODY = [((17,), 1.82), ((3, 4), 1.67), ((18,), 1.55), ((5, 6), 1.46), ((11, 12), 0.89), ((13, 14), 0.52), ((15, 16), 0.14)]
#        top of head     ears           neck           shoulders      hips             knees           ankles: joints, m above the floor
SIZE_ERR = 0.06                 # how much people's sizes differ, as a share
PUSH = 1.5                      # m/s2, how suddenly people change their walk
GATE = 16.0                     # squared distance in errors beyond which a sighting cannot be that person
KEEP = 1.5                      # s without a sighting before a track is put down; linking may pick it up again
GAP, FAST, DRIFT = 25.0, 2.2, 0.55      # longest gap to link over, s; fastest walk, m/s; how wrong "kept walking" gets, m per s
SAME, WEIGHT = 0.72, 14.0       # clothing likeness that says nothing either way, and how much it counts


class Camera:
    """P: 3x4 matrix from meters in the building to pixels. size: width, height of the picture."""

    def __init__(self, P, size=(1920, 1080)):
        self.P, self.size = np.asarray(P, float), size
        self.at = -np.linalg.inv(self.P[:, :3]) @ self.P[:, 3]

    def pixel(self, xy, z):
        p = np.c_[xy, np.broadcast_to(z, len(xy)), np.ones(len(xy))] @ self.P.T
        return np.where(p[:, 2:] > 0, p[:, :2] / np.where(p[:, 2:] > 0, p[:, 2:], 1), np.nan)

    def place(self, joints):
        """Joints of many people (n x 26 x 3) -> floor spot, its 2x2 covariance, whether it can be used, pixels per meter there.

        An upright body whose size is known within a few percent is fitted to the joints in view. Every joint gives two
        equations that are linear in x, y and body size, so it is one weighted least squares per person. The joints'
        spacing gives the distance even when the feet are hidden behind a counter or another person."""
        n = len(joints)
        uv = np.stack([joints[:, list(g), :2].mean(1) for g, _ in BODY], 1).astype(float)      # n x parts x 2
        ok = np.stack([joints[:, list(g), 2].min(1) >= SEEN for g, _ in BODY], 1)
        P, z = self.P, np.array([h for _, h in BODY])
        rows = np.stack([np.stack([P[i, 0] - uv[..., i] * P[2, 0], P[i, 1] - uv[..., i] * P[2, 1], (P[i, 2] - uv[..., i] * P[2, 2]) * z], -1)
                         for i in (0, 1)], 2)                                                  # n x parts x 2 x 3
        rhs = np.stack([uv[..., i] * P[2, 3] - P[i, 3] for i in (0, 1)], 2)
        far, soft = np.full(n, 8.0), np.ones(uv.shape[:2])
        scale = np.linalg.norm(P[2, :3])
        focal = np.linalg.norm(np.cross(P[0, :3], P[2, :3])) / scale ** 2
        for _ in range(6):
            px = focal / far                                                                    # pixels per meter there
            w = ok[..., None] * soft[..., None] / (far[:, None, None] * scale * np.stack([0.07 * px + 1.5, 0.035 * px + 1.5], 1)[:, None]) ** 2
            A = np.einsum("nkia,nki,nkib->nab", rows, w, rows)
            y = np.einsum("nkia,nki,nki->na", rows, w, rhs)
            A[:, 2, 2] += 1 / SIZE_ERR ** 2
            y[:, 2] += 1 / SIZE_ERR ** 2
            A += np.eye(3) * 1e-6                                                               # nothing in view: no opinion
            x = np.linalg.solve(A, y[..., None])[..., 0]
            far = np.clip((np.c_[x[:, :2], 0 * far + 1.0] @ np.c_[P[2, 0], P[2, 1], P[2, 2] + P[2, 3]].T)[:, 0] / scale, 1, 80)
            off = np.sqrt(((np.einsum("nkia,na->nki", rows, x) - rhs) ** 2 * w).sum(-1))
            soft = np.where(off * np.sqrt(soft) > 0, np.minimum(1, 2 / np.maximum(off / np.sqrt(np.maximum(soft, 1e-9)), 1e-9)), 1)
        C = np.linalg.inv(A)[:, :2, :2] + 0.07 ** 2 * np.eye(2)
        good = (ok.sum(1) >= 3) & (np.trace(C, axis1=1, axis2=2) < 6) & (far > 1) & (far < 45) & (np.abs(x[:, 2] - 1) < 0.2)
        return x[:, :2], C, good, focal / far


def likeness(a, b):
    """How alike two sets of clothing colors are, 0 to 1, over the body parts seen in both; None if there are none."""
    both = (a.sum(-1) > 0.5) & (b.sum(-1) > 0.5)
    return float(np.sqrt(a * b).sum(-1)[both].mean()) if both.any() else None


def colors_say(a, b, most=6.0):
    """The same as a score: above 0 speaks for one person, below 0 for two."""
    v = None if a is None or b is None else likeness(a, b)
    return 0.0 if v is None else float(np.clip(WEIGHT * (v - SAME), -most, most * 0.5))


class Person:
    def __init__(self, n, k, xy, C):
        self.n, self.x, self.V = n, np.r_[xy, 0, 0], np.diag([0, 0, 1.0, 1.0])
        self.V[:2, :2] = C
        self.last, self.seen, self.hits, self.look = k, {}, 0, np.zeros((3, 72))

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.r_[np.eye(2) * dt * dt / 2, np.eye(2) * dt]
        self.x, self.V = F @ self.x, F @ self.V @ F.T + G @ G.T * PUSH ** 2

    def take(self, k, c, box, xy, C, usable, look):
        if usable:
            K = self.V[:, :2] @ np.linalg.inv(self.V[:2, :2] + C)
            self.x = self.x + K @ (xy - self.x[:2])
            self.V = self.V - K @ self.V[:2]
        head, vel = np.r_[(box[0] + box[2]) / 2, box[1]], np.zeros(2)
        if c in self.seen and k - self.seen[c][0] <= 5:
            k0, h0, v0, _ = self.seen[c]
            vel = 0.6 * v0 + 0.4 * (head - h0) / (k - k0)
        self.seen[c], self.last, self.hits = (k, head, vel, box), k, self.hits + 1
        for i in np.flatnonzero(look.sum(-1) > 0.5):
            self.look[i] = look[i] if self.look[i].sum() < 0.5 else 0.93 * self.look[i] + 0.07 * look[i]


def follow(views, moments, dt, sure=0.5):
    """views: per camera a dict of k (moment), box, xy, C, good, look with one row per sighting.
    Returns per camera the track number of every row, -1 for none."""
    live, new = [], 0
    out = [np.full(len(v["k"]), -1) for v in views]
    for k in range(moments):
        for p in live:
            p.predict(dt)
        live = [p for p in live if (k - p.last) * dt <= (KEEP if p.hits > 5 else 0.4)]
        # the camera that places people best goes first
        rows = [np.flatnonzero(v["k"] == k) for v in views]
        order = sorted(range(len(views)), key=lambda c: np.median(np.trace(views[c]["C"][rows[c]], axis1=1, axis2=2)) if len(rows[c]) else 9e9)
        for c in order:
            v, r = views[c], rows[c]
            if not len(r):
                continue
            box, xy, C, good = v["box"][r], v["xy"][r], v["C"][r], v["good"][r]
            head = np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 1]]
            high = box[:, 3] - box[:, 1]
            cost = np.full((len(live), len(r)), 1e3)
            for i, p in enumerate(live):
                S = p.V[:2, :2] + C
                d = xy - p.x[:2]
                m = np.einsum("ij,ijk,ik->i", d, np.linalg.inv(S), d)
                floor = np.where(good, m + np.log(np.linalg.det(S) + 1e-3), 6.0)
                fits = good & (m < GATE)
                if c in p.seen and (k - p.seen[c][0]) * dt <= 0.6:      # just seen in this picture: the head moves on smoothly
                    k0, h0, vel, was = p.seen[c]
                    w = np.maximum(was[2] - was[0], was[3] * 0 + (was[2] - was[0]))
                    q = ((head - h0 - vel * (k - k0)) ** 2).sum(1) / (w * (0.15 + 0.06 * (k - k0))) ** 2
                    e = np.where(good, np.minimum(floor, 14), 6.0) * 0.4 + q - 4
                    fits = q < 9
                else:
                    e = floor
                e = e - np.array([colors_say(p.look, l, 5) for l in v["look"][r]])
                cost[i] = np.where(fits, e, 1e3)
            used = set()
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e3:
                    used.add(j)
                    p, S = live[i], live[i].V[:2, :2] + C[j]
                    d = xy[j] - p.x[:2]
                    p.take(k, c, box[j], xy[j], C[j], good[j] and d @ np.linalg.inv(S) @ d < GATE, v["look"][r[j]])
                    out[c][r[j]] = p.n
            for j in np.argsort(-high):
                if j in used or not good[j] or v["conf"][r[j]] < sure:
                    continue
                live.append(Person(new, k, xy[j], C[j]))
                live[-1].take(k, c, box[j], xy[j], C[j], False, v["look"][r[j]])
                out[c][r[j]] = new
                new += 1
    return out


def smooth(k, xy, C, dt, push=PUSH):
    """Best path through all sightings of one person, looking both ways. k: moments, repeats allowed.
    Returns every moment from first to last, with its place, speed and covariance."""
    ks = np.arange(k.min(), k.max() + 1)
    W, y = np.zeros((len(ks), 2, 2)), np.zeros((len(ks), 2))
    I = np.linalg.inv(C)
    np.add.at(W, k - ks[0], I)
    np.add.at(y, k - ks[0], (I @ xy[..., None])[..., 0])
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    G = np.r_[np.eye(2) * dt * dt / 2, np.eye(2) * dt]
    Q = G @ G.T * push ** 2
    x, V = np.r_[np.linalg.solve(W[0], y[0]), 0, 0], np.diag([4.0, 4, 1, 1])
    X, Vs, Xp, Vp = [], [], [], []
    for i in range(len(ks)):
        if i:
            x, V = F @ x, F @ V @ F.T + Q
        Xp.append(x)
        Vp.append(V)
        if W[i].any():
            J = np.linalg.inv(V)
            z = J @ x
            J[:2, :2] += W[i]
            z[:2] += y[i]
            V = np.linalg.inv(J)
            x = V @ z
        X.append(x)
        Vs.append(V)
    for i in range(len(ks) - 2, -1, -1):
        A = Vs[i] @ F.T @ np.linalg.inv(Vp[i + 1])
        X[i] = X[i] + A @ (X[i + 1] - Xp[i + 1])
        Vs[i] = Vs[i] + A @ (Vs[i + 1] - Vp[i + 1]) @ A.T
    return ks, np.array(X), np.array(Vs)


class Piece:
    """Some sightings taken to be one person."""

    def __init__(self, k, c, xy, C, good, look, dt):
        self.k, self.c, self.xy, self.C, self.good, self.look = k, c, xy, C, good, look
        g = good if good.any() else np.ones(len(k), bool)
        self.at, self.X, self.V = smooth(k[g], xy[g], C[g], dt)
        seen = look.sum(-1) > 0.5
        n = seen.sum(0)[:, None]
        self.mean = np.where(n >= 3, (look * seen[..., None]).sum(0) / np.maximum(n, 1), 0)
        self.shown = set(zip(k.tolist(), c.tolist()))

    def join(self, other, dt):
        return Piece(*(np.concatenate([getattr(self, f), getattr(other, f)]) for f in ("k", "c", "xy", "C", "good", "look")), dt)


def bond(a, b, dt):
    """Log-odds that two pieces are one person; -inf if they cannot be."""
    clash = len(a.shown & b.shown)
    if clash > 2:                                   # two sightings in one picture at one moment are two people
        return -np.inf
    say = 1.5 * colors_say(a.mean, b.mean)
    first, last = max(a.at[0], b.at[0]), min(a.at[-1], b.at[-1])
    if last >= first:                               # at the same time: they have to walk together, closely
        i, j = a.X[first - a.at[0]:last - a.at[0] + 1], b.X[first - b.at[0]:last - b.at[0] + 1]
        S = (a.V[first - a.at[0]:last - a.at[0] + 1] + b.V[first - b.at[0]:last - b.at[0] + 1])[:, :2, :2] + 0.25 ** 2 * np.eye(2)
        d = (i - j)[:, :2]
        m = np.einsum("ij,ijk,ik->i", d, np.linalg.inv(S), d)
        s = np.log(20 / (2 * np.pi * np.sqrt(np.linalg.det(S)))) - m / 2
        return float(np.clip(s, -3, 3).sum() * dt * 2) + say
    if a.at[0] > b.at[0]:
        a, b = b, a
    gap = (b.at[0] - a.at[-1]) * dt
    d = b.X[0, :2] - a.X[-1, :2]
    if gap > GAP or np.linalg.norm(d) > FAST * gap + 1:
        return -np.inf
    t = min(gap, 2.0)                               # nobody keeps to a straight line for long
    miss = (a.X[-1, :2] + a.X[-1, 2:] * t / 2) - (b.X[0, :2] - b.X[0, 2:] * t / 2)
    S = a.V[-1][:2, :2] + b.V[0][:2, :2] + ((DRIFT * gap) ** 2 + 0.3 ** 2) * np.eye(2)
    return float(np.log(150 / (2 * np.pi * np.sqrt(np.linalg.det(S)))) - miss @ np.linalg.inv(S) @ miss / 2) + say


def link(pieces, dt):
    """Put pieces together, the surest pair first, until no pair is more likely one person than two."""
    P = dict(enumerate(pieces))
    B = {(i, j): bond(P[i], P[j], dt) for i in P for j in P if i < j}
    of = np.arange(len(pieces))
    while B:
        (i, j), s = max(B.items(), key=lambda e: e[1])
        if s <= 0:
            break
        P[i] = P[i].join(P.pop(j), dt)
        of[of == j] = i
        B = {e: v for e, v in B.items() if i not in e and j not in e}
        B.update({(min(i, o), max(i, o)): bond(P[i], P[o], dt) for o in P if o != i})
    return of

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
BONES = [0, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18]       # joints that tell two poses apart
SIZE_ERR = 0.06                 # how much people's sizes differ, as a share
PUSH = 1.5                      # m/s2, how suddenly people change their walk
GATE = 16.0                     # squared distance in errors beyond which a sighting cannot be that person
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
    """How alike two sets of clothing colors are, 0 to 1, over the body parts seen in both; nan if there are none.
    Works on many at once: a and b are ... x parts x colors."""
    both = (a.sum(-1) > 0.5) & (b.sum(-1) > 0.5)
    n = both.sum(-1)
    return np.where(n, (np.sqrt(a * b).sum(-1) * both).sum(-1) / np.maximum(n, 1), np.nan)


def colors_say(a, b, most=6.0):
    """The same as a score: above 0 speaks for one person, below 0 for two."""
    return np.nan_to_num(np.clip(WEIGHT * (likeness(a, b) - SAME), -most, most * 0.5))


def alone(k, box, joints, conf):
    """The finder sometimes draws one person twice. Keeps the surer of two boxes whose joints are in the same places."""
    keep = np.ones(len(k), bool)
    for m in np.split(np.arange(len(k)), np.flatnonzero(np.diff(k)) + 1):
        for a in range(len(m)):
            for b in range(a + 1, len(m)):
                i, j = m[a], m[b]
                near = np.linalg.norm(joints[i, BONES, :2] - joints[j, BONES, :2], axis=1) < 0.04 * (box[i, 3] - box[i, 1])
                if keep[i] and keep[j] and near.mean() > 0.6:
                    keep[i if conf[i] < conf[j] else j] = False
    return keep


def follow(k, box, joints, look, xy, C, good, dt, gap=0.6):
    """One camera: ties sightings to short pieces of track, and rather stops a piece than risk mixing two people.
    Returns the piece of every sighting."""
    out, live, new = np.full(len(k), -1), [], 0
    high = box[:, 3] - box[:, 1]
    for now, r in zip(np.unique(k), np.split(np.arange(len(k)), np.flatnonzero(np.diff(k)) + 1)):
        live = [p for p in live if (now - p["k"]) * dt <= gap]
        cost = np.full((len(live), len(r)), 1e3)
        for i, p in enumerate(live):
            n, j = now - p["k"], p["row"]
            both = (joints[r][:, BONES, 2] > SEEN) & (joints[j, BONES, 2] > SEEN)
            d = np.linalg.norm(joints[r][:, BONES, :2] - joints[j, BONES, :2] - p["speed"] * n, axis=2)
            d = np.where(both.sum(1) >= 4, (d * both).sum(1) / np.maximum(both.sum(1), 1), np.inf) / np.maximum(high[r], high[j])
            step = xy[r] - xy[j]
            S = C[r] + C[j] + (1.5 * n * dt + 0.1) ** 2 * np.eye(2)
            m = np.einsum("ij,ijk,ik->i", step, np.linalg.inv(S), step) * (good[r] & good[j])
            say = colors_say(p["look"], look[r])
            e = (d / (0.05 + 0.025 * n)) ** 2 + 0.5 * m - say
            cost[i] = np.where((d < 0.12 + 0.05 * n) & (m < GATE) & (say > -4), e, 1e3)
        pairs = {}
        for i, j in zip(*linear_sum_assignment(cost)):
            others = np.r_[np.delete(cost[i], j), np.delete(cost[:, j], i)]
            if cost[i, j] < 9 and (not len(others) or others.min() > cost[i, j] + 2.5):      # a close second means: do not guess
                pairs[j] = i
        for j, row in enumerate(r):
            if j in pairs:
                p = live[pairs[j]]
                n = now - p["k"]
                both = (joints[row, BONES, 2] > SEEN) & (joints[p["row"], BONES, 2] > SEEN)
                p["speed"] = 0.5 * p["speed"] + 0.5 * np.median(joints[row, BONES, :2][both] - joints[p["row"], BONES, :2][both], axis=0) / n
            else:
                p = dict(id=new, speed=np.zeros(2), look=np.zeros((3, 72)))
                live.append(p)
                new += 1
            p["k"], p["row"], out[row] = now, row, p["id"]
            for i in np.flatnonzero(look[row].sum(-1) > 0.5):
                p["look"][i] = look[row][i] if p["look"][i].sum() < 0.5 else 0.85 * p["look"][i] + 0.15 * look[row][i]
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

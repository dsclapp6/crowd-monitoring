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
GAP, FAST, DRIFT = 15.0, 2.2, 0.55      # longest gap to link over, s; fastest walk, m/s; how wrong "kept walking" gets, m per s
SAME, WEIGHT = 0.74, 14.0       # clothing likeness that says nothing either way, and how much it counts
COLOR = 3.5                     # how much more it counts for whole pieces than for single sightings
APART = 0.3                    # m, how far apart two cameras may keep putting the same person
STEADY = 0.8                    # share of a spot's error that stays the same from moment to moment, so averaging does not remove it
WAIT = 0.15                     # log-odds lost per second out of sight
SURE = 0.5                      # m, how well someone's place must be known at their clearest moments to get a number
NEAR, ROOM = 20.0, 10.0         # m2 of floor for one person in the crowd, and for everyone who may turn up after a gap


class Camera:
    """P: 3x4 matrix from meters in the building to pixels. size: width, height of the picture."""

    def __init__(self, P, size=(1920, 1080)):
        P = np.asarray(P, float)
        self.P, self.size = P * np.sign(np.linalg.det(P[:, :3])), size      # some files flip every sign; in front of the camera is positive here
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
        pairs, ended = {}, set()
        for i, j in zip(*linear_sum_assignment(cost)):
            others = np.r_[np.delete(cost[i], j), np.delete(cost[:, j], i)]
            if cost[i, j] < 9 and (not len(others) or others.min() > cost[i, j] + 2.5):      # a close second means: do not guess
                pairs[j] = i
            elif cost[i, j] < 1e3:                  # both ends stop here, or the old piece would keep the new one in doubt for good
                ended |= {i, *np.flatnonzero(cost[:, j] < cost[i, j] + 2.5)}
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
        live = [p for i, p in enumerate(live) if i not in ended or i in pairs.values()]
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
    Vs, had = np.array(Vs), np.flatnonzero(W.any((1, 2)))
    near = had[np.abs(np.arange(len(ks))[:, None] - had).argmin(1)]
    Vs[:, :2, :2] += STEADY * np.linalg.inv(W[near])        # a tall person is misplaced the same way every time
    return ks, np.array(X), Vs


def link(k, c, xy, C, good, look, piece, dt, cams):
    """Puts pieces together into people, the surest pair first, until no pair is more likely one person than two.
    One row per sighting: moment, camera, spot, its covariance, whether the spot is usable, colors, and piece number 0..n-1.
    Returns the person of every piece."""
    n, T = piece.max() + 1, k.max() + 1
    X, V = np.full((n, T, 4), np.nan, np.float32), np.zeros((n, T, 3), np.float32)      # path, and how wrong it may be: xx, xy, yy
    shown = np.zeros((n, T * cams), np.float32)
    first, last, total, count = np.zeros(n, int), np.zeros(n, int), np.zeros((n, 3, 72)), np.zeros((n, 3))
    rows = [np.flatnonzero(piece == i) for i in range(n)]
    seen = look.sum(-1) > 0.5

    def fill(i):
        r = rows[i]
        u = r[good[r]]
        ks, x, v = smooth(k[u], xy[u], C[u], dt)
        X[i], first[i], last[i] = np.nan, ks[0], ks[-1]
        X[i, ks], V[i, ks] = x, np.stack([v[:, 0, 0], v[:, 0, 1], v[:, 1, 1]], 1)
        shown[i] = 0
        shown[i, k[r] * cams + c[r]] = 1
        total[i], count[i] = (look[r] * seen[r][..., None]).sum(0), seen[r].sum(0)

    def chance(d, S, room):
        """Log-odds that a miss by d with covariance S is one person, against another who might be anywhere in `room` m2."""
        det = S[..., 0] * S[..., 2] - S[..., 1] ** 2
        far = (d[..., 0] ** 2 * S[..., 2] - 2 * d[..., 0] * d[..., 1] * S[..., 1] + d[..., 1] ** 2 * S[..., 0]) / det
        return np.log(room / (2 * np.pi * np.sqrt(det))) - far / 2

    def bonds(i, others):
        """Log-odds that piece i and each of the others are one person; -inf where they cannot be."""
        mean = lambda j: np.where(count[j][..., None] >= 3, total[j] / np.maximum(count[j], 1)[..., None], 0)
        score = COLOR * colors_say(mean(i), mean(others))
        same = np.array([1, 0, 1], np.float32)
        lo, hi = np.maximum(first[i], first[others]), np.minimum(last[i], last[others])
        now = np.flatnonzero(hi >= lo)                      # at the same time: they have to walk together, closely
        if len(now):
            t = slice(first[i], last[i] + 1)
            j = others[now]
            s = np.clip(chance(X[i, t, :2] - X[j, t, :2], V[i, t] + V[j, t] + APART ** 2 * same, NEAR), -3, 3)
            score[now] += np.nansum(s, 1) * dt * 2
        for x, y, w in ((i, others, np.flatnonzero(first[others] > last[i])), (others, i, np.flatnonzero(last[others] < first[i]))):
            if not len(w):                                  # one after the other: does the walk go on?
                continue
            x, y = (z if np.isscalar(z) else z[w] for z in (x, y))
            a, b = X[x, last[x]], X[y, first[y]]
            gap = (first[y] - last[x]) * dt
            t = np.minimum(gap, 2.0)[..., None]             # nobody keeps to a straight line for long
            miss = (a[..., :2] + a[..., 2:] * t / 2) - (b[..., :2] - b[..., 2:] * t / 2)
            S = V[x, last[x]] + V[y, first[y]] + ((DRIFT * gap) ** 2 + 0.3 ** 2)[..., None] * same
            s = chance(miss, S, ROOM) - WAIT * gap
            s[(gap > GAP) | (np.linalg.norm(a[..., :2] - b[..., :2], axis=-1) > FAST * gap + 1)] = -np.inf
            score[w] += s
        score[shown[others] @ shown[i] > 2] = -np.inf       # two sightings in one picture at one moment are two people
        return score

    for i in range(n):
        fill(i)
    B = np.full((n, n), -np.inf, np.float32)
    for i in range(n - 1):
        B[i, i + 1:] = bonds(i, np.arange(i + 1, n))
    of, alive = np.arange(n), np.ones(n, bool)
    while True:
        i, j = divmod(int(B.argmax()), n)
        if not B[i, j] > 0:
            return of
        rows[i] = np.concatenate([rows[i], rows[j]])
        of[of == j], alive[j] = i, False
        fill(i)
        B[j], B[:, j], B[i], B[:, i] = [-np.inf] * 4
        o = np.flatnonzero(alive & (np.arange(n) != i))
        B[np.minimum(i, o), np.maximum(i, o)] = bonds(i, o)

"""Gives every box a track number that follows the same person from frame to frame. Position and motion only:
it never looks at the picture, so it cannot recognise anyone.

Each frame: guess where every known person moved to, pair the guesses with the new boxes, correct the guesses."""
import numpy as np
from scipy.optimize import linear_sum_assignment

HIDDEN = 2.0            # s, how long to keep looking for someone who is not seen
MEASURE = 0.08          # how far off a box usually is, as a share of the person's height
PUSH = 0.2              # how much people change speed in a second, in body heights per second
CALM = 2.0              # s, a hidden person's guessed speed halves this often, so wrong guesses do not run away
REACH = 0.5             # body heights, how far a head may be from the guess before the pairing looks doubtful


def iou(a, b):
    lo, hi = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.prod(np.clip(hi - lo, 0, None), 2)
    area = [np.prod(x[:, 2:4] - x[:, :2], 1) for x in (a, b)]
    return inter / (area[0][:, None] + area[1][None] - inter + 1e-9)


class Tracker:
    """One Kalman filter (a running guess plus how sure it is) per person, for centre x, centre y, width and height."""

    def __init__(self, fps, sure=0.3, unsure=0.1):
        self.dt, self.sure, self.unsure, self.next = 1 / fps, sure, unsure, 1
        self.pos, self.vel = np.zeros((0, 4)), np.zeros((0, 4))
        self.cov = np.zeros((0, 3))                     # variance of position, position-speed, speed, in body heights
        self.id, self.unseen, self.hits = np.zeros(0, int), np.zeros(0), np.zeros(0, int)

    def boxes(self, pad=0.0):
        half = self.pos[:, 2:] * (0.5 + pad)
        return np.c_[self.pos[:, :2] - half, self.pos[:, :2] + half]

    def predict(self):
        dt, (p, c, v) = self.dt, self.cov.T
        self.vel[self.unseen > 0] *= 0.5 ** (dt / CALM)
        self.pos += self.vel * dt
        self.pos[:, 2:] = np.maximum(self.pos[:, 2:], 1)
        q = PUSH ** 2 * dt
        self.cov = np.c_[p + 2 * dt * c + dt * dt * v + q * dt * dt / 3, c + dt * v + q * dt / 2, v + q]

    def correct(self, k, box):
        """Tracks k were seen at these boxes: move each guess towards its box, by how unsure the guess was."""
        seen = np.c_[(box[:, :2] + box[:, 2:4]) / 2, box[:, 2:4] - box[:, :2]]
        noise = MEASURE ** 2 * (1 + 3 * (1 - box[:, 4:5]) ** 2)            # trust weak boxes less
        p, c, v = self.cov[k].T[..., None]
        gp, gc, gap = p / (p + noise), c / (p + noise), seen - self.pos[k]
        self.pos[k] += gp * gap
        self.vel[k] += gc * gap
        self.cov[k] = np.c_[(1 - gp) * p, (1 - gp) * c, v - gc * c]
        self.unseen[k] = 0
        self.hits[k] += 1

    def pair(self, tracks, dets, limit, pad=0.0):
        """Best one-to-one pairing of these tracks and boxes. Returns the pairs and the boxes left over."""
        if not len(tracks) or not len(dets):
            return np.zeros(0, int), dets[:0], dets
        d = dets.copy()
        half = (d[:, 2:4] - d[:, :2]) * pad
        d[:, :2], d[:, 2:4] = d[:, :2] - half, d[:, 2:4] + half
        own = self.boxes(pad)[tracks]
        like = iou(own, d)
        ratio = self.pos[tracks, 3][:, None] / (dets[:, 3] - dets[:, 1])[None]
        like = like * np.minimum(ratio, 1 / ratio) ** 0.5                       # a much taller or shorter box is probably someone else
        # the top of the head is the part a crowd hides least, so it should be close to where the guess puts it
        head = np.c_[self.pos[tracks, 0], self.pos[tracks, 1] - self.pos[tracks, 3] / 2]
        far = np.linalg.norm(head[:, None] - np.c_[(dets[:, 0] + dets[:, 2]) / 2, dets[:, 1]][None], axis=2) / self.pos[tracks, 3][:, None]
        like = like * np.exp(-(far / (REACH + 0.3 * self.unseen[tracks][:, None])) ** 2 / 2)
        i, j = linear_sum_assignment(-like)
        ok = like[i, j] >= limit
        return tracks[i[ok]], dets[j[ok]], np.delete(dets, j[ok], 0)

    def update(self, dets):
        """dets: rows of x0, y0, x1, y1, confidence. Returns rows of x0, y0, x1, y1, id, confidence."""
        self.predict()
        strong, weak = dets[dets[:, 4] >= self.sure], dets[(dets[:, 4] < self.sure) & (dets[:, 4] >= self.unsure)]
        out, free = [], np.ones(len(self.id), bool)

        def settle(k, d):
            self.correct(k, d)
            free[k] = False
            out.append((k, d))

        firm = self.hits >= 3
        # sure boxes first, then unsure ones for people seen a moment ago, then a wider search for the rest
        k, d, left = self.pair(np.flatnonzero(firm), strong, 0.2)
        settle(k, d)
        k, d, _ = self.pair(np.flatnonzero(free & firm & (self.unseen <= self.dt)), weak, 0.5)
        settle(k, d)
        k, d, left = self.pair(np.flatnonzero(free & firm), left, 0.3, pad=0.3)
        settle(k, d)
        k, d, left = self.pair(np.flatnonzero(free & ~firm), left, 0.3)
        settle(k, d)
        self.unseen[free] += self.dt

        n = len(left)                                   # boxes nobody claimed: possibly new people
        k = np.arange(len(self.id), len(self.id) + n)
        self.pos = np.r_[self.pos, np.c_[(left[:, :2] + left[:, 2:4]) / 2, left[:, 2:4] - left[:, :2]]]
        self.vel = np.r_[self.vel, np.zeros((n, 4))]
        self.cov = np.r_[self.cov, np.tile([MEASURE ** 2, 0, 1.0], (n, 1))]
        self.id, self.next = np.r_[self.id, np.arange(self.next, self.next + n)], self.next + n
        self.unseen, self.hits = np.r_[self.unseen, np.zeros(n)], np.r_[self.hits, np.ones(n, int)]
        out.append((k, left))

        k, d = np.concatenate([a for a, _ in out]), np.concatenate([b for _, b in out])
        rows = np.c_[d[:, :4], self.id[k], d[:, 4]]
        # someone seen only once or twice is dropped at the first miss; a known person gets HIDDEN seconds
        keep = self.unseen < np.where(self.hits >= 3, HIDDEN, self.dt / 2)
        for name in ("pos", "vel", "cov", "id", "unseen", "hits"):
            setattr(self, name, getattr(self, name)[keep])
        return rows

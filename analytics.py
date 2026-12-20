"""What the tracks mean: floor mapping, ID repair, flow, line counts and alerts. No video in here,
so selfcheck.py can drive every rule with made-up tracks. All positions are metres, all times seconds."""
import math
from collections import deque

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

CELL = 1.0      # m, size of one square in the heat and flow maps
MEMORY = 30.0   # s, how far back the live heat and flow maps look


class Floor:
    """Camera pixel <-> floor metres through a homography: the 3x3 matrix that maps one flat plane to another."""

    def __init__(self, cfg):
        if "H" in cfg:
            self.H = np.array(cfg["H"], float)
        else:
            img, flo = np.array(cfg["image_points"], float), np.array(cfg["floor_points"], float)
            if len(img) < 4 or len(img) != len(flo):
                raise ValueError("floor needs at least 4 matching image_points and floor_points")
            self.H, _ = cv2.findHomography(img, flo)
            if self.H is None:
                raise ValueError("floor points do not define a plane (are three of them on one line?)")
        self.Hinv = np.linalg.inv(self.H)
        self.area = cfg["area"]                       # x0, y0, x1, y1 in metres
        x0, y0, x1, y1 = self.area
        mid = self.Hinv @ [(x0 + x1) / 2, (y0 + y1) / 2, 1]
        self.sign = np.sign((self.H @ (mid / mid[2]))[2])

    def to_floor(self, px):
        """NaN for pixels on or above the horizon, which have no floor position."""
        q = np.c_[np.reshape(px, (-1, 2)), np.ones(len(px))] @ self.H.T
        q[q[:, 2] * self.sign <= 1e-12] = np.nan
        return q[:, :2] / q[:, 2:]

    def to_image(self, xy):
        q = np.c_[np.reshape(xy, (-1, 2)), np.ones(len(xy))] @ self.Hinv.T
        return q[:, :2] / q[:, 2:]

    def inside(self, xy):
        x0, y0, x1, y1 = self.area
        return (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)


def stitch(frame, tid, xy, fps, max_gap=3.0):
    """Rejoin a track that vanished with one that appeared where the first was heading. Motion only, no appearance."""
    order = np.lexsort((frame, tid))
    groups = np.split(order, np.flatnonzero(np.diff(tid[order])) + 1) if len(tid) else []
    groups = [g[np.isfinite(xy[g]).all(1)] for g in groups]
    groups = [g for g in groups if len(g)]
    n, k = len(groups), max(2, round(fps))
    cost = np.full((n, n), 1e6)
    t = [frame[g] / fps for g in groups]

    def speed(i, sl):
        dt = t[i][sl][-1] - t[i][sl][0]
        return (xy[groups[i][sl]][-1] - xy[groups[i][sl]][0]) / dt if dt > 0 else np.zeros(2)

    for i in range(n):
        for j in range(n):
            gap = t[j][0] - t[i][-1]
            if 0 < gap <= max_gap:
                a, b = xy[groups[i][-1]], xy[groups[j][0]]
                ahead = np.linalg.norm(a + speed(i, slice(-k, None)) * gap - b)
                back = np.linalg.norm(b - speed(j, slice(None, k)) * gap - a)
                d = (ahead + back) / 2
                if d <= 0.5 + 0.4 * gap:
                    cost[i, j] = d
    out, root = tid.copy(), {}
    for i, j in sorted(zip(*linear_sum_assignment(cost)), key=lambda p: t[p[1]][0]):
        if cost[i, j] < 1e6:
            root[j] = root.get(i, i)
            out[tid == tid[groups[j][0]]] = tid[groups[root[j]][0]]
    return out


def in_poly(poly, p):
    return cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) >= 0


class Analyzer:
    def __init__(self, area, zones=(), lines=()):
        self.area, self.lines = area, list(lines)
        self.zones = []
        for z in zones:
            poly = np.array(z["polygon"], np.float32)
            self.zones.append({**z, "poly": poly, "m2": cv2.contourArea(poly)})
        self.counts = {l["name"]: {"in": 0, "out": 0} for l in self.lines}
        self.alerts, self.state, self.side, self.anchor = [], {}, {}, {}
        self.hist, self.t = {}, None
        self.flow = {z["name"]: np.zeros(3) for z in self.zones}       # sum of unit headings (x, y), person-seconds
        self.pace = {z["name"]: deque() for z in self.zones}           # (time, median speed)
        x0, y0, x1, y1 = area
        shape = (math.ceil((y1 - y0) / CELL), math.ceil((x1 - x0) / CELL))
        self.live = np.zeros((*shape, 4))                              # person-s, vx, vy, speed; fades over MEMORY
        self.total = np.zeros((*shape, 4))
        self.visitors = {}

    def _held(self, key, on, t, need):
        """True once, when `on` has lasted `need` seconds. Re-arms after 5 s clear (0.5 s if it never fired)."""
        s = self.state.get(key)
        if s and t - s[1] > (5 if s[2] else 0.5):
            s = None
        if not on:
            return False
        s = self.state[key] = s or [t, t, False]
        s[1] = t
        if s[2] or t - s[0] < need - 1e-6:
            return False
        s[2] = True
        return True

    def _alert(self, t, kind, zone, text, tid=None):
        self.alerts.append({"t": round(float(t), 2), "kind": kind, "zone": zone, "id": tid, "text": text})

    def step(self, t, ids, xy, estimate=None):
        """One frame. estimate: {zone name: people} from the density model when boxes cannot be trusted."""
        dt = 0.0 if self.t is None else t - self.t
        self.t, first = t, len(self.alerts)
        ids, vel = [int(i) for i in ids], {}
        for i, p in zip(ids, xy):
            h = self.hist.setdefault(i, deque())
            if h and t - h[-1][0] > 1.0:
                h.clear()                       # was hidden: do not read the jump as speed
            h.append((t, *p))
            while t - h[0][0] > 1.0 + 1e-6:
                h.popleft()
            if t - h[0][0] >= 0.5 - 1e-6:
                vel[i] = (np.array(p) - h[0][1:]) / (t - h[0][0])
        self._maps(dt, ids, xy, vel)
        for l in self.lines:
            self._line(l, t, ids, xy)
        for z in self.zones:
            self._zone(z, t, dt, ids, xy, vel, estimate)
        return self.alerts[first:]

    def _maps(self, dt, ids, xy, vel):
        self.live *= math.exp(-dt / MEMORY)
        x0, y0 = self.area[:2]
        for i, p in zip(ids, xy):
            c = int((p[1] - y0) / CELL), int((p[0] - x0) / CELL)
            if i not in vel or not (0 <= c[0] < self.live.shape[0] and 0 <= c[1] < self.live.shape[1]):
                continue
            row = np.array([1, *vel[i], np.hypot(*vel[i])]) * dt
            self.live[c] += row
            self.total[c] += row
            self.visitors.setdefault(c, set()).add(i)

    def _line(self, l, t, ids, xy, margin=0.4, hold=0.5):
        """Count a crossing only once the person has been clearly past the line for `hold` seconds, so jitter counts nothing.
        0.4 m because measured positions are within about 0.35 m (95% of the time, PETS footage)."""
        a, b = np.array(l["a"], float), np.array(l["b"], float)
        d = (b - a) / np.linalg.norm(b - a)
        for i, p in zip(ids, xy):
            s = d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])      # signed distance from the line
            key = l["name"], i
            old = self.side.get(key)                             # last place on the old side, and when they left it
            if abs(s) < margin:
                if old:
                    old[2] = None
            elif not old or old[0] * s > 0:
                self.side[key] = [s, np.array(p), None]
            elif old[2] is None:
                old[2] = t
            if old and self.side[key] is old and old[2] is not None and t - old[2] >= hold - 1e-6:
                self.side[key] = [s, np.array(p), None]
                hit = old[1] + (p - old[1]) * old[0] / (old[0] - s)
                if 0 <= (hit - a) @ d <= np.linalg.norm(b - a):
                    self.counts[l["name"]]["in" if s > 0 else "out"] += 1

    def _zone(self, z, t, dt, ids, xy, vel, estimate):
        name, here = z["name"], [(i, p) for i, p in zip(ids, xy) if in_poly(z["poly"], p)]

        if "max_density" in z or "max_people" in z:
            est = (estimate or {}).get(name)
            n = len(here) if est is None else max(est, len(here))
            limit = min(z.get("max_people", math.inf), z.get("max_density", math.inf) * z["m2"])
            if self._held((name, "overcrowding"), n > limit, t, z.get("hold", 2.0)):
                self._alert(t, "overcrowding", name,
                            f"{'~' if est is not None else ''}{n:.0f} people, {n / z['m2']:.2f}/m2"
                            + (" (density estimate)" if est is not None else ""))

        if z.get("restricted"):
            for i, _ in here:
                if self._held((name, "restricted", i), True, t, 0.5):
                    self._alert(t, "restricted", name, f"#{i} entered", i)

        if "loiter_seconds" in z:
            for i, p in here:
                a = self.anchor.get((name, i))
                if a is None or np.hypot(*(p - a[0])) > z.get("loiter_radius", 1.5) or t - a[2] > 5:
                    a = self.anchor[name, i] = [np.array(p), t, t, False]
                a[2] = t
                if not a[3] and t - a[1] >= z["loiter_seconds"] - 1e-6:
                    a[3] = True
                    self._alert(t, "loitering", name, f"#{i} stayed {t - a[1]:.0f} s within {z.get('loiter_radius', 1.5)} m", i)

        if "flow" in z:
            moving = [(i, vel[i] / s) for i, _ in here if i in vel and (s := np.hypot(*vel[i])) > 0.5]
            if z["flow"] == "auto":
                f = self.flow[name]
                f *= math.exp(-dt / MEMORY)
                for _, u in moving:
                    f += np.array([*u, 1]) * dt
                # needs 20 person-seconds of movement, mostly one way; a two-way street has no "against"
                main = f[:2] / np.hypot(*f[:2]) if f[2] >= 20 and np.hypot(*f[:2]) / f[2] >= 0.6 else None
            else:
                main = np.array(z["flow"], float) / np.hypot(*z["flow"])
            for i, u in moving:
                if self._held((name, "against", i), main is not None and u @ main < -0.7, t, 1.5):
                    self._alert(t, "against_flow", name, f"#{i} moving against the main flow", i)

        if "run_speed" in z:
            # anyone who was inside within the last second, so a crowd bursting out still counts
            v = [(i, vel[i]) for i in ids if i in vel and (in_poly(z["poly"], self.hist[i][0][1:]) or in_poly(z["poly"], self.hist[i][-1][1:]))]
            h = self.pace[name]
            while h and t - h[0][0] > 8:
                h.popleft()
            burst = False
            if len(v) >= z.get("min_people", 4):
                now = float(np.median([np.hypot(*u) for _, u in v]))
                before = [s for when, s in h if t - when >= 2]
                burst = len(before) > 1 and t - h[0][0] >= 4 and now >= z["run_speed"] and now >= 2 * np.median(before)
                h.append((t, now))
            if self._held((name, "dispersal"), burst, t, 0.5):
                p = np.array([self.hist[i][-1][1:] for i, _ in v])
                out = p - p.mean(0)
                away = np.mean([(u @ o) > 0.5 * np.hypot(*u) * np.hypot(*o) for (_, u), o in zip(v, out)])
                self._alert(t, "dispersal", name, f"{len(v)} people jumped from {np.median(before):.1f} to {now:.1f} m/s, "
                            + ("scattering" if away > 0.5 else "in one direction"))

    def bottlenecks(self, min_visitors=5):
        """Squares that many people passed through, that are packed and slow compared with the rest of this video."""
        busy = self.total[..., 0] > 0
        if not busy.any():
            return []
        secs, speed = self.total[..., 0], self.total[..., 3] / np.maximum(self.total[..., 0], 1e-9)
        typical = self.total[..., 3].sum() / secs.sum()
        out = []
        for r, c in zip(*np.nonzero(busy & (secs >= 2 * secs[busy].mean()) & (speed <= 0.6 * typical))):
            if len(self.visitors[r, c]) >= min_visitors:
                out.append({"x": self.area[0] + (c + .5) * CELL, "y": self.area[1] + (r + .5) * CELL,
                            "people": len(self.visitors[r, c]), "speed": round(float(speed[r, c]), 2)})
        return sorted(out, key=lambda b: b["speed"])

    def flow_summary(self):
        s = self.total.reshape(-1, 4).sum(0)
        if s[0] == 0:
            return {"mean_speed": None, "heading_deg": None, "one_way": None}
        return {"mean_speed": round(s[3] / s[0], 2), "heading_deg": round(math.degrees(math.atan2(s[2], s[1])) % 360),
                "one_way": round(float(np.hypot(s[1], s[2]) / max(s[3], 1e-9)), 2)}

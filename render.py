"""Draws the annotated video: the camera picture on the left, the floor plan, counts and alerts on the right.
Colours are BGR, the order OpenCV uses."""
import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from analytics import MEMORY

PANEL, INK, DIM, BACK, ACCENT = 480, (252, 246, 240), (161, 152, 145), (23, 17, 13), (62, 136, 240)
ALERT = (73, 81, 248)
HEAT = np.array([(0, 0, 0), (40, 70, 160), (62, 136, 240), (150, 215, 255)], np.float32)     # dark, rust, orange, cream


def text(im, s, at, size=0.5, color=INK, weight=1, back=None):
    """Writes s with its baseline starting at `at`. Returns where the text ends."""
    at = int(at[0]), int(at[1])
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size, weight)
    if back:
        cv2.rectangle(im, (at[0] - 8, at[1] - h - 8), (at[0] + w + 8, at[1] + 9), back, -1)
    cv2.putText(im, s, at, cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)
    return at[0] + w


def glow(im, level, strength=0.75):
    """Lay a 0..1 map over a picture: nothing where it is 0, cream where it is 1."""
    v = np.clip(level, 0, 1)
    pos = v * (len(HEAT) - 1)
    k = np.minimum(pos.astype(int), len(HEAT) - 2)
    col = HEAT[k] + (HEAT[k + 1] - HEAT[k]) * (pos - k)[..., None]
    a = (strength * np.sqrt(v))[..., None]
    return (im * (1 - a) + col * a).astype(np.uint8)


def heading_color(v):
    """One colour per walking direction, so streams of people stand out. Grey when standing still."""
    if np.hypot(*v) < 0.25:
        return 190, 190, 190
    hue = int(np.degrees(np.arctan2(v[1], v[0])) % 360 / 2)
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[hue, 150, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def blur_heads(im, boxes, faces=()):
    """Blur the top of every box, including doubtful ones, and every face found, so nobody can be made out."""
    soft = cv2.GaussianBlur(im, (0, 0), im.shape[0] / 160)
    mask = np.zeros(im.shape[:2], np.uint8)
    for x0, y0, x1, y1 in boxes[:, :4]:
        r = max(0.09 * (y1 - y0), 0.24 * (x1 - x0))
        cv2.ellipse(mask, (int((x0 + x1) / 2), int(y0 + r)), (int(r * 1.15) + 1, int(r * 1.3) + 1), 0, 0, 360, 255, -1)
    for x, y, w, h in faces:
        cv2.ellipse(mask, (int(x + w / 2), int(y + h / 2)), (int(w * 0.8) + 1, int(h * 0.8) + 1), 0, 0, 360, 255, -1)
    return np.where(mask[..., None] > 0, soft, im)


def find_faces(net, im):
    """Where faces are, not whose: x, y, width, height. Looks at twice the size so that small ones are found."""
    h, w = im.shape[:2]
    net.setInputSize((2 * w, 2 * h))
    found = net.detect(cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))[1]
    return np.zeros((0, 4)) if found is None else found[:, :4] / 2


def pieces(tr, jump):
    """Split a trail where it leaps: there the person was lost and picked up again, and no path was seen."""
    cut = np.flatnonzero(np.linalg.norm(np.diff(tr, axis=0), axis=1) > jump) + 1
    return [p for p in np.split(tr, cut) if len(p) > 1]


class Plan:
    """The floor seen from straight above."""

    def __init__(self, area, width, height):
        self.x0, self.y0 = area[:2]
        self.s = min(width / (area[2] - area[0]), height / (area[3] - area[1]))
        self.w, self.h = int((area[2] - area[0]) * self.s), int((area[3] - area[1]) * self.s)

    def px(self, xy):
        return ((np.reshape(xy, (-1, 2)) - [self.x0, self.y0]) * self.s).astype(int)

    def draw(self, an, level, zones_on, pos, trails, colors):
        im = np.full((self.h, self.w, 3), (34, 27, 22), np.uint8)
        im = glow(im, cv2.resize(level, (self.w, self.h), interpolation=cv2.INTER_CUBIC), 0.9)
        for z in an.zones:
            cv2.polylines(im, [self.px(z["polygon"])], True, ALERT if z["name"] in zones_on else INK, 2, cv2.LINE_AA)
        for l in an.lines:
            cv2.line(im, *map(tuple, self.px([l["a"], l["b"]]).tolist()), ACCENT, 2, cv2.LINE_AA)
        for i, tr in trails.items():
            cv2.polylines(im, [self.px(p) for p in tr], False, colors[i], 1, cv2.LINE_AA)
        for i, p in pos.items():
            cv2.circle(im, tuple(self.px(p)[0].tolist()), 4, colors[i], -1, cv2.LINE_AA)
        return im


class Renderer:
    def __init__(self, cfg, floor, shape, fps, path):
        self.cfg, self.floor, self.fps, self.path = cfg, floor, fps, path
        h, w = shape
        self.scale = min(1440 / w, 810 / h)
        self.w, self.h = int(w * self.scale) // 2 * 2, int(h * self.scale) // 2 * 2
        self.plan = Plan(floor.area, PANEL - 40, self.h - 350)
        self.pipe, self.boxes, self.faces = None, deque(maxlen=5), deque(maxlen=5)
        self.finder = cv2.FaceDetectorYN.create(str(Path(__file__).parent / "models/yunet.onnx"), "", (320, 320), 0.3, 0.3, 5000) if cfg["blur"] else None
        # floor squares -> picture pixels, for laying the heat on the ground
        x0, y0, *_ = floor.area
        self.warp = np.diag([self.scale, self.scale, 1]) @ floor.Hinv @ np.array([[1, 0, x0 + 0.5], [0, 1, y0 + 0.5], [0, 0, 1.0]])

    def scene(self, im, level, now, boxes, zones_on, alerts, paths, colors):
        if self.finder:                              # the last few frames too, for a head missed in this one
            self.boxes.append(boxes)
            self.faces.append(find_faces(self.finder, im))
            im = blur_heads(im, np.concatenate(self.boxes), np.concatenate(self.faces))
        im = cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA if self.scale < 1 else cv2.INTER_CUBIC)
        im = glow(im, cv2.warpPerspective(level, self.warp, (self.w, self.h)), 0.55)
        to_px = lambda p: (self.floor.to_image(p) * self.scale).astype(int)
        for z in self.cfg["zones"]:
            on, p = z["name"] in zones_on, to_px(z["polygon"])
            if on:
                im = cv2.addWeighted(cv2.fillPoly(im.copy(), [p], ALERT), 0.18, im, 0.82, 0)
            cv2.polylines(im, [p], True, ALERT if on else INK, 3 if on else 1, cv2.LINE_AA)
        for l in self.cfg["lines"]:
            cv2.line(im, *map(tuple, to_px([l["a"], l["b"]]).tolist()), ACCENT, 3, cv2.LINE_AA)
        for i, tr in paths.items():                  # drawn at head height, the part a crowd hides least
            for p in tr:
                cv2.polylines(im, [(p * self.scale).astype(int)], False, colors[i], 2, cv2.LINE_AA)
            cv2.circle(im, tuple((tr[-1][-1] * self.scale).astype(int).tolist()), 4, colors[i], -1, cv2.LINE_AA)
        crowded = len(now) > 60                      # boxes and numbers on everyone would hide a dense crowd
        for r in now:
            i, b = int(r[1]), (r[2:6] * self.scale).astype(int)
            col = colors.get(i, (190, 190, 190))
            if not crowded:
                cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), col, 1, cv2.LINE_AA)
            if not crowded or sum(map(len, paths.get(i, ()))) > self.fps:
                text(im, str(i), (b[0], b[1] - 4), 0.36 if crowded else 0.42, col)
        for z in self.cfg["zones"]:
            p = to_px(z["polygon"])
            at = np.clip(p[p.sum(1).argmin()] + [12, 28], [12, 28], [self.w - 160, self.h - 12])
            mine = [a for a in alerts if a["zone"] == z["name"]]
            text(im, f"{z['name']}: {mine[-1]['kind'].replace('_', ' ')}" if mine else z["name"], at, 0.6, INK, 1, ALERT if mine else BACK)
        return im

    def side(self, t, an, level, live, now, zones_on, alerts, trails, colors):
        im = np.full((self.h, PANEL, 3), BACK, np.uint8)
        x = text(im, f"{live[0]:.0f}" if live else str(len(now)), (20, 62), 1.6, INK, 2)
        text(im, "people, density estimate" if live else "people tracked", (x + 14, 40), 0.5, INK)
        text(im, f"{len(now)} tracked one by one" if live else "", (x + 14, 62), 0.45, DIM)
        text(im, f"{t:.1f} s", (PANEL - 80, 40), 0.5, DIM)
        pos = {int(r[1]): r[7:9] for r in now if int(r[1]) in trails}
        plan = self.plan.draw(an, level, zones_on, pos, trails, colors)
        im[90:90 + plan.shape[0], 20:20 + plan.shape[1]] = plan
        y = 90 + plan.shape[0] + 28
        text(im, "Floor plan from above. Color shows direction.", (20, y), 0.42, DIM)
        for name, c in list(an.counts.items())[:2]:
            y += 34
            text(im, f"{name}: {c['in']} in, {c['out']} out", (20, y), 0.6, ACCENT)
        y += 40
        for a in an.alerts[-4:][::-1]:
            if y + 25 > self.h:                      # no room left in a low picture
                break
            new = a in alerts
            x = text(im, f"{a['t']:.1f} s  {a['kind'].replace('_', ' ')}", (20, y), 0.5, ALERT if new else DIM, 1)
            y += 21
            text(im, a["text"][:60], (20, y), 0.45, INK if new else DIM)
            y += 30
        return im

    def frame(self, im, t, an, live, now, ok, boxes, recent):
        """now: this frame's rows; ok: which of them are on the plan; recent: the last seconds, for trails."""
        def on(a):                                   # fresh, or a zone that is still too full
            s = an.state.get((a["zone"], a["kind"]))
            return t - a["t"] < 4 or a["kind"] == "overcrowding" and s and s[2] and t - s[1] < 1
        alerts = [a for a in an.alerts if on(a)]
        zones_on = {a["zone"] for a in alerts}
        trails = {int(i): recent[recent[:, 1] == i][:, [0, 7, 8]] for i in now[ok, 1]}
        k = max(2, round(self.fps))
        colors = {i: heading_color((tr[-1, 1:] - tr[-k:][0, 1:]) / max((tr[-1, 0] - tr[-k:][0, 0]) / self.fps, 0.3)) for i, tr in trails.items()}
        trails = {i: [smooth(p) for p in pieces(tr[:, 1:], 0.8)] for i, tr in trails.items()}
        paths = {}
        for i in trails:
            b = recent[recent[:, 1] == i]
            parts = pieces(np.c_[(b[:, 2] + b[:, 4]) / 2, b[:, 3]], 0.25 * np.median(b[:, 5] - b[:, 3]) * max(1, 12 / self.fps))
            if parts and b[-1, 0] - b[0, 0] > self.fps / 2:
                paths[i] = [smooth(p) for p in parts]
        # people per square metre: averaged over the last seconds, or the density estimate in a crowd the boxes miss
        seen = live[2] if live else an.live[..., 0] / min(MEMORY, max(an.t - an.t0, 1.0))
        level = np.float32(cv2.GaussianBlur(seen, (3, 3), 0) / max(0.15, seen.max()))
        out = np.hstack([self.scene(im, level, now, boxes, zones_on, alerts, paths, colors),
                         self.side(t, an, level, live, now, zones_on, alerts, trails, colors)])
        if self.pipe is None:
            import imageio_ffmpeg
            self.pipe = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out.shape[1]}x{out.shape[0]}",
                 "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
                stdin=subprocess.PIPE)
        self.pipe.stdin.write(out.tobytes())

    def close(self):
        self.pipe.stdin.close()
        if self.pipe.wait():
            raise SystemExit("ffmpeg failed to write " + str(self.path))


def smooth(p, k=7):
    """Average each point with its neighbours, for drawing only: walking makes boxes bob up and down."""
    if len(p) < 3:
        return p
    k = min(k, len(p) // 2 * 2 - 1)
    q = np.pad(p, ((k // 2, k // 2), (0, 0)), "edge")
    return np.stack([np.convolve(q[:, c], np.ones(k) / k, "valid") for c in (0, 1)], 1)

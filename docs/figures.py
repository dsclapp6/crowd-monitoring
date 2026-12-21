"""Draws the four steps in README.md from one real moment of the demo run. Run from the project folder, after crowd.py configs/shibuya.json:
  python docs/figures.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).parent.parent))
from crowd import ROOT, Floor, blurred, density_estimates, get_fps, load_config, track
from render import pieces, smooth

FRAME, W, H = 675, 860, 560                     # one panel, drawn at twice the size it is shown
THEMES = {"light": ((255, 255, 255), (31, 35, 40), (225, 228, 232), (194, 24, 111)),
          "dark": ((13, 17, 23), (240, 246, 252), (38, 44, 52), (255, 63, 164))}     # paper, ink, thin lines, accent


def font(size):
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=1)


def direction(v, theme):
    """One color per walking direction, as in the demo. Darker on a white page."""
    if np.hypot(*v) < 0.25:
        return (110, 110, 110) if theme == "light" else (190, 190, 190)
    hue = int(np.degrees(np.arctan2(v[1], v[0])) % 360 / 2)
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[hue, *((225, 190) if theme == "light" else (150, 255))]]]), cv2.COLOR_HSV2RGB)[0, 0])


def tag(img, words, x, y):
    """White words on a picture, with a soft shadow so they read on light ground."""
    shadow = Image.new("L", img.size)
    ImageDraw.Draw(shadow).text((x, y), words, 255, font(30), anchor="ls", stroke_width=5)
    img.paste((0, 0, 0), mask=shadow.filter(ImageFilter.GaussianBlur(6)).point(lambda v: v * 0.85))
    ImageDraw.Draw(img).text((x, y), words, (255, 255, 255), font(30), anchor="ls")


def moment():
    """Everything the program knows about one frame: the blurred picture, who is where, their last seconds, and the density."""
    cfg = load_config(ROOT / "configs/shibuya.json")
    raw, floor, fps = dict(np.load(ROOT / "out/shibuya/raw.npz")), Floor(cfg["floor"]), get_fps(cfg)
    rows = track(raw, cfg, fps, floor)
    near = {**cfg, "start": FRAME - 10, "end": FRAME + 11}
    soft = next(im for n, im in blurred(near, raw, fps) if n == FRAME)
    now, dense = rows[rows[:, 0] == FRAME], density_estimates(raw, rows, cfg, floor)
    assert len(now) == 134 and abs(dense[FRAME][0] - 240) < 2                  # the numbers in the README and the demo
    trails = {}
    for i in now[:, 1]:
        t = rows[(rows[:, 1] == i) & (rows[:, 0] <= FRAME) & (rows[:, 0] > FRAME - 2.5 * fps)]
        if len(t) >= fps / 2:
            head = pieces(np.c_[(t[:, 2] + t[:, 4]) / 2, t[:, 3]], 0.25 * np.median(t[:, 5] - t[:, 3]))
            on = t[floor.inside(t[:, 7:9])]
            trails[i] = [smooth(p) for p in head], [smooth(p) for p in pieces(on[:, 7:9], 0.8)], (t[-1, 7:9] - t[0, 7:9]) / ((t[-1, 0] - t[0, 0]) / fps)
    d = raw["dens"][list(raw["dens_t"]).index(FRAME)]
    d = cv2.resize(cv2.GaussianBlur(d, (0, 0), 1.2), (d.shape[1] * 16, d.shape[0] * 16), interpolation=cv2.INTER_CUBIC)[:soft.shape[0], :soft.shape[1]]
    return cfg, floor, soft, now, trails, np.clip(d / np.percentile(d, 99.5), 0, 1)


def fit(soft, w, h, dim=0.8):
    """The street in gray, filling w x h, and the function that puts a spot of the original on it."""
    s = max(w / soft.shape[1], h / soft.shape[0])
    x0, y0 = (soft.shape[1] * s - w) / 2, (soft.shape[0] * s - h) / 2
    gray = cv2.cvtColor(cv2.cvtColor(soft, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)
    move = np.float32([[s, 0, -x0], [0, s, -y0]])
    place = lambda im: cv2.warpAffine(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), np.float32([[1, 0, -x0], [0, 1, -y0]]), (w, h))
    return (place(gray) * dim).astype(np.uint8), place, lambda p: np.reshape(p, (-1, 2)) @ move[:, :2].T + move[:, 2]


def paths(im, lines, color, width, dot):
    for p in lines:
        cv2.polylines(im, [(p * 8).astype(int)], False, color, width, cv2.LINE_AA, 3)
    if lines:
        cv2.circle(im, tuple((lines[-1][-1] * 8).astype(int).tolist()), dot * 8, color, -1, cv2.LINE_AA, 3)


def glow(im, level, color):
    """Dark where nobody is, the accent where it is full, near white at the very top."""
    v = level[..., None]
    col = np.where(v < 0.7, np.array(color, float), np.array(color) + (np.array([255, 235, 246]) - color) * (v - 0.7) / 0.3)
    a = 0.92 * np.sqrt(v)
    return (im * (1 - a) + col * a).clip(0, 255).astype(np.uint8)


def draw_map(floor, trails, paper, line, theme, w, h, dot=6):
    x0, y0, x1, y1 = floor.area
    s, im = h / (y1 - y0), np.full((h, w, 3), paper, np.uint8)
    put = lambda p: (np.reshape(p, (-1, 2)) - [(x0 + x1) / 2, y0]) * s + [w / 2, 0]
    for m in range(-60, 61, 5):                 # a line every 5 m
        a, b = put([m, m])[0].astype(int)
        cv2.line(im, (a, 0), (a, h), line, 2)
        cv2.line(im, (0, b), (w, b), line, 2)
    for _, spots, v in trails.values():
        paths(im, [put(p) for p in spots], direction(v, theme), 2, dot)
    return im


def main():
    cfg, floor, soft, now, trails, dens = moment()
    street, place, at = fit(soft, W, H)
    for theme, (paper, ink, line, accent) in THEMES.items():
        found, followed = street.copy(), street.copy()
        for b in now[:, 2:6]:
            a, c = at(b.reshape(2, 2)).astype(int).tolist()
            cv2.rectangle(found, a, c, THEMES["dark"][3], 2, cv2.LINE_AA)
        for head, _, v in trails.values():
            paths(followed, [at(p) for p in head], direction(v, "dark"), 3, 6)
        plan = draw_map(floor, trails, paper, line, theme, W, H)
        panels = [Image.fromarray(p) for p in (found, followed, plan, glow(street, place(dens), THEMES["dark"][3]))]
        tag(panels[1], "134 followed one by one", 20, H - 22)
        tag(panels[3], "about 240 people", 20, H - 22)
        for phone in (False, True):
            across, pw = (1, 720) if phone else (2, W)
            ph, gap, top, size = round(H * pw / W), 40, 64, 34
            sheet = Image.new("RGB", (across * pw + (across - 1) * gap, (4 // across) * (ph + top + gap) - gap), paper)
            for k, (name, p) in enumerate(zip(("Find", "Follow", "Map", "Estimate"), panels)):
                x, y = k % across * (pw + gap), k // across * (ph + top + gap)
                d = ImageDraw.Draw(sheet)
                d.text((x, y + 36), str(k + 1), accent, font(size), anchor="ls")
                d.text((x + 34, y + 36), name, ink, font(size), anchor="ls")
                sheet.paste(p.resize((pw, ph), Image.LANCZOS), (x, y + top))
            sheet.save(ROOT / f"docs/how-it-works-{'phone-' * phone}{theme}.webp", quality=84, method=6)


if __name__ == "__main__":
    main()

"""Draws docs/steps.jpg from a real frame of the demo run. Run from the project folder, after crowd.py configs/shibuya.json:
  python docs/figures.py"""
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from crowd import ROOT, Floor, density_estimates, frames, get_fps, load_config, track
from render import INK, Renderer, glow, heading_color, text

FRAME, CROP, GAP = 675, (560, 200, 1360, 700), 16          # the crop in the original picture: x0, y0, x1, y1


def main():
    cfg = load_config(ROOT / "configs/shibuya.json")
    raw, floor, fps = dict(np.load(ROOT / "out/shibuya/raw.npz")), Floor(cfg["floor"]), get_fps(cfg)
    rows, (x0, y0, x1, y1) = track(raw, cfg, fps, floor), CROP
    dense = density_estimates(raw, rows, cfg, floor)
    view = Renderer({**cfg, "zones": [], "lines": []}, floor, raw["shape"], fps, None)
    view.scale, view.w, view.h, view.boxes, view.faces = 1.0, raw["shape"][1], raw["shape"][0], deque(maxlen=5), deque(maxlen=5)
    for n, im in frames(cfg):                              # the few frames before too: the face blur uses them
        if n > FRAME - 5:
            soft = view.scene(im, np.zeros((2, 2), np.float32), np.zeros((0, 9)), raw["dets"][raw["index"] == n], (), [], {}, {})
        if n == FRAME:
            break
    now = rows[rows[:, 0] == FRAME]
    recent = rows[(rows[:, 0] <= FRAME) & (rows[:, 0] > FRAME - 2 * fps)]
    found, followed = soft.copy(), soft.copy()
    for b in now[:, 2:6].astype(int):
        cv2.rectangle(found, tuple(b[:2].tolist()), tuple(b[2:].tolist()), (62, 136, 240), 2, cv2.LINE_AA)
    plan = np.full((y1 - y0, x1 - x0, 3), (34, 27, 22), np.uint8)
    s = min((y1 - y0) / 17.5, (x1 - x0) / 26)
    for i in now[:, 1]:
        t = recent[recent[:, 1] == i]
        if len(t) < fps / 2:
            continue
        col = heading_color((t[-1, 7:9] - t[0, 7:9]) / ((t[-1, 0] - t[0, 0]) / fps))
        head, spot = np.c_[(t[:, 2] + t[:, 4]) / 2, t[:, 3]], (t[:, 7:9] - [-13, 4]) * s
        for img, p, size in ((followed, head, 6), (plan, spot, 6)):
            leap = np.linalg.norm(np.diff(p, axis=0), axis=1) > (40 if img is followed else s)
            for part in np.split(p, np.flatnonzero(leap) + 1):
                cv2.polylines(img, [part.astype(int)], False, col, 3 if img is followed else 2, cv2.LINE_AA)
            cv2.circle(img, tuple(p[-1].astype(int).tolist()), size, col, -1, cv2.LINE_AA)
    d = raw["dens"][list(raw["dens_t"]).index(FRAME)]
    d = cv2.resize(cv2.GaussianBlur(d, (0, 0), 1.2), (d.shape[1] * 16, d.shape[0] * 16), interpolation=cv2.INTER_CUBIC)[:view.h, :view.w]
    heat = glow(soft, d / np.percentile(d, 99.5), 0.85)
    assert FRAME in dense and abs(dense[FRAME][0] - 240) < 2          # the count the README and the demo show
    tiles = []
    for k, (img, label) in enumerate(((found, "Find"), (followed, "Follow"), (plan, "Map"), (heat, "Estimate"))):
        img = img if img is plan else img[y0:y1, x0:x1]
        img = img.copy()
        text(img, f"{k + 1}  {label}", (26, 50), 1.1, INK, 2, (23, 17, 13))
        tiles.append(img)
    side = np.full((y1 - y0, GAP, 3), 255, np.uint8)
    top, low = np.hstack([tiles[0], side, tiles[1]]), np.hstack([tiles[2], side, tiles[3]])
    cv2.imwrite(str(ROOT / "docs/steps.jpg"), np.vstack([top, np.full((GAP, top.shape[1], 3), 255, np.uint8), low]), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()

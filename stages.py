"""Draws the four pictures under "How it's built" from the real data of one moment in the hospital: python stages.py"""
import colorsys

import cv2
import numpy as np

from export import ROOT, SCENES, hospital_plan
from track import load, pieces

W, H = 640, 400
MOMENT, SPAN, CAMERA = 300, 80, 0            # moments are ten to the second; the paths show the 8 seconds up to MOMENT
LIMBS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
hue = lambda i: tuple(int(255 * v) for v in colorsys.hsv_to_rgb(i * 0.381966 % 1, 0.75, 1))[::-1]


def cut(im, x, y, scale):
    """A W x H picture whose middle is x, y of `im`."""
    M = np.array([[scale, 0, W / 2 - x * scale], [0, scale, H / 2 - y * scale]])
    return cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC), M


def main():
    folder, out = ROOT / "data" / "hospital", ROOT / "web" / "steps"
    out.mkdir(exist_ok=True)
    names, views, first, step, fps = load(folder)
    done, of = np.load(folder / "tracks.npz"), pieces(views, step / fps)
    save = lambda name, im: cv2.imwrite(str(out / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 85])

    v = views[CAMERA]
    film = cv2.VideoCapture(str(folder / f"{names[CAMERA]}.mp4"))
    film.set(cv2.CAP_PROP_POS_FRAMES, first + MOMENT * step)
    im, now = film.read()[1], np.flatnonzero((v["k"] == MOMENT) & (v["conf"] > 0.5))
    for r in now:
        x0, y0, x1, y1 = v["box"][r].astype(int)
        cv2.rectangle(im, (x0, y0), (x1, y1), (110, 230, 110), 4)
        j = v["joints"][r]
        for a, b in LIMBS:
            if min(j[a, 2], j[b, 2]) > 0.35:
                cv2.line(im, *(tuple(int(q) for q in j[i, :2]) for i in (a, b)), (0, 176, 255), 5, cv2.LINE_AA)
    middle = v["box"][now].reshape(-1, 2, 2).mean((0, 1))
    save("find", cut(im, min(max(middle[0], 864), 1056), min(max(middle[1], 540), 540), H / 1080 * 1.0)[0])

    plan, _, to, px = hospital_plan(folder, SCENES["hospital"]["crop"])
    recent = [np.flatnonzero((q["k"] <= MOMENT) & (q["k"] > MOMENT - SPAN) & q["good"]) for q in views]
    spots = np.array([to(p) for q, r in zip(views, recent) for p in q["xy"][r]])
    base, M = cut(plan, *np.median(spots, 0), 1.0)
    pt = lambda p: tuple(int(q) for q in M @ [*to(p), 1])

    im = base.copy()
    for i, q in enumerate(views):
        for r in np.flatnonzero((q["k"] == MOMENT) & q["good"]):
            size, turn = np.linalg.eigh(q["C"][r])
            axes = tuple(int(max(2 * np.sqrt(s) * px, 3)) for s in size[::-1])
            layer = im.copy()
            angle = -np.degrees(np.arctan2(turn[1, 1], turn[0, 1]))
            cv2.ellipse(layer, pt(q["xy"][r]), axes, angle, 0, 360, hue(i), -1, cv2.LINE_AA)
            im = cv2.addWeighted(layer, 0.45, im, 0.55, 0)
            cv2.circle(im, pt(q["xy"][r]), 4, hue(i), -1, cv2.LINE_AA)
    save("place", im)

    im = base.copy()
    for i, (q, r) in enumerate(zip(views, recent)):
        for p in np.unique(of[i][r][of[i][r] >= 0]):
            line = [pt(q["xy"][n]) for n in r if of[i][n] == p]
            cv2.polylines(im, [np.array(line)], False, hue(int(p)), 2, cv2.LINE_AA)
    save("follow", im)

    im = base.copy()
    for p in np.unique(done["path"][:, 0]):
        q = done["path"][(done["path"][:, 0] == p) & (done["path"][:, 1] <= MOMENT) & (done["path"][:, 1] > MOMENT - SPAN)]
        if len(q):
            cv2.polylines(im, [np.array([pt(x) for x in q[:, 2:4]])], False, hue(int(p)), 3, cv2.LINE_AA)
            cv2.circle(im, pt(q[-1, 2:4]), 7, hue(int(p)), -1, cv2.LINE_AA)
            cv2.circle(im, pt(q[-1, 2:4]), 7, (20, 20, 20), 1, cv2.LINE_AA)
    save("link", im)


if __name__ == "__main__":
    main()

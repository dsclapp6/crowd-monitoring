"""Makes the files the web page plays: one video with all cameras side by side, a floor plan and everyone's paths.

  python export.py      -> web/clips/hospital.mp4, .json, .jpg (plan)"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from people import Camera
from track import load

ROOT = Path(__file__).parent
OUT = ROOT / "web" / "clips"
W, H = 640, 360                                     # one camera's picture in the video, three across and two down
CROP = (-49.0, -4.8, 21.3, 24.4)                    # x0, y0, x1, y1 of the plan in meters


def smoothed(a, width=1.5):
    """Averages over neighboring moments, looking both ways, without shifting anything in time."""
    r = int(3 * width)
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / width) ** 2)
    pad = np.pad(a, ((r, r), (0, 0)), "edge")
    return np.stack([np.convolve(c, g / g.sum(), "valid") for c in pad.T], 1)


def spells(k, box, rate, fill=1.0, least=0.5):
    """One person's boxes in one camera -> unbroken spells of smooth boxes. Gaps up to `fill` seconds are filled."""
    k, i = np.unique(k, return_index=True)
    box = np.c_[(box[i, 0] + box[i, 2]) / 2, (box[i, 1] + box[i, 3]) / 2, box[i, 2] - box[i, 0], box[i, 3] - box[i, 1]]
    for part in np.split(np.arange(len(k)), np.flatnonzero(np.diff(k) > fill * rate) + 1):
        if len(part) < least * rate:
            continue
        ks = np.arange(k[part[0]], k[part[-1]] + 1)
        b = smoothed(np.stack([np.interp(ks, k[part], c) for c in box[part].T], 1))
        yield int(ks[0]), np.c_[b[:, :2] - b[:, 2:] / 2, b[:, 2:]]


def hospital_plan(folder, crop, px=25.044):
    """The plan that comes with the scene, cut to `crop`, and where on it one can walk."""
    s = json.loads((folder / "calibration.json").read_text())["sensors"][0]
    t = s["translationToGlobalCoordinates"]
    im = cv2.imread(str(folder / "map.png"))
    x0, x1 = (round((x + t["x"]) * px) for x in (crop[0], crop[2]))
    y0, y1 = (round(im.shape[0] - (y + t["y"]) * px) for y in (crop[3], crop[1]))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, im.shape[1]), min(y1, im.shape[0])
    im = im[y0:y1, x0:x1]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    floor = cv2.morphologyEx(((hsv[..., 1] < 45) & (hsv[..., 2] > 40)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, of, stats, _ = cv2.connectedComponentsWithStats(1 - floor)       # beds, chairs and lamps do not block a view
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 3500:
            floor[of == i] = 1
    to = lambda p: np.array([(p[0] + t["x"]) * px - x0, (H0 - (p[1] + t["y"]) * px) - y0])
    H0 = 1080
    im = cv2.addWeighted(im, 0.45, cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), 0.55, 6)
    return im, floor, to, px


def view(cam, floor, to, reach=40):
    """The part of the floor a camera looks over, up to the walls: its picture's middle line cast across the plan."""
    inverse, edge = np.linalg.inv(cam.P[:, :3]), []
    for u in np.linspace(0, 1920, 160):
        r = inverse @ [u, 540, 1]
        r = r[:2] * np.sign(cam.P[2, :3] @ r) / np.linalg.norm(r[:2])
        end = 0
        for d in np.arange(0.2, reach, 0.05):
            x, y = to(cam.at[:2] + r * d).astype(int)
            if not (0 <= y < floor.shape[0] and 0 <= x < floor.shape[1]) or (d > 1.5 and not floor[y, x]):
                break
            end = d
        edge.append(to(cam.at[:2] + r * end).round().astype(int).tolist())
    return [to(cam.at[:2]).round().astype(int).tolist(), *edge]


def film(folder, names, first, step, fps, moments, out):
    """All cameras in one picture, so they cannot run apart. Every second frame is enough and halves the file."""
    frames = moments * step
    pipe = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{3 * W}x{2 * H}", "-r", str(fps), "-i", "-",
                             "-vf", f"fps={fps / 2},hqdn3d=4:4:9:9", "-c:v", "libx264", "-preset", "slow", "-crf", "31", "-g", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                            stdin=subprocess.PIPE)
    caps = [cv2.VideoCapture(str(folder / f"{n}.mp4")) for n in names]
    for c in caps:
        c.set(cv2.CAP_PROP_POS_FRAMES, first)
    sheet = np.zeros((2 * H, 3 * W, 3), np.uint8)
    for f in range(frames):
        for i, c in enumerate(caps):
            ok, im = c.read()
            if not ok:
                break
            sheet[i // 3 * H:(i // 3 + 1) * H, i % 3 * W:(i % 3 + 1) * W] = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        pipe.stdin.write(sheet.tobytes())
    pipe.stdin.close()
    if pipe.wait():
        sys.exit("ffmpeg failed")


def main(scene="hospital", video=True):
    folder = ROOT / "data" / scene
    OUT.mkdir(parents=True, exist_ok=True)
    names, views, first, step, fps = load(folder)
    done, rate = np.load(folder / "tracks.npz"), fps / step
    moments = int(max(v["k"].max() for v in views)) + 1
    im, floor, to, px = hospital_plan(folder, CROP)
    cv2.imwrite(str(OUT / f"{scene}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 82])
    cal = {s["id"]: s for s in json.loads((folder / "calibration.json").read_text())["sensors"]}
    cams = [dict(name=str(i + 1), view=view(Camera(cal[n]["cameraMatrix"]), floor, to)) for i, n in enumerate(names)]
    people = []
    for p in np.unique(done["path"][:, 0]).astype(int):
        path = done["path"][done["path"][:, 0] == p]
        seen = []
        for i, (n, v) in enumerate(zip(names, views)):
            r = np.flatnonzero(done[f"person_{n}"] == p)
            if len(r):
                seen += [dict(cam=i, start=k, box=(b * W / 1920).round(1).ravel().tolist()) for k, b in spells(v["k"][r], v["box"][r], rate)]
        if not seen:
            continue
        xy = np.array([to(q) for q in path[:, 2:4]]).round(1)
        gaps = path[:, 4] > 1.0                          # out of every camera for more than a second: the place is a guess
        edges = np.flatnonzero(np.diff(np.r_[0, gaps, 0]))
        people.append(dict(start=int(path[0, 1]), at=xy.ravel().tolist(), unseen=(edges + int(path[0, 1])).reshape(-1, 2).tolist(), seen=seen))
    people.sort(key=lambda q: q["start"])
    data = dict(rate=rate, fps=fps / 2, seconds=moments / rate, plan=[im.shape[1], im.shape[0]], meter=px, cams=cams, people=people)
    if (folder / "score.json").exists():
        data["score"] = json.loads((folder / "score.json").read_text())
    (OUT / f"{scene}.json").write_text(json.dumps(data, separators=(",", ":")))
    if video:
        film(folder, names, first, step, fps, moments, OUT / f"{scene}.mp4")
    print(scene, len(people), "people,", [f"{f.name} {f.stat().st_size / 1e6:.1f} MB" for f in sorted(OUT.glob(scene + ".*"))])


if __name__ == "__main__":
    main(video="--no-video" not in sys.argv)

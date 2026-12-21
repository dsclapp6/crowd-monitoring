"""Writes the website's sample clip, with heads blurred and nothing drawn on it, and what the website's own networks see in that clip:
web/sample/madero.mp4, poster.jpg, boxes.bin and sample.json. The numbers come from the published file, looked at the way the
page's "Count this street" button does, so the opening and the button agree.
Run after  python crowd.py configs/madero.json  (it stops after finding people, which is all this needs)."""
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from crowd import ROOT, frames, get_fps, load_config
from density import DensityCounter
from detector import Detector, tiles
from render import find_faces

W, H = 1920, 1080
RATE, POSTER = 25 / 3, 42                               # looks a second, as in web/app.js, and the look shown as a still
SMALL = 8                                               # pixels: a head this short in the published clip has a face about 5 wide, and stays as it is
out = ROOT / "web/sample"
clip = out / "madero.mp4"
ffmpeg = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]


def expected(y):
    """Head height at this height in the published picture. The street is flat, so it grows steadily downwards, and faster near
    the camera, which looks down on people there. Fitted to people standing free and to the faces found."""
    size = np.maximum(0.0893 * (y - 170), 3)
    return size * np.clip(size / 20, 1, 2)


def heads(boxes, faces):
    """Middle and height of each head. Half-hidden people have short boxes and groups have wide ones, so perspective sets the size."""
    x0, y0, x1, y1 = boxes.T
    wide = np.where(expected(y0) > 30, 1.4, 3)           # near the camera a head can lean to either side, so cover the whole width
    size = np.clip(np.maximum((y1 - y0) / 7.5, (x1 - x0) / wide), expected(y0), 1.6 * expected(y0))
    faces = faces[(faces[:, 1] < 250) | (faces[:, 3] < 0.25 * (faces[:, 1] - 170))]      # carts and coats, not faces; posters above the street stay
    x, y, w, h = faces.T
    return np.r_[np.c_[(x0 + x1) / 2, y0 + 0.55 * size, size], np.c_[x + w / 2, y + 0.42 * h, np.maximum(1.25 * h, expected(y))]]


def blur(im, found):
    """Blur each head in proportion to its size, so that near or far it keeps no more detail than one a few pixels tall."""
    result, level = im.astype(np.float32), np.floor(np.log(found[:, 2]) / math.log(1.2)).astype(int)
    for k in np.unique(level):
        size, mask = 1.2 ** (k + 1), np.zeros(im.shape[:2], np.uint8)
        for x, y, s in found[level == k]:
            cv2.ellipse(mask, (round(x), round(y)), (round(0.7 * s) + 1, round(0.8 * s) + 1), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(cv2.dilate(mask, None), (0, 0), max(0.6, 0.05 * size))[..., None] / 255
        result = result * (1 - mask) + cv2.GaussianBlur(im, (0, 0), size * (0.15 if size > 24 else 0.1)) * mask
    return result.astype(np.uint8)


def write(cfg, fps):
    raw, every = np.load(ROOT / "out/madero/raw.npz"), 2     # 30 frames a second look the same and keep the file small
    scale = W / raw["shape"][1]
    dets, index = raw["dets"], raw["index"]
    first = int(raw["frames"][0])
    published = lambda: ((n, im) for n, im in frames(cfg) if (n - first) % every == 0)
    seen, still = {}, first + every * int(POSTER / RATE * fps / every + 1e-6)
    with ThreadPoolExecutor(3) as pool:                  # a few at a time: 4K frames are big
        batch = []
        for n, im in published():
            batch.append((n, pool.submit(find_faces, im)))
            if len(batch) == 6:
                seen.update((k, f.result()) for k, f in batch)
                batch = []
        seen.update((k, f.result()) for k, f in batch)
    found = {n: heads(dets[index == n, :4] * scale, f * scale) for n, f in seen.items()}
    pipe = subprocess.Popen([*ffmpeg, "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps / every), "-i", "-",
                             "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                             "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-g", "30", "-threads", "3", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clip)], stdin=subprocess.PIPE)
    for n, im in published():
        here = [found[n]]
        for k, f in found.items():                       # a head found just before or after, with none near it now, was probably missed
            gap = abs(k - n) / fps
            if 0 < gap <= 0.3:
                apart = np.hypot(f[:, None, 0] - found[n][None, :, 0], f[:, None, 1] - found[n][None, :, 1]).min(1)
                here.append(f[(apart > f[:, 2] * (0.4 + 5 * gap)) | (f[:, 2] > 24) & (gap <= 0.1)])      # near the camera a box that jumps for one frame would bare a face
        here = np.concatenate(here)
        im = blur(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), here[here[:, 2] >= SMALL])
        if n == still:
            cv2.imwrite(str(out / "poster.jpg"), cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 72])
        pipe.stdin.write(im.tobytes())
    pipe.stdin.close()
    assert pipe.wait() == 0
    return fps / every, len(found)


def looks(fps, count):
    """The published frames that the page looks at. ffmpeg decodes them, because it reads the colors the way browsers do."""
    want = [int(n / RATE * fps + 1e-6) for n in range(int(count / fps * RATE))]
    pipe = subprocess.Popen([*ffmpeg, "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    every = [np.frombuffer(pipe.stdout.read(W * H * 3), np.uint8).reshape(H, W, 3) if k in want else pipe.stdout.read(W * H * 3) for k in range(count)]
    assert pipe.wait() == 0
    return [every[k] for k in want]


def choose_tile(look, ims):
    """Tile size for people tall enough to find, chosen like chooseTile in web/app.js."""
    tall = []
    for share in (0, 0.5, 0.95):
        for look.tile in (W, W // 2):
            b = look(ims[int(share * len(ims))])
            tall += (b[:, 3] - b[:, 1])[b[:, 4] > 0.5].tolist()
    tile = min(W, max(256, 640 * sorted(tall)[len(tall) // 2] / 120))
    while tile < W and len(tiles(W, H, round(tile))) > 12:
        tile = min(W, tile * 1.05)
    return round(tile)


if __name__ == "__main__":
    cfg = load_config(ROOT / "configs/madero.json")
    out.mkdir(parents=True, exist_ok=True)
    fps, count = write(cfg, get_fps(cfg))
    ims, look, people = looks(fps, count), Detector(ROOT / "models/dfine-small", 640), DensityCounter()
    look.tile = choose_tile(look, ims)
    boxes = [np.round(look(im) * [10, 10, 10, 10, 1000]).clip(0, 65535).astype("<u2") for im in ims]
    dense = []
    for n in range(0, len(ims), round(RATE)):            # the page reads a density map once a second, from a picture 1600 wide
        d = people(cv2.resize(ims[n], (1600, 900), interpolation=cv2.INTER_AREA))
        dense.append([n, *d.shape, 16 * W / 1600, np.round(d.ravel() * 1000).astype(int).tolist()])
    np.concatenate(boxes).tofile(out / "boxes.bin")
    (out / "sample.json").write_text(json.dumps({"fps": RATE, "w": W, "h": H, "seconds": count / fps, "posterFrame": POSTER,
                                                 "sizes": [len(b) for b in boxes], "dense": dense}, separators=(",", ":")))
    print(len(ims), "looks, tile", look.tile, "estimates", [round(sum(d[4]) / 1000) for d in dense])

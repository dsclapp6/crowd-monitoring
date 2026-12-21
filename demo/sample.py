"""Writes the website's sample clip, with heads blurred and nothing drawn on it, and the boxes the website's own network finds in it:
web/sample/madero.mp4, poster.jpg, boxes.bin and sample.json.
Run after  python crowd.py configs/madero.json  (it stops after finding people, which is all this needs)."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from crowd import ROOT, blurred, frames, get_fps, load_config
from density import DensityCounter
from detector import Detector

SIZE, POSTER, RATE = (1280, 720), 300, 25 / 3          # the website looks at about this many frames a second
out = ROOT / "web/sample"
out.mkdir(parents=True, exist_ok=True)


def write(name, size, poster=None):
    """Save a blurred clip for the website, and one frame of it as a still if asked."""
    cfg = load_config(ROOT / f"configs/{name}.json")
    fps = get_fps(cfg)
    every = 2 if fps > 40 else 1                         # 30 frames a second look the same and keep the file small
    pipe = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % size, "-r", str(fps / every), "-i", "-",
                             "-c:v", "libx264", "-preset", "slow", "-crf", "31", "-g", "30", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
    for k, (n, im) in enumerate(blurred(cfg, dict(np.load(ROOT / f"out/{name}/raw.npz")), fps)):
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        if k == poster:
            cv2.imwrite(str(out / "poster.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if k % every:
            continue
        pipe.stdin.write(im.tobytes())
    pipe.stdin.close()
    assert pipe.wait() == 0
    return cfg, fps


cfg, fps = write("madero", SIZE, POSTER)
step = max(1, round(fps / RATE))

# what the website's own small network sees in the original clip, every few frames, so the page has a result to show at once
look, count, sizes, boxes, dense = Detector(ROOT / "models/dfine-small", 640, 640), DensityCounter(), [], [], []
for k, (n, im) in enumerate(frames(cfg)):
    if k % step:
        continue
    im = cv2.resize(im, (1920, round(1920 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA) if im.shape[1] > 1920 else im      # the page also looks at 1920 at most
    h, w = im.shape[:2]
    b = look(im)
    sizes.append(len(b))
    boxes.append(np.round(b * [10, 10, 10, 10, 1000]).clip(0, 65535).astype("<u2"))
    if (len(sizes) - 1) % round(fps / step) == 0:       # the page reads a density map once a second
        d = count(im)
        dense.append([len(sizes) - 1, *d.shape, 16, np.round(d.ravel() * 1000).astype(int).tolist()])
np.concatenate(boxes).tofile(out / "boxes.bin")
(out / "sample.json").write_text(json.dumps({"fps": fps / step, "w": w, "h": h, "seconds": (k + 1) / fps, "posterFrame": POSTER // step,
                                             "sizes": sizes, "dense": dense}, separators=(",", ":")))
print(len(sizes), "frames", sum(sizes), "boxes")

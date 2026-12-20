"""Writes the website's two sample clips, with heads blurred and nothing drawn on them, and the boxes found in the first:
web/sample/shibuya.mp4, poster.jpg, boxes.bin, sample.json and crossing.mp4.
Run after  python crowd.py configs/shibuya.json  and  python crowd.py configs/crossing.json
(the second stops after finding people, which is all this needs)"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from analytics import Floor
from crowd import ROOT, blurred, frames, get_fps, load_config
from density import DensityCounter
from detector import Detector

SIZE, POSTER = (1280, 720), 120
out = ROOT / "web/sample"
out.mkdir(parents=True, exist_ok=True)


def write(name, size, poster=None):
    """Save a blurred clip for the website, and one frame of it as a still if asked."""
    cfg = load_config(ROOT / f"configs/{name}.json")
    fps = get_fps(cfg)
    pipe = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % size, "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-preset", "slow", "-crf", "29", "-g", "12", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
    for k, (n, im) in enumerate(blurred(cfg, dict(np.load(ROOT / f"out/{name}/raw.npz")), fps)):
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        if k == poster:
            cv2.imwrite(str(out / "poster.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 72])
        pipe.stdin.write(im.tobytes())
    pipe.stdin.close()
    assert pipe.wait() == 0
    return cfg, fps


write("crossing", (1600, 900))                             # the clip the page runs live: blurring hides almost nobody from its network
cfg, fps = write("shibuya", SIZE, POSTER)                  # the picture the page opens on

# what the website's own small network sees in the original clip, every third frame, so the page has a result to show at once
look, count, sizes, boxes, dense = Detector(ROOT / "models/dfine-small", 640, 640), DensityCounter(), [], [], []
for k, (n, im) in enumerate(frames(cfg)):
    if k % 3:
        continue
    b = look(im)
    sizes.append(len(b))
    boxes.append(np.round(b * [10, 10, 10, 10, 1000]).clip(0, 65535).astype("<u2"))
    if len(sizes) % 8 == 1:
        d = count(im)
        dense.append([len(sizes) - 1, *d.shape, 16, np.round(d.ravel() * 1000).astype(int).tolist()])
np.concatenate(boxes).tofile(out / "boxes.bin")
h, w = im.shape[:2]
floor, gate, zone = Floor(cfg["floor"]), cfg["lines"][0], cfg["zones"][0]
onto = lambda p: np.round(floor.to_image(p), 1).tolist()
(out / "sample.json").write_text(json.dumps({"fps": fps / 3, "w": w, "h": h, "seconds": (k + 1) / fps, "posterFrame": POSTER // 3, "H": floor.H.tolist(), "line": onto([gate["a"], gate["b"]]),
                                             "area": onto(zone["polygon"]), "limit": 42, "sizes": sizes, "dense": dense}, separators=(",", ":")))
print(len(sizes), "frames", sum(sizes), "boxes")

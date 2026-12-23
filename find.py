"""Finds the people in every camera's video: boxes, joints and clothing colors, ten times a second.

  python find.py data/hospital [first second] [last second]      -> data/hospital/found/<camera>.npz

Two ready-made models do this part: D-FINE finds the boxes, RTMPose the 26 joints of each person."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms

ROOT = Path(__file__).parent
RATE = 10                                   # looks a second
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
SEEN = 0.35                                 # how sure the model must be of a joint
SHOULDERS, HIPS, KNEES, ANKLES, TOP, NECK = (5, 6), (11, 12), (13, 14), (15, 16), 17, 18


class Boxes:
    SIZE = 960                              # the longer side in pixels after resizing

    def __init__(self):
        from transformers import AutoModelForObjectDetection
        self.net = AutoModelForObjectDetection.from_pretrained(ROOT / "models/dfine-large", local_files_only=True).eval().to(DEVICE)
        self.person = next(int(k) for k, v in self.net.config.id2label.items() if v.lower() == "person")

    @torch.inference_mode()
    def __call__(self, im, conf=0.3):
        """BGR picture -> rows of x0, y0, x1, y1, confidence."""
        h, w = im.shape[:2]
        s = self.SIZE / max(h, w)
        nw, nh = (max(32, round(v * s / 32) * 32) for v in (w, h))
        x = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)[..., ::-1]
        x = torch.from_numpy(x.transpose(2, 0, 1).copy()).float().div(255)[None].to(DEVICE)
        out = self.net(pixel_values=x)
        p = out.logits[0].sigmoid()[:, self.person].cpu().numpy()
        b = out.pred_boxes[0].cpu().numpy()[p >= conf] * [w, h, w, h]       # center, width and height
        b = np.c_[b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2, p[p >= conf]]
        return b[nms(torch.tensor(b[:, :4]), torch.tensor(b[:, 4]), 0.7).numpy()]


class Joints:
    W, H = 288, 384

    def __init__(self):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.log_severity_level = 3
        o.add_free_dimension_override_by_name("batch", 1)
        have = [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider") if p in ort.get_available_providers()]
        have = [(p, {"ModelFormat": "NeuralNetwork", "MLComputeUnits": "ALL"}) if p[0] == "C" and "ML" in p else p for p in have]
        self.net = ort.InferenceSession(str(ROOT / "models/rtmpose-x.onnx"), o, providers=[*have, "CPUExecutionProvider"])

    def __call__(self, im, box):
        """26 rows of x, y, confidence for the person in the box."""
        x0, y0, x1, y1 = box[:4]
        s = 1.25 * max((x1 - x0) / self.W, (y1 - y0) / self.H)
        M = np.array([[s, 0, (x0 + x1) / 2 - s * self.W / 2], [0, s, (y0 + y1) / 2 - s * self.H / 2]])
        c = cv2.warpAffine(im, M, (self.W, self.H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        c = ((c[..., ::-1] - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]).transpose(2, 0, 1)
        x, y = self.net.run(None, {"input": c[None].astype(np.float32)})
        return np.c_[x[0].argmax(1) / 2 * s + M[0, 2], y[0].argmax(1) / 2 * s + M[1, 2], np.minimum(x[0].max(1), y[0].max(1)).clip(0, 1)]


def colors(im, joints):
    """Colors of the top of the head (hat or hair), the upper and the lower body, as three histograms.
    A part that is not in view is left at zero."""
    out = np.zeros((3, 72), np.float32)
    mid = lambda pair: joints[list(pair), :2].mean(0)
    for k, (a, b) in enumerate((((TOP,), (NECK,)), (SHOULDERS, HIPS), (HIPS, KNEES))):
        if min(joints[list(a + b), 2]) < SEEN:
            continue
        p, q = mid(a), mid(b)
        if k == 0:
            q = p + 0.3 * (q - p)                           # above the eyes
        long = np.linalg.norm(q - p)
        n = 24
        along = np.linspace(0.15, 0.85, n)[:, None, None]
        across = np.linspace(-0.22, 0.22, 12)[None, :, None] * long * (3 if k == 0 else 1)
        side = np.array([-(q - p)[1], (q - p)[0]]) / max(long, 1)
        at = np.round(p + along * (q - p) + across * side).astype(int).reshape(-1, 2)
        at = at[(at >= 0).all(1) & (at < [im.shape[1], im.shape[0]]).all(1)]
        if long < (4 if k == 0 else 12) or len(at) < 100:
            continue
        hsv = cv2.cvtColor(im[at[:, 1], at[:, 0]][None], cv2.COLOR_BGR2HSV)[0].astype(int)
        h, s, v = hsv.T
        i = (h * 8 // 180) * 9 + (s * 3 // 256) * 3 + v * 3 // 256
        i[s < 40] %= 9                                      # gray has no hue worth trusting
        out[k] = np.bincount(i, minlength=72) / len(i)
    return out


def main(folder, first=0, last=1e9):
    folder = Path(folder)
    (folder / "found").mkdir(exist_ok=True)
    detect, joints = Boxes(), Joints()
    for video in sorted(folder.glob("Camera_*.mp4")):
        out = folder / "found" / f"{video.stem}.npz"
        if out.exists():
            continue
        cap, rows, kps, looks, n = cv2.VideoCapture(str(video)), [], [], [], 0
        fps = cap.get(cv2.CAP_PROP_FPS)
        step = round(fps / RATE)
        while cap.grab() and n < last * fps:
            if n >= first * fps and n % step == 0:
                im = cap.retrieve()[1]
                for b in detect(im):
                    if b[3] - b[1] < 40:
                        continue
                    j = joints(im, b)
                    rows.append((n, *b))
                    kps.append(j)
                    looks.append(colors(im, j))
                if n % (step * 200) == 0:
                    print(f"  {video.stem} {n / fps:.0f} s", flush=True)
            n += 1
        size = [cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)]
        np.savez_compressed(out, rows=np.array(rows, np.float32), joints=np.array(kps, np.float32), looks=np.array(looks, np.float32),
                            fps=fps, step=step, frames=n, size=size)
        print(f"{video.stem}: {len(rows)} boxes", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(float, sys.argv[2:]))

"""Finds people: picture in, boxes out. D-FINE (https://github.com/Peterande/D-FINE, Apache-2.0) with its published
weights, which learned from everyday photos. Cutting a big picture into tiles keeps distant people large enough to see."""
import math

import cv2
import numpy as np
import torch
from torchvision.ops import nms

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
OVERLAP = 0.25          # of a tile, so that a person cut by one tile is whole in the next


def tiles(w, h, size):
    """Corners of overlapping squares that cover the picture."""
    def starts(length):
        if length <= size:
            return [0]
        n = math.ceil((length - OVERLAP * size) / (size * (1 - OVERLAP)))
        return np.linspace(0, length - size, n).round().astype(int).tolist()
    return [(x, y, min(w, x + size), min(h, y + size)) for y in starts(h) for x in starts(w)]


class Detector:
    def __init__(self, weights, size=1280, tile=None):
        """size: the longer side in pixels after resizing. tile: cut the picture into squares this big first."""
        from transformers import AutoModelForObjectDetection
        self.net = AutoModelForObjectDetection.from_pretrained(weights, local_files_only=True).eval().to(DEVICE)
        self.person = next(int(k) for k, v in self.net.config.id2label.items() if v.lower() == "person")
        self.size, self.tile = size, tile

    @torch.inference_mode()
    def part(self, im, conf):
        h, w = im.shape[:2]
        s = self.size / max(h, w)
        nw, nh = (max(32, round(v * s / 32) * 32) for v in (w, h))
        x = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)[..., ::-1]
        x = torch.from_numpy(x.transpose(2, 0, 1).copy()).float().div(255)[None].to(DEVICE)
        out = self.net(pixel_values=x)
        p = out.logits[0].sigmoid()[:, self.person].cpu().numpy()
        b = out.pred_boxes[0].cpu().numpy()[p >= conf] * [w, h, w, h]       # centre, width and height
        return np.c_[b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2, p[p >= conf]]

    def __call__(self, im, conf=0.1):
        """BGR picture -> rows of x0, y0, x1, y1, confidence."""
        (h, w), found = im.shape[:2], []
        for x0, y0, x1, y1 in tiles(w, h, self.tile or max(w, h)):
            b = self.part(im[y0:y1, x0:x1], conf)
            cut = ((b[:, :2] < 3) & ([x0 > 0, y0 > 0])).any(1) | ((b[:, 2:4] > [x1 - x0 - 3, y1 - y0 - 3]) & ([x1 < w, y1 < h])).any(1)
            found.append(b[~cut] + [x0, y0, x0, y0, 0])
        b = np.concatenate(found)
        return b[nms(torch.tensor(b[:, :4]), torch.tensor(b[:, 4]), 0.7).numpy()]

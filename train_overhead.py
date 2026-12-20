"""Fine-tune the detector for near-overhead views, on the ETH Walking Pedestrians "eth" camera.

Labels are one point per person, so each point becomes a fixed-size box.
Trains on the first 60% of the video; evaluate.py scores on the rest. The "hotel" camera is
not used for training: its labels skip most standing people, which would teach the model to ignore them.
  python train_overhead.py   ->  models/overhead/
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModelForObjectDetection

from detector import DEVICE

ROOT = Path(__file__).parent
BOX = 24                          # px; the labelled point (the head) sits 50% across, 30% down
ROI = (175, 105, 430, 455)        # the walkway: the only part of the view that is fully labelled
SPLIT = 0.6
EPOCHS, BATCH, SIZE = 12, 8, (480, 640)      # width, height


def load(name):
    """obsmat rows -> frame, id, X, Y (metres), px, py (pixels), plus the pixel->metres matrix."""
    d = ROOT / f"data/ewap/seq_{name}"
    o, H = np.loadtxt(d / "obsmat.txt")[:, [0, 1, 2, 4]], np.loadtxt(d / "H.txt")
    H = H @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.0]])   # dataset uses (row, col); we use (x, y)
    p = np.c_[o[:, 2:], np.ones(len(o))] @ np.linalg.inv(H).T
    return np.c_[o, p[:, :2] / p[:, 2:]], H


def split_frame(rows):
    f = rows[:, 0]
    return int(f.min() + SPLIT * (f.max() - f.min()))


def pictures():
    """[(walkway picture, box centres in pixels)] from the training part of the video."""
    rows, _ = load("eth")
    x0, y0, x1, y1 = ROI
    cap, want, out = cv2.VideoCapture(str(ROOT / "data/ewap/seq_eth/seq_eth.avi")), set(rows[:, 0].astype(int)), []
    for f in range(split_frame(rows)):
        if not cap.grab():
            break
        if f in want:
            p = rows[rows[:, 0] == f][:, 4:] + [0, 0.2 * BOX] - [x0, y0]
            out.append((cap.retrieve()[1][y0:y1, x0:x1], p[((p > 0) & (p < [x1 - x0, y1 - y0])).all(1)]))
    return out


def vary(im, p, rng):
    """Random turn, zoom, mirror and brightness, so the model cannot just memorise the walkway."""
    h, w = im.shape[:2]
    zoom = rng.uniform(0.7, 1.4)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-20, 20), zoom)
    flip = rng.choice([-1, 1], 2)
    M = np.diag(flip) @ M + np.c_[np.zeros((2, 2)), np.where(flip < 0, [w, h], 0)]
    im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    im = np.clip(im * rng.uniform(0.6, 1.4) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    p = p @ M[:, :2].T + M[:, 2]
    return im, p[((p > 0) & (p < [w, h])).all(1)], BOX * zoom


def main():
    data, rng = pictures(), np.random.default_rng(0)
    torch.manual_seed(0)
    net = AutoModelForObjectDetection.from_pretrained(ROOT / "models/dfine-small", local_files_only=True).to(DEVICE).train()
    person = next(int(k) for k, v in net.config.id2label.items() if v.lower() == "person")
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):      # batches of 8 are too small to relearn these averages
            m.eval()
    old = [p for n, p in net.named_parameters() if "backbone" in n]
    new = [p for n, p in net.named_parameters() if "backbone" not in n]
    opt = torch.optim.AdamW([{"params": old, "lr": 2e-5}, {"params": new, "lr": 1e-4}], weight_decay=1e-4)
    steps = EPOCHS * (len(data) // BATCH)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-5, 1e-4], steps, pct_start=0.1)
    for step in range(steps):
        if step % (len(data) // BATCH) == 0:
            order = rng.permutation(len(data))
        x, y = [], []
        for i in order[step % (len(data) // BATCH) * BATCH:][:BATCH]:
            im, p, size = vary(*data[i], rng)
            wh = np.array(im.shape[1::-1])
            x.append(cv2.resize(im, SIZE, interpolation=cv2.INTER_LINEAR)[..., ::-1].transpose(2, 0, 1) / np.float32(255))
            y.append({"class_labels": torch.full((len(p),), person, device=DEVICE),
                      "boxes": torch.tensor(np.c_[p / wh, np.tile(size / wh, (len(p), 1))], dtype=torch.float32, device=DEVICE)})
        loss = net(pixel_values=torch.from_numpy(np.stack(x)).to(DEVICE), labels=y).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)
        opt.step()
        plan.step()
        if step % 50 == 0:
            print(f"step {step}/{steps}  loss {loss.item():.2f}", flush=True)
    net.save_pretrained(ROOT / "models/overhead")


if __name__ == "__main__":
    main()

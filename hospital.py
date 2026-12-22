"""Six cameras of one hospital floor, joined into people on one plan, and scored against where everyone really was.

  python hospital.py [scene folder]          default data/hospital

The folder holds Camera_XX.mp4 cuts, calibration.json and truth.json from NVIDIA's PhysicalAI-SmartSpaces set
(see get_truth.py). The floor comes from the set's own calibration. The scene is synthetic: these scores say
how the joining does on clean computer-made footage, not on real cameras."""
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from crowd import feet, follow
from detector import Detector
from join import agreement, clothes, handovers, join
from tracker import Tracker, iou

ROOT = Path(__file__).parent
FPS, STEP = 30, 3           # look at every 3rd frame: 10 a second is plenty for people walking
MODEL, SIZE, SURE = ROOT / "models/dfine-medium", 1280, 0.4


def start_of(video):
    """Seconds into the full recording at which this cut begins (the cuts keep their original clock)."""
    import imageio_ffmpeg
    out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(video)], capture_output=True, text=True).stderr
    return float(re.search(r"start: ([\d.]+)", out)[1])


def to_floor(H, px):
    """Picture pixels -> floor metres, through the set's homography (which goes floor -> picture)."""
    return cv2.perspectiveTransform(np.asarray(px, float).reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)


def sightings(video, H, out):
    """Detect, follow and place one camera. Cached in out. Returns rows: frame, track, x0, y0, x1, y1, conf, X, Y, err;
    and the clothing of each track."""
    if out.exists():
        z = np.load(out, allow_pickle=True)
        return z["rows"], z["looks"].item()
    model, cap, t0 = Detector(MODEL, SIZE), cv2.VideoCapture(str(video)), start_of(video)
    frames, dets, hists, k = [], [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if k % STEP == 0:
            im = cap.retrieve()[1]
            b = model(im)
            frames.append(round(t0 * FPS) + k)
            dets.append(b)
            hists.append([clothes(im, x) for x in b])
        k += 1
    raw = dict(frames=np.array(frames), index=np.repeat(frames, [len(d) for d in dets]), dets=np.concatenate(dets))
    rows = follow(raw, Tracker(FPS / STEP, sure=SURE))
    low = feet(rows, 1080)
    foot = np.c_[(rows[:, 2] + rows[:, 4]) / 2, low]
    xy = to_floor(H, foot)
    # how far the floor point moves if the feet are off by 4% of the body height: the error of this sighting
    h = 0.04 * (low - rows[:, 3])
    err = 0.1 + np.maximum(np.linalg.norm(to_floor(H, foot + np.c_[0 * h, h]) - xy, axis=1),
                           np.linalg.norm(to_floor(H, foot + np.c_[h, 0 * h]) - xy, axis=1))
    # clothing of a track: the average over its sightings, each taken from the detection box it sits on
    looks, at = {}, {n: i for i, n in enumerate(frames)}
    for tid in np.unique(rows[:, 1]):
        got = []
        for r in rows[rows[:, 1] == tid]:
            i = at[int(r[0])]
            if len(dets[i]):
                j = int(np.argmax(iou(r[None, 2:6], dets[i][:, :4])[0]))
                if hists[i][j] is not None:
                    got.append(hists[i][j])
        if got:
            looks[int(tid)] = np.mean(got, 0)
    rows = np.c_[rows, xy, err]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, rows=rows, looks=np.array(looks, dtype=object))
    return rows, looks


def label(rows, cam, truth):
    """The true person of each sighting (-1 if none): its box against the true boxes of that camera and frame."""
    who = np.full(len(rows), -1)
    for n in np.unique(rows[:, 0]):
        m = np.flatnonzero(rows[:, 0] == n)
        true = [(o["object id"], o["2d bounding box visible"][cam]) for o in truth.get(str(int(n)), [])
                if cam in o["2d bounding box visible"]]
        if not true:
            continue
        ov = iou(rows[m, 2:6], np.array([b for _, b in true], float))
        a, b = linear_sum_assignment(-ov)
        ok = ov[a, b] >= 0.4
        who[m[a[ok]]] = [true[j][0] for j in b[ok]]
    return who


def where(truth, frames, who):
    """True floor position of each labeled sighting."""
    at = {(int(n), o["object id"]): o["3d location"][:2] for n in set(frames.astype(int)) for o in truth.get(str(n), [])}
    return np.array([at.get((int(n), p), (np.nan, np.nan)) for n, p in zip(frames, who)], float)


def main(folder):
    folder = Path(folder)
    sensors = {s["id"]: s for s in json.loads((folder / "calibration.json").read_text())["sensors"]}
    truth = json.loads((folder / "truth.json").read_text())
    all_rows, looks = [], {}
    for c, video in enumerate(sorted(folder.glob("Camera_*.mp4"))):
        rows, lk = sightings(video, np.array(sensors[video.stem]["homography"]), ROOT / "out/hospital" / f"{video.stem}.npz")
        rows = rows[np.isin(rows[:, 0].astype(int).astype(str), list(truth))]    # only moments the truth covers
        all_rows.append(np.c_[np.full(len(rows), c), rows, label(rows, video.stem, truth)])
        looks.update({(c, k): v for k, v in lk.items()})
        print(f"{video.stem}: {len(rows)} sightings, {len(np.unique(rows[:, 1]))} tracks", flush=True)
    r = np.concatenate(all_rows)
    cam, track, t, xy, err, who = r[:, 0].astype(int), r[:, 2].astype(int), r[:, 1] / FPS, r[:, 8:10], r[:, 10], r[:, 11].astype(int)
    got = join(cam, track, t, xy, err, looks)
    alone = np.unique(np.c_[cam, track], axis=0, return_inverse=True)[1].ravel() + 1
    m = who >= 0
    true_xy = where(truth, r[m, 1], who[m])
    _, true_ids = np.unique(who[m], return_inverse=True)
    score = {
        "sightings found that are real people": round(m.mean(), 3),
        "people": int(len(np.unique(who[m]))),
        "agreement, joined": round(agreement(true_ids, got[m]), 3),
        "agreement, cameras left apart": round(agreement(true_ids, alone[m]), 3),
        "handovers kept": handovers(cam[m], t[m], true_ids, got[m]),
        "handovers across a blind gap kept": handovers(cam[m], t[m], true_ids, got[m], apart=1.0),
        "median floor error, m": round(float(np.nanmedian(np.linalg.norm(xy[m] - true_xy, axis=1))), 2),
    }
    print(json.dumps(score, indent=1, default=int))
    return score


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/hospital")

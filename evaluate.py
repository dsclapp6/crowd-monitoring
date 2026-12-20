"""Scores on real footage with ground truth. Prints a table and writes out/eval/scores.json.

  python evaluate.py            all parts (detections are cached in out/eval/)
  python evaluate.py pets eth   only some of: pets mot20 eth hotel density trackers
"""
import csv
import json
import sys
from collections import Counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from analytics import Analyzer, Floor
from crowd import ROOT, detect, follow, get_fps, load_config, made_with, track
from detector import Detector
from tracker import Tracker, iou

OUT = ROOT / "out/eval"
MOT = {"pets": "data/MOT15/train/PETS09-S2L1", "mot20": "data/MOT20/train/MOT20-01",
       "street": "data/MOT17/train/MOT17-04-FRCNN", "square": "data/MOT17/train/MOT17-02-FRCNN"}


def near(a, b):
    """1 at the same spot, 0.5 at one metre apart, 0 from two metres: so the usual 0.5 cut-off means 1 m."""
    return np.clip(1 - np.linalg.norm(a[:, None] - b[None], axis=2) / 2, 0, 1)


def score(gt, tr, sim):
    """Standard tracking scores from the official TrackEval code. gt, tr: {frame: (ids, boxes or points)}."""
    from trackeval.metrics import CLEAR, HOTA, Identity
    fr = sorted(gt)
    gi = {v: k for k, v in enumerate(sorted({i for f in fr for i in gt[f][0]}))}
    ti = {v: k for k, v in enumerate(sorted({i for f in fr for i in tr[f][0]}))}
    d = {"gt_ids": [np.array([gi[i] for i in gt[f][0]], int) for f in fr], "tracker_ids": [np.array([ti[i] for i in tr[f][0]], int) for f in fr],
         "similarity_scores": [sim(gt[f][1], tr[f][1]) for f in fr], "num_timesteps": len(fr), "num_gt_ids": len(gi), "num_tracker_ids": len(ti)}
    d["num_gt_dets"], d["num_tracker_dets"] = sum(map(len, d["gt_ids"])), sum(map(len, d["tracker_ids"]))
    quiet = {"PRINT_CONFIG": False}
    h, c, i = HOTA().eval_sequence(d), CLEAR(quiet).eval_sequence(d), Identity(quiet).eval_sequence(d)
    return {"HOTA": h["HOTA"].mean() * 100, "IDF1": i["IDF1"] * 100, "MOTA": c["MOTA"] * 100, "ID switches": int(c["IDSW"]),
            "recall": c["CLR_Re"] * 100, "precision": c["CLR_Pr"] * 100, "people": len(gi), "track IDs": len(ti)}


def cached(cfg, key, model=None, imgsz=None):
    """Saved boxes, but only if they were made with exactly these settings. Anything else is detected again."""
    cfg = {**cfg, "density": "off", "model": model or cfg["model"], "imgsz": imgsz or cfg["imgsz"]}
    own = OUT / f"{key}.npz"
    for p in (OUT.parent / key / "raw.npz", own):       # the first is there if crowd.py already ran this one
        if p.exists():
            raw = dict(np.load(p))
            if str(raw.get("made_with")) == made_with(cfg):
                return raw
            print(f"{p.parent.name}/{p.name} was made with other settings: not used")
    raw = detect(cfg, get_fps(cfg))
    np.savez_compressed(own, **raw)
    return raw


def truth(name):
    """Ground-truth rows with corners instead of sizes, and which of them are people that count."""
    g = np.loadtxt(ROOT / MOT[name] / "gt/gt.txt", delimiter=",")
    g[:, 4:6] += g[:, 2:4]
    return g, (g[:, 6] == 1) & ((g[:, 7] == 1) if name != "pets" else True)


def score_boxes(name, rows):
    g, person = truth(name)
    gt, tr = {}, {}
    for f in np.unique(g[:, 0]).astype(int):
        here, m = g[g[:, 0] == f], person[g[:, 0] == f]
        gt[f] = here[m, 1].astype(int), here[m, 2:6]
        r = rows[rows[:, 0] == f - 1]                   # ground truth counts frames from 1
        if name != "pets":                              # official rule: boxes on marked non-people are not mistakes
            s = iou(here[:, 2:6], r[:, 2:6])
            a, b = linear_sum_assignment(-np.where(s >= 0.5, s, 0))
            r = np.delete(r, [j for i, j in zip(a, b) if s[i, j] >= 0.5 and here[i, 7] in (2, 6, 7, 8, 12)], 0)
        tr[f] = r[:, 1].astype(int), r[:, 2:6]
    return score(gt, tr, iou), gt


class Byte:
    """ByteTrack, the usual choice, as a yardstick. Roboflow's version (Apache-2.0).
    Its settings here were the best of 16 on pets and mot20, the same two videos our tracker was tuned on."""

    def __init__(self, fps, sure):
        from trackers import ByteTrackTracker
        self.net = ByteTrackTracker(lost_track_buffer=60, frame_rate=fps, track_activation_threshold=sure + 0.2,
                                    high_conf_det_threshold=sure + 0.1, minimum_iou_threshold=0.2)

    def update(self, d):
        import supervision as sv
        o = self.net.update(sv.Detections(xyxy=d[:, :4], confidence=d[:, 4], class_id=np.zeros(len(d), int)))
        rows = np.c_[o.xyxy, o.tracker_id, o.confidence]
        return rows[rows[:, 4] >= 0]                    # -1: not sure yet


def trackers():
    """Both trackers on the same boxes. "street" and "square" were kept aside: nothing was tuned on them."""
    res = {}
    for name in MOT:
        cfg = load_config(ROOT / f"configs/{name if name in ('pets', 'mot20') else 'mot20'}.json")
        if name not in ("pets", "mot20"):
            cfg.update(video=MOT[name] + "/img1", fps=30)
        raw, fps = cached(cfg, name), get_fps(cfg)
        for label, make in {"ByteTrack": Byte, "ours": Tracker}.items():
            res[f"{name}, {label}"] = score_boxes(name, follow(raw, make(fps, sure=cfg["conf"])))[0]
    return res


def mot(name):
    cfg, (g, person) = load_config(ROOT / f"configs/{name}.json"), truth(name)
    fps, floor = get_fps(cfg), Floor(cfg["floor"])
    raw, res = cached(cfg, name), {}
    for label, kw in {"tracker only": dict(use_stitch=False), "with ID repair": {}}.items():
        rows = track(raw, cfg, fps, floor, **kw)
        res[label], gt = score_boxes(name, rows)
    g = g[person]
    xy, counts = floor.to_floor(np.c_[(g[:, 2] + g[:, 4]) / 2, g[:, 5]]), {}
    for who, t, i, p in (("true tracks", g[:, 0] - 1, g[:, 1], xy), ("our tracks", rows[:, 0], rows[:, 1], rows[:, 7:9])):
        an = Analyzer(floor.area, [], cfg["lines"])
        for n in np.unique(t):
            an.step(n / fps, i[t == n], p[t == n])
        counts[who] = an.counts
    res["line counts"] = counts
    for label, r in (("floor position error, box bottoms (m)", track(raw, cfg, fps, floor, fix_feet=False)), ("floor position error, hidden feet repaired (m)", rows)):
        d = []
        for f in gt:
            q = r[r[:, 0] == f - 1]
            s = iou(gt[f][1], q[:, 2:6])
            d += [np.linalg.norm(xy[g[:, 0] == f][i] - q[j, 7:9]) for i, j in zip(*linear_sum_assignment(-s)) if s[i, j] >= 0.5]
        res[label] = {"median": np.nanmedian(d), "95%": np.nanpercentile(d, 95)}
    return cfg, g, rows, gt, res


def pets():
    cfg, g, rows, gt, res = mot("pets")
    floor = Floor(cfg["floor"])
    # the dataset's own metre positions, turned into this config's axes by the best rigid fit (no scaling)
    ours, world = floor.to_floor(np.c_[(g[:, 2] + g[:, 4]) / 2, g[:, 5]]), g[:, 7:9]
    u, _, vt = np.linalg.svd((world - world.mean(0)).T @ (ours - ours.mean(0)))
    world = (world - world.mean(0)) @ (u @ vt) + ours.mean(0)
    e = np.linalg.norm(ours - world, axis=1)
    res["floor map, same pixel (m)"] = {"median": np.median(e), "95%": np.percentile(e, 95)}
    d = []
    for f in gt:
        a, r = world[g[:, 0] == f], rows[rows[:, 0] == f - 1]
        s = iou(gt[f][1], r[:, 2:6])
        d += [np.linalg.norm(a[i] - r[j, 7:9]) for i, j in zip(*linear_sum_assignment(-s)) if s[i, j] >= 0.5]
    res["whole pipeline, where people stand (m)"] = {"median": np.median(d), "95%": np.percentile(d, 95)}
    return res


def eth():
    from train_overhead import ROI, load
    cfg, (g, _) = load_config(ROOT / "configs/eth.json"), load("eth")
    floor, fps, res = Floor(cfg["floor"]), get_fps(cfg), {}
    keep = (g[:, 0] >= cfg["start"]) & (g[:, 4] > ROI[0]) & (g[:, 4] < ROI[2]) & (g[:, 5] > ROI[1]) & (g[:, 5] < ROI[3])
    g = g[keep][:, [0, 1, 3, 2]]                        # the config's floor has the dataset's two axes swapped, to match the picture
    gt = {int(f): (g[g[:, 0] == f, 1].astype(int), g[g[:, 0] == f, 2:4]) for f in np.unique(g[:, 0])}
    for label, model, size in (("street-trained detector", "models/dfine-medium", 640), ("retrained on overhead", cfg["model"], cfg["imgsz"])):
        raw = cached(cfg, "eth_" + label.split()[0], model, size)
        for how, kw in {"tracker only": dict(use_stitch=False), "with ID repair": {}}.items():
            rows = track(raw, cfg, fps, floor, **kw)
            tr = {f: (r[:, 1].astype(int), r[:, 7:9]) for f in gt for r in [rows[rows[:, 0] == f]]}
            res[f"{label}, {how}"] = score(gt, tr, near)
    counts = {}
    for who, t, i, xy in (("true tracks", g[:, 0], g[:, 1], g[:, 2:4]), ("our tracks", rows[:, 0], rows[:, 1], rows[:, 7:9])):
        an = Analyzer(floor.area, [], cfg["lines"])
        for n in np.unique(t):
            an.step(n / fps, i[t == n], xy[t == n])
        counts[who] = an.counts
    res["line counts"] = counts
    return res


def hotel():
    """Camera never seen in training. Its labels skip standing people, so only recall means anything here."""
    from train_overhead import load
    g, _ = load("hotel")
    frames = np.unique(g[:, 0])[::10].astype(int)
    cap, ims, n = cv2.VideoCapture(str(ROOT / "data/ewap/seq_hotel/seq_hotel.avi")), {}, 0
    while n <= frames[-1] and cap.grab():
        if n in frames:
            ims[n] = cap.retrieve()[1]
        n += 1
    res = {}
    for label, model in (("street-trained detector", "dfine-medium"), ("retrained on overhead", "overhead")):
        m, hit, tot, found = Detector(ROOT / "models" / model, 736), 0, 0, 0
        for n, im in ims.items():
            b = m(im, 0.25)
            p = g[g[:, 0] == n][:, 4:6] + [0, 10]                            # head point -> about the middle of the body
            d = np.linalg.norm(p[:, None] - (b[:, :2] + b[:, 2:4])[None] / 2, axis=2)
            hit += sum(d[i, j] < 30 for i, j in zip(*linear_sum_assignment(d)))  # 30 px is about half a body
            tot, found = tot + len(p), found + len(b)
        res[label] = {"recall": 100 * hit / tot, "labelled people": tot, "boxes": found}
    return res


def density():
    from density import DensityCounter
    net, boxes, res = DensityCounter(), Detector(ROOT / "models/dfine-medium", 640, 640), {}
    for s, step in (("01", 36), ("03", 1), ("05", 1)):
        d = ROOT / f"data/MOT20/train/MOT20-{s}"
        true = Counter(int(r[0]) for r in csv.reader(open(d / "gt/gt.txt")) if r[6] == "1" and r[7] == "1")
        v = []
        for f in sorted((d / "img1").glob("*.jpg"))[::step]:
            im = cv2.imread(str(f))
            v.append([true[int(f.stem)], float(net(im).sum()), len(boxes(im, 0.5))])
        v = np.array(v)
        res[f"MOT20-{s}"] = {"pictures": len(v), "true people (mean)": v[:, 0].mean(), "density estimate (mean)": v[:, 1].mean(), "boxes (mean)": v[:, 2].mean(),
                             "density error": abs(v[:, 1] - v[:, 0]).mean(), "boxes error": abs(v[:, 2] - v[:, 0]).mean()}
    return res


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "scores.json"
    jobs = {"pets": pets, "mot20": lambda: mot("mot20")[-1], "eth": eth, "hotel": hotel, "density": density, "trackers": trackers}
    for job in sys.argv[1:] or jobs:
        result = jobs[job]()
        scores = json.loads(path.read_text()) if path.exists() else {}      # read late: another part may have finished meanwhile
        scores[job] = result
        path.write_text(json.dumps(scores, indent=1, default=float))
        print(f"\n{job}")
        for k, v in scores[job].items():
            print(f"  {k}: " + ", ".join(f"{a} {b:.2f}" if isinstance(b, float) else f"{a} {b}" for a, b in v.items()))

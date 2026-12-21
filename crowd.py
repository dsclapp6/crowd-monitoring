"""Crowd monitoring: video + zone config -> annotated video, tracks, alerts and a replay page.

  python crowd.py configs/pets.json             full run, writes out/pets/
  python crowd.py configs/pets.json --reuse     zones or lines changed: skip detection, reuse out/pets/raw.npz
  python crowd.py configs/pets.json --no-video  keep tracks only, write no pictures of people

IDs are track numbers. They start again at 1 for every video and are never compared between videos.
"""
import argparse
import csv
import difflib
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from analytics import Analyzer, Floor, stitch
from render import Renderer, blur_heads, find_faces
from tracker import Tracker

ROOT = Path(__file__).parent
# every setting there is: section -> (must be there, may be there)
SETTINGS = {"config": (["video"], "name fps start end roi tile imgsz conf model anchor density blur floor lines zones".split()),
            "floor": (["area"], ["image_points", "floor_points", "H"]),
            "lines": (["name", "a", "b"], []),
            "zones": (["name", "polygon"], "max_people max_density hold restricted loiter_seconds loiter_radius flow run_speed min_people".split())}
HELPERS = {"hold": ["max_people", "max_density"], "loiter_radius": ["loiter_seconds"], "min_people": ["run_speed"]}     # do nothing alone


def number(v, low=-math.inf, high=math.inf):
    return type(v) in (int, float) and math.isfinite(v) and low <= v <= high


def numbers(v, n):
    return isinstance(v, list) and len(v) == n and all(map(number, v))


def points(v):
    return isinstance(v, list) and all(numbers(p, 2) for p in v)


# what each setting may hold: names -> (in words, test)
VALUES = {k: rule for names, *rule in (
    ("video name model", "text in quotes", lambda v: isinstance(v, str) and v != ""),
    ("blur restricted", "true or false, without quotes", lambda v: isinstance(v, bool)),
    ("density", '"auto", "on" or "off"', lambda v: v in ("auto", "on", "off")),
    ("fps loiter_seconds loiter_radius run_speed", "a number above 0", lambda v: number(v, 0) and v > 0),
    ("max_people max_density hold", "a number, 0 or more", lambda v: number(v, 0)),
    ("start end", "a whole number, 0 or more", lambda v: number(v, 0) and v == int(v)),
    ("tile imgsz min_people", "a whole number above 0", lambda v: type(v) is int and v > 0),
    ("conf", "a number from 0 to 1", lambda v: number(v, 0, 1)),
    ("anchor a b", "two numbers, [x, y]", lambda v: numbers(v, 2)),
    ("roi", "four whole numbers, [left, top, right, bottom], 0 or more, with right above left and bottom above top",
     lambda v: isinstance(v, list) and len(v) == 4 and all(type(n) is int and n >= 0 for n in v) and v[0] < v[2] and v[1] < v[3]),
    ("area", "four numbers, [left, top, right, bottom], with right above left and bottom above top", lambda v: numbers(v, 4) and v[0] < v[2] and v[1] < v[3]),
    ("polygon", "at least three corners, [[x, y], ...], that enclose some ground", lambda v: points(v) and len(v) > 2 and cv2.contourArea(np.array(v, np.float32)) > 0),
    ("image_points floor_points", "a list of points, [[x, y], ...]", points),
    ("H", "three rows of three numbers", lambda v: isinstance(v, list) and len(v) == 3 and all(numbers(r, 3) for r in v)),
    ("flow", '"auto" or a direction, [x, y]', lambda v: v == "auto" or numbers(v, 2) and any(v)),
    ("lines zones", "a list in square brackets", lambda v: isinstance(v, list)),
    ("floor", "settings in curly brackets", lambda v: isinstance(v, dict))) for k in names.split()}
KINDS = "overcrowding", "restricted", "loitering", "against_flow", "dispersal"


def check_settings(part, where, section):
    """Refuse a missing or unknown setting, or one of the wrong kind: it would otherwise mean an alert that never fires, or no blur."""
    if not isinstance(part, dict):
        raise SystemExit(f"{where}: should be settings in curly brackets")
    must, may = SETTINGS[section]
    for k in must:
        if k not in part:
            raise SystemExit(f"{where}: missing '{k}'")
    for k in part:
        if k not in must + may:
            close = difflib.get_close_matches(k, must + may, 1)
            raise SystemExit(f"{where}: unknown setting '{k}'" + (f", did you mean '{close[0]}'?" if close else f". Known: {', '.join(must + may)}"))
        what, fits = VALUES[k]
        if not fits(part[k]):
            raise SystemExit(f"{where}: '{k}' should be {what}, not {json.dumps(part[k])[:60]}")
        if section == "zones" and k in HELPERS and not any(h in part for h in HELPERS[k]):
            raise SystemExit(f"{where}: '{k}' does nothing without {' or '.join(map(repr, HELPERS[k]))}")


def load_config(path):
    try:
        given = json.loads(Path(path).read_text())
    except OSError:
        raise SystemExit(f"cannot read {path}: no such config file?")
    except ValueError as e:
        raise SystemExit(f"{path} is not valid JSON: {e}")
    check_settings(given, path, "config")
    cfg = {"name": Path(path).stem, "anchor": [0.5, 1.0], "model": "models/dfine-medium", "imgsz": 1280, "conf": 0.25,
           "density": "auto", "blur": True, "zones": [], "lines": [], **given}
    for kind in ("zones", "lines"):
        for n, z in enumerate(cfg[kind], 1):
            check_settings(z, f"{path}: {isinstance(z, dict) and z.get('name') or f'number {n}'} in {kind}", kind)
        names = [z["name"] for z in cfg[kind]]
        if len(names) != len(set(names)):
            raise SystemExit(f"{path}: two {kind} share a name")
    if "floor" in cfg:
        check_settings(cfg["floor"], f"{path}: floor", "floor")
        try:
            Floor(cfg["floor"])
        except np.linalg.LinAlgError:
            raise SystemExit(f"{path}: the floor points do not work: check that no three are on one line")
        except (ValueError, KeyError):
            raise SystemExit(f"{path}: floor needs at least 4 matching image_points and floor_points")
    return cfg


def frames(cfg):
    """Yield (frame number, image) from a video file or a folder of jpgs, within cfg start/end."""
    src, start, end = ROOT / cfg["video"], cfg.get("start", 0), cfg.get("end", float("inf"))
    if src.is_dir():
        for n, f in enumerate(sorted(src.glob("*.jpg"))):
            if start <= n < end:
                yield n, cv2.imread(str(f))
        return
    cap, n = cv2.VideoCapture(str(src)), 0
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    while n < end:
        # read through instead of seeking: seeking is off by a few frames in some files
        ok, im = cap.read() if n >= start else (cap.grab(), None)
        if not ok:
            return
        if n >= start:
            yield n, im
        n += 1


def get_fps(cfg):
    src = ROOT / cfg["video"]
    if not src.exists():
        raise SystemExit(f"no video at {src}")
    fps = cfg.get("fps") or (0 if src.is_dir() else cv2.VideoCapture(str(src)).get(cv2.CAP_PROP_FPS))
    if not fps:
        raise SystemExit("set 'fps' in the config: this source does not say its own")
    return fps


def made_with(cfg):
    """Everything that decides which boxes come out, saved with them so that old boxes are never taken for new ones."""
    weights = ROOT / cfg["model"] / "model.safetensors"
    return json.dumps({**{k: cfg.get(k) for k in ("video", "start", "end", "roi", "model", "imgsz", "tile")},
                       "weights": hashlib.sha256(weights.read_bytes()).hexdigest()[:16] if weights.exists() else None})


def detect(cfg, fps):
    """Pass 1: boxes for every frame, plus a people-per-block map once a second when the density fallback is on."""
    if not (ROOT / cfg["model"] / "model.safetensors").exists():
        raise SystemExit(f"no model in {ROOT / cfg['model']}: run get_data.py first, or check 'model' in the config")
    from detector import Detector
    model = Detector(ROOT / cfg["model"], cfg["imgsz"], cfg.get("tile"))
    counter = None
    if cfg["density"] != "off":
        from density import DensityCounter
        counter = DensityCounter()
    x0, y0, x1, y1 = cfg.get("roi") or (0, 0, None, None)      # detect only in this part of the picture
    nums, dets, dens_t, dens, shape = [], [], [], [], None
    for k, (n, im) in enumerate(frames(cfg)):
        shape = im.shape[:2]
        if y0 >= shape[0] or x0 >= shape[1]:
            raise SystemExit(f"'roi' lies outside the picture, which is {shape[1]} x {shape[0]} pixels")
        b = model(im[y0:y1, x0:x1])
        dets.append(b + [x0, y0, x0, y0, 0])
        nums.append(n)
        if counter and k % max(1, round(fps)) == 0:
            dens_t.append(n)
            dens.append(counter(im))
        if k % 200 == 0:
            print(f"  frame {n}: {len(b)} boxes", flush=True)
    if not nums:
        raise SystemExit("no frames read")
    return dict(frames=np.array(nums), index=np.repeat(nums, [len(d) for d in dets]), dets=np.concatenate(dets),
                dens_t=np.array(dens_t), dens=np.array(dens, np.float32), shape=np.array(shape),
                made_with=np.array(made_with(cfg)))


def height_line(y0, y1, conf, bottom):
    """In this view, how tall is a person whose feet are at row y? Returns k, c of height = k * y + c."""
    good = (conf > 0.6) & (y1 < bottom - 5)
    tall, foot = (y1 - y0)[good], y1[good]
    if len(foot) < 50:
        return None
    for _ in range(5):                                  # drop half-hidden people, then fit again
        k, c = np.polyfit(foot, tall, 1)
        err = tall - (k * foot + c)
        keep = abs(err) <= 1.5 * err.std() + 1e-6
        tall, foot = tall[keep], foot[keep]
    return (k, c) if 0 < k < 0.9 else None


def feet(rows, bottom):
    """Row of the feet for every box. When legs are hidden the box ends too high and the person seems to jump
    metres away, so short boxes get their feet from the head position plus that person's usual height."""
    y0, y1 = rows[:, 3], rows[:, 5].copy()
    line = height_line(y0, y1, rows[:, 6], bottom)
    if line is None:
        return y1
    k, c = line
    ratio = (y1 - y0) / np.maximum(k * y1 + c, 1)
    for i in np.unique(rows[:, 1]):
        m = rows[:, 1] == i
        r = np.clip(np.percentile(ratio[m], 80), 0.8, 1.2)     # this person's height against the average
        full = (y0[m] + r * c) / (1 - r * k)
        a = np.clip((ratio[m] / r - 0.75) / 0.2, 0, 1)         # 1 = whole body in the box, 0 = legs hidden; blend between
        y1[m] = a * y1[m] + (1 - a) * full
    return y1


def follow(raw, tr):
    """Feed every frame's boxes to tracker tr -> rows of frame, id, x0, y0, x1, y1, conf."""
    rows = []
    for n in raw["frames"]:
        o = tr.update(raw["dets"][raw["index"] == n].astype(float))
        rows.append(np.c_[np.full(len(o), n), o[:, 4], o[:, :4], o[:, 5]])
    rows = np.concatenate(rows)
    ids, seen = np.unique(rows[:, 1], return_counts=True)
    return rows[np.isin(rows[:, 1], ids[seen >= 3])]           # one- and two-frame tracks are mostly false boxes


def track(raw, cfg, fps, floor, use_stitch=True, fix_feet=True):
    """Boxes -> rows of frame, id, x0, y0, x1, y1, conf, X, Y."""
    rows = follow(raw, Tracker(fps, sure=cfg["conf"]))
    ax, ay = cfg["anchor"]
    low = feet(rows, raw["shape"][0]) if ay > 0.9 and len(rows) and fix_feet else rows[:, 5]
    xy = floor.to_floor(np.c_[rows[:, 2] + ax * (rows[:, 4] - rows[:, 2]), rows[:, 3] + ay * (low - rows[:, 3])])
    if use_stitch:
        rows[:, 1] = stitch(rows[:, 0], rows[:, 1], xy, fps)
    if len(rows):
        rows[:, 1] = np.unique(rows[:, 1], return_inverse=True)[1] + 1
    return np.c_[rows, xy]


def density_estimates(raw, rows, cfg, floor):
    """{frame: (whole-picture estimate, {zone: estimate}, people per m2 on the floor plan)} for the moments when boxes miss too many people.
    The network marks heads, so each block is moved down by one usual person height to reach the floor."""
    out, line = {}, height_line(rows[:, 3], rows[:, 5], rows[:, 6], raw["shape"][0]) if cfg["anchor"][1] > 0.9 else None
    total = np.array([d.sum() for d in raw["dens"]])
    boxed = np.array([(rows[:, 0] == n).sum() for n in raw["dens_t"]])
    for k, (n, d) in enumerate(zip(raw["dens_t"], raw["dens"])):
        near = slice(max(0, k - 2), k + 3)               # judged over about 5 s, so the count does not flip back and forth
        # shortcut: one fixed rule (60+ people, boxes find under 75%; below that, boxes counted better); re-tune if a new camera triggers it wrongly
        if cfg["density"] != "on" and not (total[near].mean() >= 60 and boxed[near].sum() < 0.75 * total[near].sum()):
            continue
        r, c = np.nonzero(d > 0.02)
        px = np.c_[c, r] * 16.0 + 8
        if line:
            px[:, 1] = (px[:, 1] + line[1]) / (1 - line[0])
        xy, w = floor.to_floor(px), d[r, c]
        ok = np.isfinite(xy).all(1)
        est = {z["name"]: float(sum(v for p, v in zip(xy[ok], w[ok]) if cv2.pointPolygonTest(
            np.array(z["polygon"], np.float32), tuple(map(float, p)), False) >= 0)) for z in cfg["zones"]}
        x0, y0, x1, y1 = floor.area
        plan, *_ = np.histogram2d(xy[ok, 1], xy[ok, 0], [math.ceil(y1 - y0), math.ceil(x1 - x0)], [[y0, y0 + math.ceil(y1 - y0)], [x0, x0 + math.ceil(x1 - x0)]], weights=w[ok])
        out[int(n)] = float(d.sum()), est, plan
    return out


def blurred(cfg, raw, fps):
    """The frames with every head blurred where one was found up to 0.3 s before or after, so a short miss shows nobody."""
    near = max(1, round(0.3 * fps))
    faces = {n: find_faces(im) for n, im in frames(cfg)}
    for n, im in frames(cfg):
        yield n, blur_heads(im, raw["dets"][abs(raw["index"] - n) <= near], np.concatenate([f for k, f in faces.items() if abs(k - n) <= near]))


def run(cfg, raw, out, video=True):
    fps, floor = get_fps(cfg), Floor(cfg["floor"])
    rows = track(raw, cfg, fps, floor)
    dense = density_estimates(raw, rows, cfg, floor)
    an = Analyzer(floor.area, cfg["zones"], cfg["lines"])
    an.t0 = raw["frames"][0] / fps
    onplan = np.isfinite(rows[:, 7]) & floor.inside(rows[:, 7:9])
    view = Renderer(cfg, floor, raw["shape"], fps, out / "annotated.mp4") if video else None
    source, live, totals = (blurred(cfg, raw, fps) if cfg["blur"] else frames(cfg)) if video else None, None, []
    for k, n in enumerate(raw["frames"]):
        here = rows[:, 0] == n
        now, ok = rows[here], onplan[here]
        live = dense.get(int(n), live if k % max(1, round(fps)) else None)
        an.step(n / fps, now[ok, 1], now[ok, 7:9], live and live[1])
        totals.append([int(n), len(now), round(live[0]) if live else None])
        if video:
            num, im = next(source)
            assert num == n, "video and raw.npz do not match; run without --reuse"
            recent = rows[onplan & (rows[:, 0] <= n) & (rows[:, 0] > n - 2.5 * fps)]
            view.frame(im, n / fps, an, live, now, ok, recent)
    if video:
        view.close()
    save(cfg, out, raw, rows, onplan, an, totals, fps, (view.w, view.h, view.scale) if video else None)


def save(cfg, out, raw, rows, onplan, an, totals, fps, view):
    with open(out / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("frame time id x0 y0 x1 y1 conf floor_x floor_y".split())
        w.writerows([int(r[0]), round(r[0] / fps, 3), int(r[1]), *np.round(r[2:6], 1), round(r[6], 2), *np.round(r[7:9], 2)] for r in rows)
    est = [e for *_, e in totals if e is not None]
    summary = {"video": cfg["video"], "seconds": round(len(raw["frames"]) / fps, 1), "track_ids": len(np.unique(rows[:, 1])),
               "peak_tracked": max(n for _, n, _ in totals), "peak_density_estimate": max(est) if est else None,
               "share_of_time_on_density_estimate": round(len(est) / len(totals), 2),
               "flow": an.flow_summary(), "line_counts": an.counts, "bottlenecks": an.bottlenecks()[:10],
               "alerts": {k: sum(a["kind"] == k for a in an.alerts) for k in KINDS}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "alerts.json").write_text(json.dumps(an.alerts, indent=1))
    secs = len(raw["frames"]) / fps
    tracks = {}
    for r in rows[onplan]:
        tracks.setdefault(int(r[1]), []).append([int(r[0]), *np.round(r[7:9], 2).tolist(), *np.round(r[2:6]).astype(int).tolist()])
    data = {"name": cfg["name"], "track_ids": summary["track_ids"], "fps": fps, "first": int(raw["frames"][0]), "last": int(raw["frames"][-1]), "area": an.area, "view": view,
            "zones": [{"name": z["name"], "polygon": z["polygon"]} for z in cfg["zones"]], "lines": cfg["lines"], "alerts": an.alerts,
            "counts": an.counts, "totals": totals, "bottlenecks": summary["bottlenecks"], "flow": summary["flow"],
            "heat": np.round(an.total[..., 0] / secs, 4).tolist(), "tracks": tracks}
    page = (ROOT / "replay_template.html").read_text()
    (out / "replay.html").write_text(page.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = ROOT / "out" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "raw.npz"
    if a.reuse and not saved.exists():
        raise SystemExit(f"nothing to reuse for {cfg['name']} yet: run once without --reuse")
    if not a.reuse:
        np.savez_compressed(saved, **detect(cfg, get_fps(cfg)))
    if "floor" not in cfg:
        raise SystemExit(f"detection saved. Now add 'floor' to {a.config}: measured points, or a guess from\n"
                         f"  python guess_floor.py '{saved}'\nthen run again with --reuse")
    if a.no_video:
        (out / "annotated.mp4").unlink(missing_ok=True)
    raw = dict(np.load(saved))
    if str(raw.get("made_with")) != made_with(cfg) or (cfg["density"] != "off" and not len(raw["dens"])):
        raise SystemExit("the saved boxes were made with other settings: run again without --reuse")
    run(cfg, raw, out, not a.no_video)
    print("wrote", out)


if __name__ == "__main__":
    main()

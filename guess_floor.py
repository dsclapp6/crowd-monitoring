"""No measured floor points? Guess the floor from how tall people look, assuming they are 1.7 m on average.
Only for a camera held level-ish, looking along a flat floor. Distances away from the camera depend on the
focal length, which is a guess too: treat metres from this as rough.
  python guess_floor.py out/<name>/raw.npz [focal length in pixels, default 1.1 x picture width]"""
import json
import sys

import numpy as np

from crowd import height_line

raw = np.load(sys.argv[1])
d, (h, w) = raw["dets"], raw["shape"]
f = float(sys.argv[2]) if len(sys.argv) > 2 else 1.1 * w
line = height_line(d[:, 1], d[:, 3], d[:, 4], h)
if line is None:
    raise SystemExit("too few clear, whole people in view to guess from")
k, c = line
horizon, cam = -c / k, 1.7 / k                        # person height / camera height = k
# floor x = (u - middle) * cam / (v - horizon);  floor y = -distance, so "toward the camera" is down on the plan
H = [[cam, 0, -cam * w / 2], [0, 0, -f * cam], [0, 1, -horizon]]
print(f"camera about {cam:.1f} m up, horizon at row {horizon:.0f}", file=sys.stderr)
print(json.dumps({"H": np.round(H, 4).tolist()}))

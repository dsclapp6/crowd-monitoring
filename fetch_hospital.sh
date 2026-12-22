#!/bin/bash
# Fetches data/hospital: six 95 s camera cuts, the calibration, the plan and the true positions. Safe to run again.
cd "$(dirname "$0")" && mkdir -p data/hospital || exit 1
F=$(.venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
B=https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/d38193be60906679124732a4be9a6516821e2bed/MTMC_Tracking_2025/val/Hospital_000
long() { "$F" -i "$1" 2>&1 | grep -q "Duration: 00:01:[345]"; }
for f in calibration.json map.png; do
  [ -s data/hospital/$f ] || curl -fsSL --retry 20 --retry-all-errors "$B/$f" -o data/hospital/$f
done
for c in 03 05 06 08 09 21; do
  o=data/hospital/Camera_$c.mp4
  until long $o; do
    # -t goes before -i: after it, -copyts makes the cut stop at 95 s on the clock, 7 s in
    "$F" -nostdin -loglevel error -ss 88 -t 95 -i "$B/videos/Camera_$c.mp4" -an -c copy -copyts -y $o.part.mp4
    long $o.part.mp4 && mv $o.part.mp4 $o || sleep 20
  done
done
[ -s data/hospital/truth.json ] || .venv/bin/python get_truth.py "$B/ground_truth.json" 2600 5500 data/hospital/truth.json

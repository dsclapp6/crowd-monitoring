#!/bin/bash
# Fetches the recordings the site is made from into data/ (about 2.4 GB). Run it again to go on after a dropped connection.
cd "$(dirname "$0")" || exit 1
SET=https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/d38193be60906679124732a4be9a6516821e2bed
get() {     # folder in the set, folder here, files
  local from=$1 to=data/$2; shift 2
  mkdir -p "$to"
  for f in "$@"; do
    local out=$to/$(basename "$f")
    case $f in camera_*/video.mp4) out=$to/C${f:1:10}.mp4 ;; *_2025_format.json) out=$to/$(basename "$f" _2025_format.json).json ;; esac
    [ -s "$out" ] && continue
    for try in $(seq 100); do
      curl -fsSL --connect-timeout 20 --speed-time 30 --speed-limit 1000 -C - "$SET/$from/$f" -o "$out.part" && mv "$out.part" "$out" && echo "$out" && break
      sleep 5
    done
    [ -s "$out" ] || { echo "could not fetch $f"; exit 1; }
  done
}
get MTMC_Tracking_2025/val/Hospital_000 hospital calibration.json map.png videos/Camera_{03,05,06,08,09,21}.mp4 ground_truth.json
get MTMC_Tracking_2026/test/Warehouse_027 warehouse calibration.json videos/Camera_000{0,1,2,4,5,6}.mp4
# two more hospital recordings, only for measuring: nothing was tuned on them
get MTMC_Tracking_2024/test/scene_088 heldout calibration_2025_format.json camera_{0907,0908,0914,0916,0918,0921}/video.mp4 ground_truth_2025_format.json
get MTMC_Tracking_2024/test/scene_086 heldout2 calibration_2025_format.json camera_{0877,0879,0882,0884,0885,0886}/video.mp4 ground_truth_2025_format.json

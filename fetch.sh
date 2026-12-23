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
# two more hospital recordings, only for measuring: nothing was tuned on them
get MTMC_Tracking_2024/test/scene_088 heldout calibration_2025_format.json camera_{0907,0908,0914,0916,0918,0921}/video.mp4 ground_truth_2025_format.json
get MTMC_Tracking_2024/test/scene_086 heldout2 calibration_2025_format.json camera_{0877,0879,0882,0884,0885,0886}/video.mp4 ground_truth_2025_format.json
# the two ready-made networks, both Apache-2.0
mkdir -p models/dfine-large
for f in config.json model.safetensors; do
  [ -s models/dfine-large/$f ] || curl -fL --retry 9 -C - "https://huggingface.co/ustc-community/dfine-large-obj2coco-e25/resolve/main/$f" -o models/dfine-large/$f || exit 1
done
if [ ! -s models/rtmpose-x.onnx ]; then
  curl -fL --retry 9 https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip -o models/pose.zip &&
    unzip -p models/pose.zip '*end2end.onnx' > models/rtmpose-x.onnx && rm models/pose.zip || exit 1
fi

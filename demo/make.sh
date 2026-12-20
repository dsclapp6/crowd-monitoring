#!/bin/sh
# Rebuild the demo files from a finished run:  python crowd.py configs/shibuya.json && sh demo/make.sh
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
FF=$("$PY" -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
IN=out/shibuya/annotated.mp4
"$FF" -y -loglevel error -i $IN -c:v libx264 -preset slow -crf 27 -pix_fmt yuv420p -movflags +faststart demo/demo.mp4
"$FF" -y -loglevel error -i $IN -t 8 -vf "fps=10,scale=1100:-2" -c:v libwebp -quality 45 -compression_level 5 -loop 0 demo/demo.webp
"$FF" -y -loglevel error -ss 6 -i $IN -frames:v 1 -q:v 3 demo/still.jpg
ls -l demo

# Handoff: joining several cameras (branch `handoff`, on top of `multicam`; nothing pushed)
- Done and tested: `join.py`, `web/join.js`, `concourse.py` (made-up halls). Check: `.venv/bin/python selfcheck.py` and `.venv/bin/python web_check.py`.
- Never run: `hospital.py` (detect, track, join, score), `fetch_hospital.sh`, `get_truth.py`. Whether video and truth frames line up is unchecked: draw true boxes on a frame first.
- Resume: `bash fetch_hospital.sh` (about 180 MB), then `python3 ../_shared/heavy.py .venv/bin/python hospital.py`.
- Footage: none on disk. Earlier cuts came out 7 s long because of a wrong ffmpeg option, not the network; the option is fixed and tested on a made-up video only.
- Scene: NVIDIA PhysicalAI-SmartSpaces `Hospital_000`, cameras 03 05 06 08 09 21, synthetic. True positions, one minute: 30 people at once, 154 handovers a minute, 43% seen by two or more cameras.
- License: CC BY 4.0 on the one dataset card, revision `d38193b`; no separate terms for 2025. Still to add to `web/licenses.txt`: credit, card link, license text.
- Numbers so far are simulated only: agreement 0.967 joined, 0.918 without clothing, 0.26 unjoined; handovers kept 224/228, 209/213, 226/229. No real-data score exists.
- Plan: tune on 2024 scenes 081-085, score on 086-090, report `Hospital_000` apart (seen while choosing) and the blind-gap share alone (`handovers(..., apart=1.0)`).
- Not started: page, visitors' own clips, real warehouse clip, README, About, BUILD_LOG. `wrangler.jsonc` serves `./offline`. The audit commit `9def2f2` is also unpushed.

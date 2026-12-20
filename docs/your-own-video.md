# Use your own video

Copy `configs/pets.json`, change it, and run `crowd.py` on it. The camera has to stand still and look down at a flat floor. A misspelled or missing setting stops the program with a line that says which one.

- **`video`** is a video file or a folder of JPG pictures. A folder also needs `fps`.
- **`floor`** turns pixels into meters. Measure at least four spots on the ground. List their pixels in `image_points` and their meters in `floor_points`. `area` is the part of the floor to draw: `[x0, y0, x1, y1]`.
- **No measurements?** Leave `floor` out and run once. The program saves the detections and tells you how to run `guess_floor.py`, which assumes people are 1.7 m tall. Treat meters from a guess as rough.
- **Small or many people?** Add `"tile": 640, "imgsz": 640`. It is slower and finds more.
- **`conf`** is how sure the detector must be to start following someone. 0.5 is a fair start; go lower if people are missed.
- **`lines`** count crossings from point `a` to point `b`. Swap the two points to swap "in" and "out".
- **`density`** is `"auto"`: the estimate takes over when it sees 60 people or more and the boxes cover under 75% of them, judged over five seconds. Use `"on"` or `"off"` to decide yourself. Turn it off for cameras looking straight down, where it does not work.
- **`zones`** are areas in meters. Each alert is on only if you set its key:

| Alert | Keys | When it fires |
|---|---|---|
| Overcrowding | `max_people` or `max_density` (people per m²), `hold` | over the limit for `hold` seconds (2 unless set) |
| Restricted entry | `restricted: true` | someone is inside for half a second |
| Loitering | `loiter_seconds`, `loiter_radius` | someone stays within that radius for that long |
| Against the flow | `flow`: `"auto"` or a direction `[dx, dy]` | someone moves against the main direction; `"auto"` learns it and stays quiet on two-way paths |
| Sudden dispersal | `run_speed` (m/s), `min_people` | at least `min_people` (4 unless set) who were calm suddenly move at `run_speed` or more |

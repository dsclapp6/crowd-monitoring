# Crowd Monitoring

**Deprecated (December 2026).** I have stopped working on this. The website still shows the last version.

Works out who is who across several cameras and follows every person on one floor plan, with one number each.

<img src="docs/demo.jpg" width="100%" alt="Six camera pictures around the floor plan of a hospital lobby. One person is selected and outlined in every camera that sees them, their path is drawn on the plan, and a strip below shows which camera had them when.">

The page plays one scene, a hospital lobby with six cameras. Click a person to see which cameras had them, when, and where one camera took over from another. You can also draw a line on the plan and count who crosses it in each direction, or see where people spent the most time. The tracking was done beforehand by the code in this repository, using the whole recording; the counts are worked out in the page from those tracks.

The hospital is a computer simulation by NVIDIA, so the true position of everyone is known and the result can be measured. The scores say nothing about real cameras in a real building.

## How it works

1. **Find.** Two ready-made neural networks look at every camera ten times a second. D-FINE draws a box around each person and RTMPose marks 26 joints. ([find.py](find.py))
2. **Place.** An upright body of known size is fitted to the joints in view. That gives a spot on the floor and how far off it may be, even when a desk hides the legs. ([people.py](people.py), `Camera.place`)
3. **Follow.** Inside one camera, people are followed by their joints, their spot and the colors of their hat, top and trousers. When two people could be confused, both paths stop and new ones begin. ([people.py](people.py), `follow`)
4. **Join.** Pieces that walk together at the same time are one person seen by two cameras. Across a gap, walking direction, speed and colors have to fit. The surest pair is joined first, until no pair is more likely one person than two. ([people.py](people.py), `link`)

The two networks are other people's work. Everything after them is written for this project with NumPy and SciPy. The position and direction of every camera come with the recordings. No faces are recognized, and nobody is matched between recordings.

## Results

IDF1 is a standard score for keeping the right number on the right person, where 1 is perfect. A hand-over is counted when a camera picks up someone another camera had, and it is kept if the number stays the same.

| Simulated scene, six cameras each | IDF1 | People found | Hand-overs kept | Kept after 2 s unseen | Middle floor error |
|---|---|---|---|---|---|
| The hospital on the page, where the method was adjusted | 0.906 | 93% | 317 of 362 | 10 of 15 | 8 cm |
| A second hospital, scored once | 0.786 | 73% | 28 of 31 | 1 of 2 | 22 cm |
| The second again, after fixing a mistake it revealed | 0.878 | 97% | 65 of 72 | 5 of 5 | 14 cm |
| A third hospital, scored once after that | 0.819 | 89% | 89 of 105 | 12 of 18 | 18 cm |

The third hospital is the fairest test, because nothing had been adjusted to it. A small check was added afterwards because of the first scene (a box loses its number when its person stands in another direction), and with it the third scores 0.821 and the first went from 0.900 to 0.906. The second stopped being one when it led to a fix: half of its cameras had placed nobody. In the first scene, 38 people got 48 numbers. The scene was in view while the method was being chosen, so its score is flattering.

A look at 24 evenly spaced moments of the scene on the page gave 34 wrong numbers and 59 missed people among 818 people in view, and 20 of 752 dots with nobody within a meter.

`python track.py data/hospital` (or `heldout`, `heldout2`) prints these scores.

## Limits

- The cameras' exact positions must be known.
- People in similar clothes who are out of sight for long can get a new number. After 15 seconds they always do.
- Someone who is always far from every camera gets no number.
- It looks at the whole recording, both ways in time, so it does not work live.

## Run it

Tested with Python 3.13 on a Mac with Apple silicon. The recordings and models are about 3 GB.

```bash
git clone https://github.com/dsclapp6/crowd-monitoring.git && cd crowd-monitoring
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
bash fetch.sh
.venv/bin/python find.py data/hospital 90 180      # about an hour
.venv/bin/python track.py data/hospital
.venv/bin/python export.py
```

`selfcheck.py` tests the parts that decide who is who, on made-up walkers, in seconds. `node check-web.mjs` tests the counting line. `stages.py` draws the pictures of each step. The page is the `web/` folder: plain files, nothing to build.

`data/` holds the recordings and, next to them, what was found: boxes, joints, color counts and paths. No cut-out pictures of people are stored. Delete the folder to delete all of it.

## How the scenes were chosen

The hospital was chosen by looking at NVIDIA's published recordings for a place with several overlapping cameras, a floor plan and many people. Six of its cameras and 90 of its seconds are used. No result was corrected by hand. The person selected at the start was picked because their path is right from beginning to end. A recording of real people in a warehouse was tried as a second scene and left out, because one person had two numbers in plain view. The second scene for measuring was picked before any result existed. The third is the first hospital recording not used so far, with the same minute and the six cameras that have the most people in view.

## Credits

- Recordings, camera positions and hospital plan: [PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) by NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Shortened, made smaller and shown side by side.
- [D-FINE](https://github.com/Peterande/D-FINE) and [RTMPose](https://github.com/open-mmlab/mmpose), both Apache-2.0.
- Typeface: Mona Sans, SIL Open Font License.

The code is under the [MIT license](LICENSE). How it came together is in the [build log](BUILD_LOG.md).

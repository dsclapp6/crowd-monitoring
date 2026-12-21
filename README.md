# Crowd Monitoring

Turns video from one fixed camera into a moving floor plan of a crowd: how many people, how dense, which way they walk, and an alert when an area gets too full.

<a href="demo/demo.mp4"><img src="demo/demo.webp" width="100%" alt="Shibuya Crossing from above. Colored trails follow people across the street, a marked area turns red with the label overcrowding, and a floor plan on the right shows everyone from straight above. The counter reads about 240 people."></a>

Each trail is one person and its color is their walking direction. The glow is crowd density. The marked area turns red when it holds more than one person per square meter. Click the picture for the full clip.

**Try it in your browser: [crowd.darioushclapp.com](https://crowd.darioushclapp.com).** A night street in Mexico City tips up into a map of the people on it. Press **Count this street**, or use your own video.

This is real footage of Shibuya Crossing in Tokyo, with faces blurred. IDs are anonymous numbers that mean nothing outside one video: there is no face recognition. Nobody has counted this clip by hand, so its numbers are unchecked, and its meters come from an assumed average height. The biggest limit is that in a packed crowd, people often get a new number after being hidden.

## How it works

<p>
<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/how-it-works-phone-dark.webp">
  <source media="(max-width: 600px)" srcset="docs/how-it-works-phone-light.webp">
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.webp">
  <img alt="The same moment four times. 1: pink boxes around people in a gray street. 2: colored trails behind them, marked 134 followed one by one. 3: the same trails on a floor grid, seen from straight above. 4: a pink glow where the crowd is thick, marked about 240 people." src="docs/how-it-works-light.webp" width="100%">
</picture>
</p>

One real moment of the clip above, in gray so the results stand out. The two counts are for the whole picture, a little wider than shown.

1. **Find.** A neural network draws a box around each person. Big pictures are cut into tiles so distant people stay large enough to see.
2. **Follow.** The tracker guesses where each person will be next and pairs the guesses with the new boxes. It uses position and motion only, never what someone looks like.
3. **Map.** A homography, a formula that maps one flat surface to another, turns the spot under a person's feet into meters on the floor. The lines in the picture are about 5 meters apart. Flow, line counts and alerts are worked out there.
4. **Estimate.** In a thick crowd many people have no box. A second network then estimates how many people are in each part of the picture: here about 240, with 134 of them followed. Everything based on it says "density estimate".

## Try it

Tested with Python 3.13 on a Mac with Apple silicon. The download is about 1 GB of footage and models.

```bash
git clone https://github.com/dsclapp6/crowd-monitoring.git && cd crowd-monitoring
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python get_data.py
.venv/bin/python crowd.py configs/shibuya.json
```

The result is in `out/shibuya/`: the video, `replay.html` (pick a number and see that person's whole path), `tracks.csv` and `alerts.json`.

| Command (after `.venv/bin/python`) | What it does |
|---|---|
| `crowd.py configs/pets.json` | a quiet path, with measured floor points and four kinds of alert |
| `crowd.py configs/mot20.json` | a station hall; `dense.json` is a packed square at night |
| `crowd.py configs/pets.json --reuse` | after changing a zone: skips the slow detection step |
| `crowd.py configs/pets.json --no-video` | keeps tracks only, writes no pictures of people |
| `selfcheck.py` | checks every rule on made-up tracks, in seconds |
| `evaluate.py` | repeats the scores below; run `train_overhead.py` first |

The website is the `web/` folder: plain files, nothing to build. `python export_web.py` makes its networks, `demo/sample.py` its sample clip, and `web_check.py` (needs Node.js) proves its JavaScript gives the same tracks and counts as the Python.

To use your own video, see [docs/your-own-video.md](docs/your-own-video.md).

## Accuracy and limits

Measured on public footage with published answers. IDF1 is a standard score for keeping the right number on the right person; 100 is perfect.

| Test | Truth | Result |
|---|---|---|
| Following people on a quiet path | 19 people | IDF1 88, 3 number swaps |
| Following people in a busy station hall | 74 people | IDF1 59, 177 number swaps |
| People crossing a line, path | 14 in, 20 out | 15 in, 20 out |
| People crossing a line, station hall | 16 in, 7 out | 18 in, 10 out |
| People in a marked area, packed square | 96 to 102 | 97 to 102 by density estimate |
| Counting a crowd, three scenes | 46, 129 and 196 people on average | 46, 108 and 165 by density estimate (41, 60 and 85 by boxes) |
| Where people stand on the floor, path | measured positions | within 0.37 m, 95% of the time |
| Following people from overhead, detector retrained on that camera | 197 people | IDF1 87, 19 number swaps |
| People crossing a line, overhead | 121 in, 53 out | 137 in, 67 out |
| Finding people from overhead, camera never seen | 648 labeled | 94% found |
| How often alerts are right on real video | no labeled footage found | **not tested** |

- The tracker and the line counter were tuned on the path and the station hall, so those rows are a little flattering. [On videos it was not tuned on](docs/results.md#tracker-against-bytetrack), the tracker is compared with ByteTrack, the usual choice.
- `selfcheck.py` runs more than 80 checks on made-up tracks and pictures. They show that the alert rules do what they say and that heads come out blurred, not how often an alert is right in real life. The alert for a crowd suddenly running has never fired on real footage.
- The density estimate runs low in the thickest crowds: by 16% in the two larger scenes.
- The overhead detector was retrained on the first 60% of one camera's video and tested on the rest. Without retraining, 43% of the boxes there were wrong, and IDF1 was 60. On the unseen camera retraining made no difference, and its labels are too incomplete to count wrong boxes.
- Only the path and the first overhead camera have a measured floor. Elsewhere meters, speeds and people per square meter are rough.
- The camera must not move, the floor must be flat, and it works on recorded video, not a live feed.

**Against ByteTrack**, the usual tracker for this job, this one is ahead on the two crowded videos and close to a tie on the two calmer ones. One of each was never used for tuning. On the unseen calmer one, a street at night, it swaps people's numbers more often: 113 times against 79. [The scores](docs/results.md#tracker-against-bytetrack)

**The website** uses a smaller network and looks at about 8 frames per second instead of every one. On nine real street videos counted by eye it was within three people in seven, and fell clearly short in two, both filmed with a moving camera. It has not been tried on a real phone or on Windows. [The full comparison](docs/results.md#the-website-against-the-desktop-version)

## Privacy

- No names, no faces compared, no matching between recordings. The program stores boxes and positions, never cut-out pictures of people.
- Heads are blurred in every video it makes, wherever one was found up to 0.3 seconds before or after. A blur can still miss someone, so check before you share one. `"blur": false` turns it off.
- A path can still give someone away if you know where they were and when. Treat the `out/` folder as personal data. Nothing is deleted automatically: `rm -r out/pets` removes one video's results and `rm -r out` removes all of them.
- Before pointing this at real people, check the law where you are and tell them. An alert is a reason for a person to look, not proof.

## The story

One detector found under 1% of the people when the camera looked straight down, and one bug counted people walking through a line they never reached: [the build log](BUILD_LOG.md) has the rest.

## Credits

**Built here:** the tracker, joining of broken tracks, floor mapping and hidden-feet repair, flow, counting and alerts, tiling, the training loop for overhead cameras, the drawing, the replay page and the website.

**Built on:**

| What | License |
|---|---|
| [D-FINE](https://github.com/Peterande/D-FINE) person detector, through [Transformers](https://github.com/huggingface/transformers) | Apache-2.0 |
| [ZIP-N](https://arxiv.org/abs/2506.19955) crowd density model, Ma et al. | MIT |
| [YuNet](https://github.com/opencv/opencv_zoo) face finder, used only for blurring | MIT |
| [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), runs the networks on the website | MIT |
| [Big Shoulders Display](https://github.com/xotypeco/big_shoulders) and [Figtree](https://github.com/erikdkennedy/figtree) typefaces | OFL 1.1 |
| PyTorch, OpenCV, NumPy, SciPy, timm | BSD, Apache-2.0 or MIT |
| [TrackEval](https://github.com/JonathonLuiten/TrackEval) and [Trackers](https://github.com/roboflow/trackers), used only for scoring | MIT, Apache-2.0 |

**Footage:** the demo uses [Shibuya Crossing, Tokyo, Japan](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing,_Tokyo,_Japan_(video).webm) by Basile Morin, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), cut, blurred and drawn over. The website shows [a night crossing in Mexico City](https://commons.wikimedia.org/wiki/File:Cruce_peatonal_de_Eje_Central_L%C3%A1zaro_C%C3%A1rdenas_y_Avenida_Madero,_Ciudad_de_M%C3%A9xico.webm) by ProtoplasmaKid, CC BY-SA 4.0, cut and blurred. The files in `demo/` and `web/sample/`, and the pictures in `docs/`, carry that same license. Tests use [MOTChallenge](https://motchallenge.net/data/MOT20/) videos (CC BY-NC-SA 3.0) and the ETH Walking Pedestrians set by Pellegrini and Ess (research data with no license text). Neither is included here; `get_data.py` fetches them from their owners.

The code is under the [MIT license](LICENSE).

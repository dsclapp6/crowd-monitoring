# Crowd Monitoring

Turns video from one fixed camera into a live floor plan of a crowd: how many people, how dense, which way they walk, and an alert when an area gets too full.

<a href="demo/demo.mp4"><img src="demo/demo.webp" width="100%" alt="Shibuya Crossing from above. Colored trails follow people across the street, a marked area turns red with the label overcrowding, and a floor plan on the right shows everyone from straight above. The counter reads about 240 people."></a>

Each trail is one person and its color is their walking direction. The glow is crowd density. The marked area turns red when it holds more than one person per square meter. Click the picture for the full clip.

**Try it in your browser:** [crowd.darioushclapp.com](https://crowd.darioushclapp.com). Your video stays on your device.

This is real footage of Shibuya Crossing in Tokyo, with faces blurred. IDs are anonymous numbers that mean nothing outside one video: there is no face recognition. Nobody has counted this clip by hand, so its numbers are unchecked, and its meters come from an assumed average height. The biggest limit is that in a packed crowd, people often get a new number after being hidden.

## How it works

![Four views of the same moment: boxes around people, trails that follow them, the floor plan from above, and a glow where the crowd is thick.](docs/steps.jpg)

1. **Find.** A neural network draws a box around each person. Big pictures are cut into tiles so distant people stay large enough to see.
2. **Follow.** The tracker guesses where each person will be next and pairs the guesses with the new boxes. It uses position and motion only, never what someone looks like.
3. **Map.** A homography, a formula that maps one flat surface to another, turns the spot under a person's feet into meters on the floor. Flow, line counts and alerts are worked out there.
4. **Estimate.** In a thick crowd many people have no box. A second network then estimates how many people are in each part of the picture, and everything based on it says "density estimate".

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

- The tracker and the line counter were tuned on the path and the station hall, so those rows are a little flattering. [The tracker's test on unseen videos](#tracker-against-bytetrack) is below.
- `selfcheck.py` runs more than 80 checks on made-up tracks and pictures. They show that the alert rules do what they say and that heads come out blurred, not how often an alert is right in real life. The alert for a crowd suddenly running has never fired on real footage.
- The density estimate runs low in the thickest crowds: by 16% in the two larger scenes.
- The overhead detector was retrained on the first 60% of one camera's video and tested on the rest. Without retraining, 43% of the boxes there were wrong, and IDF1 was 60. On the unseen camera retraining made no difference, and its labels are too incomplete to count wrong boxes.
- Only the path and the first overhead camera have a measured floor. Elsewhere meters, speeds and people per square meter are rough.
- The camera must not move, the floor must be flat, and it works on recorded video, not a live feed.

### The website against the desktop version

Given the same boxes, the website's JavaScript and the Python agree on every track, count and estimate in four test videos. The difference is in finding people: the page uses a smaller network and looks at about 8 frames per second instead of every one.

Eleven real street videos from Wikimedia Commons were run through the page, and one picture of each was counted by eye where that was possible. In seven of nine the page was close, never more than three people off. It fell clearly short in two (21 of about 34, 2 of about 5), both filmed with a moving camera, where small or shaded people were missed. The rule for switching from boxes to the estimate was set with some of these videos, so this is not a fully independent test.

| Ten seconds of | By eye | The page |
|---|---|---|
| Crossing at dusk | about 18 | 20 |
| Crossing in winter sun | about 16 | 19 |
| Crossing with traffic | about 16 | 16 |
| Quiet shopping street | 5 | 6 |
| Market stall, upright phone video | about 16 | 14 |
| Painter, close up | 1 | 1 |
| Road at night, only buses | 0 | 0 |
| Shaded square, moving camera | about 5 | 2 |
| Office district, moving camera | about 34 | 21 |
| Two packed streets | too many to count | about 84 and 100 |

Tried in Chrome, Firefox and the engine Safari uses, on a Mac. **Not tested:** a real iPhone or Android phone, and Windows.

### Tracker against ByteTrack

ByteTrack is the usual choice for this job. Both got the same boxes and were tuned on the same two videos. Each cell is HOTA, which weighs finding people and keeping their numbers equally, then IDF1.

| Video | ByteTrack | Ours |
|---|---|---|
| Path (used for tuning) | 64.7 / 89.0 | 64.4 / 88.4 |
| Station hall (used for tuning) | 45.6 / 54.6 | **48.6 / 58.5** |
| Night street, unseen | 54.7 / 62.4 | 55.3 / 63.2 |
| Busy square, unseen | 23.1 / 28.0 | **26.4 / 33.0** |

The street and the path are close to ties. On the street ours also swaps people's numbers more often, 113 times against 79. The clear gains are in the two crowded videos. Nothing was tuned on the unseen ones.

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

**Footage:** the demo uses [Shibuya Crossing, Tokyo, Japan](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing,_Tokyo,_Japan_(video).webm) by Basile Morin, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), cut, blurred and drawn over. The website shows [a night crossing in Mexico City](https://commons.wikimedia.org/wiki/File:Cruce_peatonal_de_Eje_Central_L%C3%A1zaro_C%C3%A1rdenas_y_Avenida_Madero,_Ciudad_de_M%C3%A9xico.webm) by ProtoplasmaKid, CC BY-SA 4.0, cut and blurred. The files in `demo/`, `web/sample/` and `docs/steps.jpg` carry that same license. Tests use [MOTChallenge](https://motchallenge.net/data/MOT20/) videos (CC BY-NC-SA 3.0) and the ETH Walking Pedestrians set by Pellegrini and Ess (research data with no license text). Neither is included here; `get_data.py` fetches them from their owners.

The code is under the [MIT license](LICENSE).

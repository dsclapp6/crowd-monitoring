# More results

The main table and the limits are in the [README](../README.md#accuracy-and-limits).

## Tracker against ByteTrack

ByteTrack is the usual choice for this job. Both got the same boxes and were tuned on the same two videos. Each cell is HOTA, which weighs finding people and keeping their numbers equally, then IDF1.

| Video | ByteTrack | Ours |
|---|---|---|
| Path (used for tuning) | 64.7 / 89.0 | 64.4 / 88.4 |
| Station hall (used for tuning) | 45.6 / 54.6 | **48.6 / 58.5** |
| Night street, unseen | 54.7 / 62.4 | 55.3 / 63.2 |
| Busy square, unseen | 23.1 / 28.0 | **26.4 / 33.0** |

The street and the path are close to ties. On the street ours also swaps people's numbers more often, 113 times against 79. The clear gains are in the two crowded videos. Nothing was tuned on the unseen ones.

## The website against the desktop version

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

Tried in Chrome, Firefox and the engine Safari uses, on a Mac. In one of four recent runs Safari's engine crashed while counting, inside its own WebAssembly compiler; the next runs were fine. **Not tested:** a real iPhone or Android phone, and Windows.

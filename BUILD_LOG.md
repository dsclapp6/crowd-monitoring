# Build log: Crowd Monitoring

How this came together and what went wrong. What it does and how to run it is in the [README](README.md).

![One frame of the finished demo at Shibuya Crossing: trails follow people over the street, the marked area is red, and a floor plan shows everyone from above.](demo/still.jpg)

## The idea

A box around a person in a picture tells you little. Put the same person on a floor plan in meters and you can ask useful questions: how packed is this corner, which way is everyone going, how many went through the door. So after people are found and followed, everything happens on the floor, not in the picture.

## How it works in everyday terms

Think of someone watching from a balcony with a map of the square. They spot people, put a numbered pin on the map for each one, and slide the pins along as people walk. If someone disappears behind a pillar, they guess where that person will come out. When the crowd gets too thick for pins, they stop counting heads and estimate: "about two hundred, mostly on the left."

The program does the same. One network finds people. The tracker moves the pins. A bit of geometry turns a spot in the picture into a spot on the map. A second network makes the estimate.

It never looks at who anyone is. The numbers start again at 1 for each video.

## What went wrong

### The detector could not see people from above

Person detectors learn from ordinary photos, taken at eye level. Pointed at a camera looking almost straight down, the first one found under 1% of the people. From there a person is a head and two shoulders.

Teaching it with the first 60% of that camera's video fixed it for the rest of the same video. On a different overhead camera it still missed many people. It had learned that one place better than it had learned "people from above".

### Half the labels were missing

A second overhead video looked like ideal extra teaching material. Its labels skip most people who are standing still, so learning from it would have taught the detector to ignore them. I used it only to check how many labeled people were found.

### People crossed lines they never reached

In the station hall, the first version counted 33 people in and 30 out. The truth was 17 and 8.

When someone's legs are hidden, the box around them ends at the waist, so the program thought they stood meters farther away. As legs came in and out of view, people jumped back and forth over the line. Now it learns how tall people look at each spot in the picture and works out hidden feet from the head.

That was not enough. With a better detector the count went back up to 31 and 21. I tried the perfect track numbers from the published answers, and the count was still 28 and 17, so the problem was not mixed-up people but wobbling positions. Now someone has to stay past the line for half a second before they count. That gives 18 and 10.

### The detector had to be replaced

The first detector came with a license that would have bound anyone using this project to its terms. I compared freely licensed ones on the same pictures. D-FINE found as many people or more on all four test videos once big pictures were cut into tiles.

Its scores mean something different, though: a "30% sure" from one network is not a "30% sure" from another. The old cut-off let in a lot of false boxes, and I had to find a new one.

### My tracker started out worse than the standard one

The first version of my own tracker lost to ByteTrack, the usual choice, on the quiet path. It trusted each new box too much and forgot people's speed too quickly when they were hidden. Trying a range of values for both fixed most of the gap.

In the crowd, its trails leapt from person to person. A box shrinks and grows as bodies overlap, but the top of the head mostly stays visible, so now a pairing looks doubtful if the head would have to leap.

To check that I had not just fitted it to two videos, I kept two others aside until the design was settled. It beat ByteTrack there too. I changed one thing after first looking at them, the head rule, but chose it on the first two videos only.

### A blur that missed a face

Blurring the top of every box sounded safe. Then I looked at the Shibuya pictures and saw a man in a white shirt with his face in full view: the detector had given him no box of his own. I added a second network that only finds faces, and the blur now covers heads from the last few frames as well.

### A mirrored floor plan

One dataset lists its two floor directions in the opposite order to mine, so the plan came out mirrored: left in the video was right on the plan. No score could show it, because distances are the same in a mirror. Only looking at the picture did.

### Two errors that were not real

One check said positions were off by nine meters. The program was fine. The check was comparing different people.

And in the packed square an alert stayed quiet with about 180 people in the picture and a limit of 100. It looked like a bug until I counted only the people inside the marked area. It held just under 100.

### Tests that could not fail

I planted 19 faults in the code to see whether the automatic checks would notice. They caught 16. Two of the misses were weak checks, which I made stricter. The third fault changed nothing about the result.

## What it taught

- Look at the picture. The mirrored map, the leaping trails and the visible face all passed every number I had.
- Find out which step is wrong before fixing one. Swapping in perfect track numbers took a minute and showed that better tracking would not have fixed the line count.
- Compare fairly or not at all. The standard tracker looked terrible until I gave it the same tuning as mine. Then the gap was real but much smaller.

## What's next

- Label a few hundred frames from several overhead cameras, so the detector learns the view and not one place.
- Find footage with labeled incidents. Until then nobody knows how often the alerts are wrong on real video.
- Keep people's numbers steadier in packed crowds (still open).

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

Later I swapped in a newer detector for other reasons, and that helped more than the teaching had. Untaught, it finds 85% of the people on the first camera and 94% of the labeled ones on the second. Teaching still pays on the camera it learned from: 99% found, and wrong boxes fall from 43% to 18%. On the second camera it changes nothing.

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

To check that I had not just fitted it to two videos, I kept two others aside until the design was settled. It came out ahead of ByteTrack there too, clearly on the busy square and barely on the street. I changed one thing after first looking at them, the head rule, but chose it on the first two videos only.

### A blur that missed a face

Blurring the top of every box sounded safe. Then I looked at the Shibuya pictures and saw a man in a white shirt with his face in full view: the detector had given him no box of his own. I added a second network that only finds faces, and the blur now covers heads from the last few frames as well.

Looking back was not enough either: a head is often missed just before it is first found. The blur now looks both ways in time. Before publishing, I ran face finders over every frame of the clips and looked at each spot they pointed to.

### A mirrored floor plan

One dataset lists its two floor directions in the opposite order to mine, so the plan came out mirrored: left in the video was right on the plan. No score could show it, because distances are the same in a mirror. Only looking at the picture did.

### The estimate made good counts worse

The crowd estimate was meant to help when people are packed. On a street crossing with about 18 people, where the boxes had found 20, it took over and said 42. It also flickered on and off from second to second.

I compared both methods on the street videos. Up to about 45 people the boxes were as good or better. From about 60 up, the estimate was. So now it needs 60 people, judged over five seconds.

### Two errors that were not real

One check said positions were off by nine meters. The program was fine. The check was comparing different people.

And in the packed square an alert stayed quiet with about 180 people in the picture and a limit of 100. It looked like a bug until I counted only the people inside the marked area. It held just under 100.

### Tests that could not fail

I planted 19 faults in the code to see whether the automatic checks would notice. They caught 16. Two of the misses were weak checks, which I made stricter. The third fault changed nothing about the result.

### Moving it into a web page

The website does everything in the visitor's browser, so nobody has to send me a video. The tracking had to be written again in JavaScript. A test feeds both versions the same boxes, and they agree on every person and every count.

Real videos broke the page in ways my sample had not:

- With an upright phone video, the floor plan grew taller on every redraw, forever.
- Some videos showed only black. The browser says a frame is ready before it can be drawn. A real frame is never see-through, so the page now checks that and tries again.
- The live sample gave a poor count and no trails. I first blamed the blurred heads. Then I noticed that every bar in the chart was the same height: the page was studying one frozen picture over and over. My test server could not send parts of a file, so jumping through the video silently did nothing. The page now loads the sample whole.

### Testing the tests

Someone testing the project broke it on purpose, one line at a time, to see whether the self-check would notice. It missed 9 of 23 faults. The worst: with blurring switched off in the demo video, every check still passed, because I had only tested the blur on its own. Now a check runs pictures through the whole program and compares the heads in the finished video with an unblurred copy. It even notices one unblurred frame. The other missed faults got a check too.

The same person reran my comparison with ByteTrack and got other numbers for the two unseen videos. My boxes for those two had been saved before I changed how the picture is cut up, and the scoring had quietly used the old ones. With the right boxes my lead on the street shrank to almost nothing. Saved boxes now carry the settings that made them, and the program refuses them if anything differs. I compared a few frames of every other saved file with fresh ones: all matched.

A misspelled setting was worse than it looked. With `max_peple` instead of `max_people`, the program ran happily and the alert could never fire. Now it stops and suggests the right name. A right name with the wrong kind of value was the next gap: an area with two corners, or `"blur": "false"` in quotes, went straight through. Every setting is now checked for the kind of value it can hold.

A last check was to install everything again from nothing, as a stranger would. The site that hosts the sample footage refused, because I had downloaded too much from it that day, and the setup stopped there. Now it fetches everything else and says which file to save by hand.

### A page that is mostly the street

The first page had a dashboard over the video and more than 600 words. The new one is the street at night with a trail of light behind everyone, then the street tips up into a map seen from above. I found a night crossing in Mexico City on Wikimedia Commons, filmed from a still camera, to replace the daytime clip.

The first map was a long thin spike. The floor is guessed from how tall people look, and on this street it runs out to 120 meters, where one pixel covers meters of ground. The map now stops at the nearest three quarters of everyone's feet. The trails also zigzagged, because feet wobble a little from frame to frame. Averaging each point with its neighbors fixed that.

The big number jumped between a count and an estimate. The page reads the density map once a second, about every 9 frames of this clip, but the sample saved one every 8, so most seconds found nothing. The sample now saves one exactly where the page looks.

The blur then turned out to hide the crowd as well as the faces. Pressing the button on the sample counted about 24 people, while the opening said 230 to 295, because the opening had been worked out from the original film before blurring. Now both read the published clip. Each blur is scaled to its head, and heads under 8 pixels tall are left alone, since enlarged they are only a smear. The estimate on the clip averages 169, against 253 on the unblurred film, so hiding faces still costs about a third of it.

Checking enlarged frames caught two misses. The size rule was too small close to the camera, so one person's mask and chin showed. In one frame a box jumped and the blur slid off a head. Heads near the camera now get a larger blur, and also the blur from the frames just before and after.

With a graphics card, the button and the opening agree within 3 people. Without one they can be 40 apart, because the page then looks at the video less often and lands on different frames.

Marking the floor had a quiet fault. With the corners dragged into the sky, the map went black and nothing said why. I first added only a message, and the map was still black: every step of the drag counts as a new floor, so a useless one from halfway had already been accepted. Now the page asks for the corners to go on the ground and keeps the last floor that worked.

## What it taught

- Look at the picture. The mirrored map, the leaping trails and the visible face all passed every number I had.
- Find out which step is wrong before fixing one. Swapping in perfect track numbers took a minute and showed that better tracking would not have fixed the line count.
- A result that is too even is suspicious. Real crowds change; a flat chart meant a frozen picture.
- Compare fairly or not at all. The standard tracker looked terrible until I gave it the same tuning as mine. Then the gap was real but much smaller.

## What's next

- Label a few hundred frames from several overhead cameras, so the detector learns the view and not one place. Wrong boxes are the problem to solve there.
- Find footage with labeled incidents. Until then nobody knows how often the alerts are wrong on real video.
- Keep people's numbers steadier in packed crowds (still open).

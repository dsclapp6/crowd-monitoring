# Build log: Crowd Monitoring

How this came together and what went wrong. What it does and how to run it is in the [README](README.md).

## The idea

One camera sees one part of a building. When someone walks out of its picture, they are gone, and the next camera meets a stranger. I wanted a view from above in which everyone keeps one number, whichever camera happens to see them.

## The first version

The first version used one camera. It counted a crowd, drew it on a floor plan and warned about crowded spots, on a street crossing in Tokyo and later on any video a visitor picked. It worked on some videos and poorly on others, and it did not do the thing I cared about, which was following people from camera to camera. I took it offline and started again. Git keeps that version and its log.

Three lessons from it shaped this one. Look at the picture, because a mirrored map passed every number I had. Find out which step is wrong before fixing one. And a page that promises to work on any video will meet the video it cannot handle, so this page only plays scenes computed in advance.

## Finding footage

Tracking across cameras needs several cameras that overlap a little, recorded at the same moment, with their positions known and a license that allows showing them. NVIDIA publishes such recordings. Most are computer simulations, which look a little stiff but have one big advantage: the true position of everyone is known at every moment, so the result can be measured.

I chose a hospital lobby and six of its cameras. Before trusting any score, I checked that the video and the true positions belong to the same moment, by shifting one against the other. They fit best without a shift.

## What went wrong

### Legs behind counters

The usual way to place someone on the floor is to take the bottom of the box around them. In a lobby full of desks, that is often the edge of a desk, and the person lands meters away. Now an upright body of known size is fitted to whichever joints are in view. The spacing between head and hips says how far away someone is even when the legs are hidden. The first try was wrong because a formula divided by the same number once instead of twice. After that, half of all sightings landed within about 15 centimeters.

### Following everyone at once

The first tracker took sightings from all six cameras together, moment by moment, and decided at once who was who. It gave 38 people 111 numbers, and numbers jumped from person to person when people passed each other. A wrong decision could never be taken back.

The second try decides late. It follows people inside one camera only, and stops whenever two people could be confused. That gives thousands of short pieces, and about 99 percent of all sightings are in a piece that belongs to one person. Only then are pieces joined, the surest pair first, with the whole recording to look at.

The first run of that broke paths far too often. When a piece ended in doubt, its last sighting kept casting doubt on the piece that followed, so the next one ended too, and so on. Ending both at once fixed it.

### Tall people

People far from the cameras got two numbers at once, a few meters apart. The program averaged many sightings and grew very sure of the spot. But someone taller than average is placed too close in every single frame, and averaging does not remove an error that is always the same. Part of the error is now treated as lasting, and the double numbers mostly went away.

The rest were people so far off that nobody could place them well. A number is now only given to someone whose place was known to within half a meter at some moment.

### One number, two people

One number went from a person who left to another who came 19 seconds later in similar clothes. Trying shorter limits showed that joining across more than 15 seconds gained nothing, so the limit is 15.

### Half the cameras were blind

To see how the method does on something it was not adjusted to, I set aside a second scene and scored it once. It found only 73 percent of the people. I looked into why, and in three of the six cameras not one person had been placed on the floor. The files store each camera's position as a table of numbers, and for a camera facing away from the building's origin every sign in that table is flipped. My code took that to mean everyone stood behind the camera. In the hospital scene all six cameras happen to face the other way, so nothing had shown it.

The fix is one line and changes nothing in the first scene. But I had now looked closely at the second scene, so it was no longer a fair test. I fetched a third one and scored that once. All results are in the README, including the one from before the fix.

@@MORE@@
## What it taught

- Deciding late beats deciding fast when the whole recording is there.
- An error that repeats is worse than a big one that varies, because averaging makes the program surer of it.
- A score on the scene you work with says little. The second scene found a mistake in minutes that the first could never have shown.

## What's next

- Estimate the cameras' positions from the pictures, so that it works in a building nobody has measured.
- Tell people in the same clothes apart over longer gaps.

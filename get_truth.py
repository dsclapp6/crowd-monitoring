"""Downloads the true positions of one scene for a range of frames, without the whole file (which can be 200 MB).

  python get_truth.py <file URL> <first frame> <last frame> <out.json>"""
import json
import re
import sys
import time
import urllib.request

import certifi
import ssl

url, first, last, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
ctx = ssl.create_default_context(cafile=certifi.where())
FRAME = re.compile(r'"(\d+)"\s*:\s*(?=\[)')


def part(a, n):
    for _ in range(200):                                    # flaky connections: keep trying
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{a + n - 1}"})
            with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
                return r.read().decode("utf8", "ignore"), int(r.headers["Content-Range"].split("/")[1])
        except OSError:
            time.sleep(20)
    raise SystemExit("gave up: no connection")


def frame_at(pos):
    text, _ = part(pos, 400000)
    m = FRAME.search(text)
    return int(m[1])


_, size = part(0, 10)
lo, hi = 0, size                                            # frames are stored in order: find the start by halving
while hi - lo > 3_000_000:
    mid = (lo + hi) // 2
    lo, hi = (mid, hi) if frame_at(mid) < first else (lo, mid)
text, pos, got = "", lo, {}
dec = json.JSONDecoder()
while True:
    chunk, _ = part(pos, 2_000_000)
    text += chunk
    pos += 2_000_000
    marks = list(FRAME.finditer(text))
    for a in marks[:-1]:
        n = int(a[1])
        if first <= n <= last:
            got[n] = dec.raw_decode(text, a.end())[0]
    if (marks and int(marks[-1][1]) > last) or pos >= size:
        break
    text = text[marks[-1].start():] if marks else text
json.dump(got, open(out, "w"))
print(f"frames {min(got)} to {max(got)}, {len(got)} of them")

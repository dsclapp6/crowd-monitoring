"""Download the footage and weights into data/ and models/ (about 1 GB). Only the needed files are pulled
out of the big MOTChallenge zips. Footage: CC BY-NC-SA 3.0 (MOTChallenge); ETH Walking Pedestrians: research data,
no licence text in the archive. Sources and terms are listed in README.md."""
import io
import ssl
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import certifi

ROOT = Path(__file__).parent
SSL = ssl.create_default_context(cafile=certifi.where())
MOT = "https://motchallenge.net/data/"


def get(url, **headers):
    for tries in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), context=SSL)
        except urllib.error.HTTPError as e:
            asked = e.headers.get("Retry-After", "")
            wait = int(asked) if asked.isdigit() else 30
            if e.code not in (429, 503) or tries == 3 or wait > 120:
                raise
            print(f"the server asks to wait: trying again in {wait} s", flush=True)
            time.sleep(wait)


class Remote(io.RawIOBase):
    """A file on a web server that zipfile can jump around in without downloading all of it."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), context=SSL) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    seekable = readable

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + off
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        with get(self.url, Range=f"bytes={self.pos}-{min(self.pos + len(buf), self.size) - 1}") as r:
            data = r.read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def pull(name, wanted, buffer=1 << 24):
    z = zipfile.ZipFile(io.BufferedReader(Remote(MOT + name), buffer))
    for i in z.infolist():
        if any(w in i.filename for w in wanted) and not (ROOT / "data" / i.filename).exists():
            z.extract(i, ROOT / "data")


def main():
    pull("MOT15.zip", ["train/PETS09-S2L1/"])
    pull("MOT20.zip", ["train/MOT20-01/"])
    pull("MOT17.zip", ["train/MOT17-02-FRCNN/", "train/MOT17-04-FRCNN/"])     # only for the tracker comparison
    pull("MOT20.zip", [f"MOT20-0{s}/{f}" for s in (3, 5) for f in ("gt/", "seqinfo")]
         + [f"MOT20-03/img1/{n:06d}" for n in range(100, 2401, 200)] + [f"MOT20-05/img1/{n:06d}" for n in range(100, 3301, 275)], 400_000)
    clip = ROOT / "data/MOT20/clip05"                # five seconds in a row from the densest sequence
    if not clip.exists():
        z = zipfile.ZipFile(io.BufferedReader(Remote(MOT + "MOT20.zip"), 1 << 23))
        files = {f"{n:06d}.jpg": z.read(f"MOT20/train/MOT20-05/img1/{n:06d}.jpg") for n in range(1501, 1626)}
        clip.mkdir(parents=True)
        for name, data in files.items():
            (clip / name).write_bytes(data)
    if not (ROOT / "data/ewap").exists():
        with get("https://data.vision.ee.ethz.ch/cvl/aem/ewap_dataset_full.tgz") as r:
            tarfile.open(fileobj=io.BytesIO(r.read())).extractall(ROOT / "data", filter="data")
        (ROOT / "data/ewap_dataset").rename(ROOT / "data/ewap")
    hub = "https://huggingface.co/"
    files = {"data/demo/shibuya.webm": "https://upload.wikimedia.org/wikipedia/commons/5/53/Shibuya_Crossing%2C_Tokyo%2C_Japan_%28video%29.webm",
             "data/demo/madero.webm": "https://upload.wikimedia.org/wikipedia/commons/5/5b/Cruce_peatonal_de_Eje_Central_L%C3%A1zaro_C%C3%A1rdenas_y_Avenida_Madero%2C_Ciudad_de_M%C3%A9xico.webm",
             "models/zip_n_nwpu.pth": hub + "Yiming-M/ZIP-N/resolve/main/checkpoints/nwpu/best_nae.pth",
             "models/yunet.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"}
    for size in ("medium", "small"):
        for f in ("config.json", "model.safetensors"):
            files[f"models/dfine-{size}/{f}"] = f"{hub}ustc-community/dfine-{size}-obj2coco/resolve/main/{f}"
    missing = []
    for name, url in files.items():
        if not (ROOT / name).exists():
            (ROOT / name).parent.mkdir(parents=True, exist_ok=True)
            try:
                with get(url, **{"User-Agent": "crowd-monitoring-setup/1.0"}) as r:
                    part = ROOT / (name + ".part")
                    part.write_bytes(r.read())
            except OSError as e:
                missing.append(f"{name}: {e}\n  open {url} in a browser and save it there, or run this again later")
                continue
            part.rename(ROOT / name)                     # only a finished download gets the real name
    if missing:
        raise SystemExit("\n".join(["could not download:", *missing]))


if __name__ == "__main__":
    main()

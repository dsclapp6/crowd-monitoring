"""Writes the two networks the website uses: web/models/people.onnx and web/models/density.onnx.
  pip install onnx onnxruntime onnxsim && python export_web.py
Weights are stored with 16 bits instead of 32 to halve the download, and widened again when the browser loads them,
so every browser can run them. The script stops if a result moves noticeably from the desktop version."""
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import onnxsim
import torch
from onnx import TensorProto, helper, numpy_helper

import density
import detector

ROOT = Path(__file__).parent
OUT = ROOT / "web/models"
SIDE = 640


class People(torch.nn.Module):
    def __init__(self):
        super().__init__()
        d = detector.Detector(ROOT / "models/dfine-small", SIDE)
        self.net, self.person = d.net.cpu().float(), d.person

    def forward(self, x):
        o = self.net(pixel_values=x)
        return o.logits[..., self.person].sigmoid(), o.pred_boxes


class Density(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = density.DensityCounter().cpu()

    def forward(self, x):
        mean, std = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        n = self.net
        y = torch.nn.functional.interpolate(n.encoder((x - mean) / std)[0], scale_factor=2.0, mode="bilinear", align_corners=False)
        y = n.decoder(n.refiner(y))
        return n.pi_head(y).softmax(1)[:, 1] * (n.bin_head(y).softmax(1) * n.bin_centers[:, 1:]).sum(1)


def halve(path):
    """Store big weights as 16-bit numbers, each followed by a step that widens it back to 32."""
    m, fine = onnxsim.simplify(onnx.load(path))         # work out the constant parts now: some have no graphics-card version
    assert fine
    g, casts = m.graph, []
    for i, w in enumerate(list(g.initializer)):
        if w.data_type == TensorProto.FLOAT and np.prod(w.dims) > 256:
            name = w.name
            small = numpy_helper.from_array(np.clip(numpy_helper.to_array(w), -65504, 65504).astype(np.float16), name + "_16")
            g.initializer.remove(w)
            g.initializer.append(small)
            casts.append(helper.make_node("Cast", [small.name], [name], to=TensorProto.FLOAT, name=f"widen_{i}"))
    for n in reversed(casts):
        g.node.insert(0, n)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def export(net, x, path, outputs, axes=None):
    torch.onnx.export(net.eval(), x, path, input_names=["x"], output_names=outputs, opset_version=17, dynamo=False,
                      do_constant_folding=True, dynamic_axes=axes)
    halve(path)
    with torch.inference_mode():
        want = net(x)
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})
    want = [w.numpy() for w in (want if isinstance(want, tuple) else (want,))]
    print(f"{path.name}: {path.stat().st_size / 2**20:.1f} MiB")
    return want, got


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    im = cv2.imread(str(sorted((ROOT / "data/MOT20").rglob("*.jpg"))[0]))[:SIDE, :SIDE, ::-1]
    x = torch.from_numpy(im.copy()).permute(2, 0, 1)[None].float() / 255
    with torch.inference_mode():
        (p, b), (gp, gb) = export(People(), x, OUT / "people.onnx", ["person", "box"])
        # the network may list near-equal people in another order, so compare each with its closest match
        one, two = (np.c_[q, c] for q, c in ((p[0], b[0]), (gp[0], gb[0])))
        off = [abs(u[u[:, 0] > 0.3][:, None] - v[None]).max(2).min(1) for u, v in ((one, two), (two, one))]
        print("people found", len(off[0]), len(off[1]), "largest change", max(map(max, off)))
        assert len(off[0]) > 5 and max(map(max, off)) < 0.02
        (d,), (gd,) = export(Density(), x, OUT / "density.onnx", ["people"], {"x": {2: "h", 3: "w"}, "people": {1: "h16", 2: "w16"}})
        print("density estimate", d.sum(), gd.sum())
        assert abs(d.sum() - gd.sum()) < 0.02 * d.sum()

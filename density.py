"""Count a crowd without boxing anyone: the network outputs "people per 16x16 pixel block", and the blocks are summed.

ZIP-N by Yiming Ma et al. (https://arxiv.org/abs/2506.19955, MIT licence), trained on NWPU-Crowd.
Layers below are named to match the published weights. The result is an estimate, never a head count."""
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from torch import nn

from detector import DEVICE

WEIGHTS = Path(__file__).parent / "models/zip_n_nwpu.pth"


class Refine(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv1, self.norm1 = nn.Conv2d(i, i, 3, padding=1, groups=i, bias=False), nn.BatchNorm2d(i)
        self.conv2, self.norm2 = nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o)
        self.downsample = nn.Identity() if i == o else nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = torch.relu(self.norm1(self.conv1(x)))
        return torch.relu(self.norm2(self.conv2(y)) + self.downsample(x))


class DensityCounter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model("mobilenetv4_conv_small", pretrained=False, features_only=True, out_indices=[-1])
        self.refiner, self.decoder = Refine(960, 960), nn.Sequential(Refine(960, 480), Refine(480, 240))
        self.bin_head, self.pi_head = nn.Conv2d(240, 10, 1), nn.Conv2d(240, 2, 1)
        self.register_buffer("bin_centers", torch.zeros(1, 11, 1, 1))
        saved = torch.load(WEIGHTS, map_location="cpu", weights_only=True)["weights"]   # tensors only, runs no code
        self.load_state_dict({k.replace("backbone.", "").replace("refiner.refine", "refiner"): v for k, v in saved.items()})
        self.eval().to(DEVICE)

    @torch.inference_mode()
    def forward(self, bgr):
        """BGR image -> people per 16x16 block, shape (h/16, w/16)."""
        h, w = bgr.shape[:2]
        im = cv2.copyMakeBorder(bgr, 0, -h % 32, 0, -w % 32, cv2.BORDER_CONSTANT)[..., ::-1] / 255.0
        x = torch.tensor(((im - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None], dtype=torch.float32, device=DEVICE)
        x = nn.functional.interpolate(self.encoder(x)[0], scale_factor=2, mode="bilinear", align_corners=False)
        x = self.decoder(self.refiner(x))
        people = (self.bin_head(x).softmax(1) * self.bin_centers[:, 1:]).sum(1)
        return (self.pi_head(x).softmax(1)[:, 1] * people)[0].cpu().numpy()[: -(-h // 16), : -(-w // 16)]

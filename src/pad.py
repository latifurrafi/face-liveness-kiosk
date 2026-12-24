"""Presentation-attack detection from single images: colour texture + SVM, FFT moire cue, CNN, and their fusion."""
import json

import cv2
import joblib
import numpy as np
import torch
from torch import nn
from torchvision.models import (EfficientNet_B0_Weights, MobileNet_V3_Small_Weights, efficientnet_b0,
                                mobilenet_v3_small)

from src.common import MODELS

SCALE, SIZE = 1.4, 224   # crop side as a multiple of the face box; CNN input size
VIEWS = {"cnn": SCALE, "wide": 2.1}  # one CNN sees the face, the other also its surroundings (paper edges, screen frames)
VIEW_FILES = {"cnn": MODELS / "pad_cnn.pt", "wide": MODELS / "pad_wide.pt"}
CNN_FILE, SVM_FILE, FUSION_FILE = MODELS / "pad_cnn.pt", MODELS / "pad_lbp_svm.joblib", MODELS / "pad_fusion.json"
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def face_crop(image, box, scale=SCALE, size=SIZE, dx=0.0, dy=0.0):
    """Square around the face, shifted and shrunk to stay inside the picture (no padding to give anything away)."""
    h, w = image.shape[:2]
    side = max(8, int(round(min(max(box[2], box[3]) * scale, h, w))))
    x0 = int(np.clip(round(box[0] + box[2] / 2 - side / 2 + dx * side), 0, w - side))
    y0 = int(np.clip(round(box[1] + box[3] / 2 - side / 2 + dy * side), 0, h - side))
    crop = image[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)


# --- cue 1: classical colour texture -------------------------------------------------------------
def _uniform_table():
    table, code = np.full(256, 58, np.uint8), 0
    for value in range(256):
        bits = [(value >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            table[value], code = code, code + 1
    return table


UNIFORM = _uniform_table()


def lbp_features(crop):
    """Uniform LBP histograms (59 bins) of the 6 HSV and YCbCr channels, for the whole crop and its 4 quarters."""
    crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
    channels = np.dstack([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)]).transpose(2, 0, 1)
    c, code = channels[:, 1:-1, 1:-1], 0
    for bit, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        code = code + ((channels[:, 1 + dy:127 + dy, 1 + dx:127 + dx] >= c).astype(np.uint8) << bit)
    code = UNIFORM[code]
    parts = [code, code[:, :63, :63], code[:, :63, 63:], code[:, 63:, :63], code[:, 63:, 63:]]
    hist = [np.bincount(p[k].ravel(), minlength=59) / p[k].size for p in parts for k in range(6)]
    return np.sqrt(np.concatenate(hist)).astype(np.float32)  # square root = Hellinger kernel, better for histograms


# --- cue 2: frequency domain ---------------------------------------------------------------------
_wy, _wx = np.meshgrid(np.hanning(SIZE), np.hanning(SIZE), indexing="ij")
_fy, _fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(SIZE)), np.fft.fftshift(np.fft.fftfreq(SIZE)), indexing="ij")
_radius, _angle = np.hypot(_fx, _fy), np.mod(np.arctan2(_fy, _fx), np.pi)
_ring = np.minimum((_radius / 0.5 * 24).astype(int), 24)
_sector = (_angle / np.pi * 12).astype(int) % 12
_high = (_radius > 0.12) & (_radius <= 0.5)


def fft_features(crop):
    """Energy per frequency ring and direction, plus how sharply peaks stand out: screens add moire peaks."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    power = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * _wy * _wx))))
    rings = np.bincount(_ring.ravel(), power.ravel(), 25)[:24] / np.bincount(_ring.ravel(), minlength=25)[:24]
    sectors = np.bincount(_sector[_high], power[_high], 12) / np.bincount(_sector[_high], minlength=12)
    residual = power - np.append(rings, rings[-1])[_ring]
    peaks = np.percentile(residual[_high], [50, 90, 99, 99.9, 100])
    return np.concatenate([rings, np.sort(sectors), [sectors.max() - sectors.min()], peaks]).astype(np.float32)


# --- cue 3: CNN ------------------------------------------------------------------------------------
def build_cnn(arch, pretrained=False):
    """ImageNet network with its last layer replaced by a single live-or-spoof output."""
    if arch == "efficientnet_b0":
        net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
    else:
        net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        net.classifier[3] = nn.Linear(1024, 1)
    return net


def load_cnn(device="cpu", file=CNN_FILE):
    saved = torch.load(file, map_location="cpu", weights_only=True)
    net = build_cnn(saved["arch"])
    net.load_state_dict(saved["weights"])
    return net.to(device).eval()


def to_input(crop):
    return ((cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Pad:
    """Loads the trained cues. score() gives the fused probability that each face in a picture is live."""

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.fusion = json.loads(FUSION_FILE.read_text())
        self.threshold = self.fusion["threshold"]
        self.nets = {k: load_cnn(self.device, f) for k, f in VIEW_FILES.items() if k in self.fusion["weights"]}
        self.classic = joblib.load(SVM_FILE)

    @torch.inference_mode()
    def cues(self, image, boxes):
        out = {}
        for k, net in self.nets.items():
            x = torch.from_numpy(np.stack([to_input(face_crop(image, b, VIEWS[k])) for b in boxes])).to(self.device)
            out[k] = net(x).squeeze(1).float().cpu().numpy()
        crops = [face_crop(image, b) for b in boxes]
        out["lbp"] = self.classic["lbp"].decision_function(np.stack([lbp_features(c) for c in crops]))
        out["fft"] = self.classic["fft"].decision_function(np.stack([fft_features(c) for c in crops]))
        return out

    def fuse(self, cues):
        z = self.fusion["bias"] + sum(w * cues[k] for k, w in self.fusion["weights"].items())
        return 1 / (1 + np.exp(-z))

    def score(self, image, boxes):
        cues = self.cues(image, boxes)
        return self.fuse(cues), cues

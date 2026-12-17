"""Shared MobileNetV2 layers. Cache only the frozen part of the network."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v2

from prepare import DATA, array

torch.set_num_threads(3)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
WEIGHTS = Path("models/mobilenet_v2-7ebf99e0.pth")
DIGEST = "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f"


def backbone():
    if (
        not WEIGHTS.exists()
        or hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != DIGEST
    ):
        torch.hub.download_url_to_file(
            "https://download.pytorch.org/models/" + WEIGHTS.name,
            str(WEIGHTS),
            hash_prefix=DIGEST,
        )
    model = mobilenet_v2()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.features.eval()


def transform(rgb):
    x = torch.from_numpy(np.ascontiguousarray(rgb)).float().permute(0, 3, 1, 2) / 255
    return (
        x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]


def head():
    return nn.Sequential(
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(1280, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 36),
    )


def mlp():
    return nn.Sequential(
        nn.Linear(63, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 36),
    )


@torch.no_grad()
def features(kind, augment=False):
    dest = DATA / (kind + ("_aug" if augment else "") + "_features.npy")
    if not dest.exists():
        rgb = array(kind)
        if augment:
            rng = np.random.default_rng(42)
            for i, frame in enumerate(rgb):
                angle = rng.uniform(-12, 12)
                matrix = cv2.getRotationMatrix2D((112, 112), angle, 1)
                rgb[i] = cv2.warpAffine(
                    frame, matrix, (224, 224), borderMode=cv2.BORDER_REFLECT
                )
        encoder = backbone()[:-2].eval().to(DEVICE)
        parts = []
        for start in range(0, len(rgb), 32):
            parts.append(
                encoder(transform(rgb[start : start + 32]).to(DEVICE))
                .cpu()
                .half()
                .numpy()
            )
        tmp = dest.with_suffix(".tmp.npy")
        np.save(tmp, np.concatenate(parts))
        tmp.replace(dest)
    return torch.from_numpy(np.load(dest)).float()


if __name__ == "__main__":
    for kind in ("full", "crop"):
        print(kind, features(kind).shape, flush=True)

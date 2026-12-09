"""Helpers for the photo demo: load_model() and prepare_image()."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models
from torchvision.transforms import functional as TF

HERE = Path(__file__).resolve().parent


def prepare_image(path, metadata):
    """Turn one photo into model input, shape (3, 224, 224)."""
    image = Image.open(path).convert("RGB")
    image = TF.resize(image, metadata["resize"])        # Shorter side becomes 256.
    image = TF.center_crop(image, metadata["crop"])     # Keep the middle 224 by 224.
    pixels = torch.from_numpy(np.array(image))          # (224, 224, 3), 0 to 255.
    pixels = pixels.to(torch.float32) / 255             # 0 to 1.
    pixels = (pixels - torch.tensor(metadata["mean"])) / torch.tensor(metadata["std"])
    return pixels.permute(2, 0, 1)                      # Channels first.


def load_model():
    """Build the network, load the downloaded weights and read metadata.json.

    Never downloads: run prepare_photo_demo.py first. The model it returns ends
    with one extra step. It rescales each row's 1,000 scores so they are
    positive and add up to 1. The largest score stays the largest.
    """
    metadata = json.loads((HERE / "metadata.json").read_text())
    weights = HERE / metadata["weights"]["path"]
    if not weights.is_file():
        raise FileNotFoundError("Run prepare_photo_demo.py once before the demo")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != metadata["weights"]["sha256"]:
        raise ValueError("Weights checksum mismatch; delete artifacts/ and prepare again")
    layers = models.mobilenet_v3_small()
    layers.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model = nn.Sequential(layers, nn.Softmax(dim=1))
    model.eval()
    return model, metadata

"""The mammographic-mass model and two helpers: load_model() and prepare()."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
LABELS = ["benign", "malignant"]


def architecture():
    """The trained layers. Their two outputs can be any size, positive or negative."""
    return nn.Sequential(nn.Linear(11, 12), nn.ReLU(), nn.Linear(12, 2))


def prepare(records, metadata):
    """Turn patient records into model input, shape (N, 11).

    The target and the BI-RADS rating are never used.
    """
    age = torch.tensor([[float(row["age"])] for row in records], dtype=torch.float32)
    shape = torch.tensor([int(row["shape"]) for row in records])
    margin = torch.tensor([int(row["margin"]) for row in records])
    density = torch.tensor([int(row["density"]) for row in records])
    if not (torch.isfinite(age).all() and ((shape >= 1) & (shape <= 4)).all()
            and ((margin >= 1) & (margin <= 5)).all()
            and ((density >= 1) & (density <= 4)).all()):
        raise ValueError("Expected a finite age, shape and density codes 1 through 4, "
                         "and margin codes 1 through 5")
    age = (age - torch.tensor(metadata["mean"])) / torch.tensor(metadata["std"])
    shape = F.one_hot(shape - 1, num_classes=4).to(torch.float32)
    margin = F.one_hot(margin - 1, num_classes=5).to(torch.float32)
    density = density.to(torch.float32).unsqueeze(1)
    return torch.cat([age, shape, margin, density], dim=1)


def load_model():
    """Build the network, load weights.pt and read metadata.json.

    The model it returns ends with one extra step. It rescales each row's two
    scores so they are positive and add up to 1. The larger score stays larger.
    """
    metadata = json.loads((HERE / "metadata.json").read_text())
    layers = architecture()
    layers.load_state_dict(torch.load(HERE / "weights.pt", map_location="cpu",
                                      weights_only=True))
    model = nn.Sequential(layers, nn.Softmax(dim=1))
    model.eval()
    return model, metadata

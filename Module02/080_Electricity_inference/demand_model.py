"""The demand model and three helpers: load_model(), make_windows() and forecast()."""
import json
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
WINDOW = 336    # One week of half hours.


def architecture():
    return nn.Linear(WINDOW, 1)


def make_windows(stream, width):
    """Every run of `width` consecutive values, and the value that follows each run."""
    inputs = []
    targets = []
    for start in range(len(stream) - width):
        inputs.append(stream[start:start + width])
        targets.append(stream[start + width])
    return torch.stack(inputs), torch.stack(targets)


def forecast(model, history, metadata, steps=48):
    """Forecast `steps` half hours from histories in MW, shape (N, 336). Returns MW, shape (N, steps).

    The model predicts one half hour. Each prediction joins the window and the
    oldest value leaves, so later steps are built on earlier predictions.
    """
    mean, std = metadata["mean"], metadata["std"]
    window = (torch.as_tensor(history, dtype=torch.float32) - mean) / std
    if window.ndim != 2 or window.shape[1] != WINDOW:
        raise ValueError(f"Expected histories with shape (N, {WINDOW})")
    predictions = []
    with torch.inference_mode():
        for _ in range(steps):
            next_value = model(window)                          # (N, 1)
            predictions.append(next_value)
            window = torch.cat([window[:, 1:], next_value], dim=1)
    return torch.cat(predictions, dim=1) * std + mean


def load_model():
    """Build the model, load weights.pt and read metadata.json."""
    metadata = json.loads((HERE / "metadata.json").read_text())
    model = architecture()
    model.load_state_dict(torch.load(HERE / "weights.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()
    return model, metadata

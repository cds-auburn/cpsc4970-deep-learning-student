"""Train the demand model and save weights.pt and metadata.json.

Needs artifacts/neso-half-hourly-all.csv: run prepare_electricity_demo.py first.
Trains on every half hour before 2024. demand.csv (2024 onward) is never used here.
"""
import csv
import json
from pathlib import Path

import torch

from demand_model import WINDOW, architecture

HERE = Path(__file__).resolve().parent
TRAIN_BEFORE = "2024-01-01"


def main():
    times, demand = [], []
    with (HERE / "artifacts/neso-half-hourly-all.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["time_utc"] < TRAIN_BEFORE:
                times.append(row["time_utc"])
                demand.append(float(row["national_demand_mw"]))
    demand = torch.tensor(demand, dtype=torch.float64)
    mean = demand.mean().item()
    std = demand.std(correction=0).item()
    z = (demand - mean) / std

    # One row per sample: 336 standardized values, then the value that follows.
    samples = z.unfold(0, WINDOW + 1, 1)
    x, y = samples[:, :WINDOW], samples[:, WINDOW:]

    # A linear model has an exact best fit (least squares), so there are no
    # epochs and no random numbers here. A later module covers training.
    design = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], dim=1)
    solution = torch.linalg.lstsq(design, y).solution

    model = architecture()
    with torch.no_grad():
        model.weight.copy_(solution[:WINDOW].T)
        model.bias.copy_(solution[WINDOW])
    torch.save(model.state_dict(), HERE / "weights.pt")

    metadata = {
        "window": WINDOW,
        "minutes_per_step": 30,
        "mean": mean,
        "std": std,
        "units": "MW",
        "training_first": times[0],
        "training_last": times[-1],
        "training_values": len(demand),
        "training_samples": len(x),
    }
    (HERE / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

"""Classify all the test records. Needs PyTorch; no network."""
import csv

import torch
from mass_model import HERE, load_model, prepare


def main():
    model, metadata = load_model()
    with (HERE / "test.csv").open(newline="") as file:
        records = list(csv.DictReader(file))
    x = prepare(records, metadata)
    with torch.inference_mode():
        scores = model(x)
        predicted = scores.argmax(dim=1)
    print("Inputs:", tuple(x.shape), "Outputs:", tuple(scores.shape))
    print("row  target     prediction  malignant score")
    for row, label, p in zip(records, predicted.tolist(), scores[:, 1].tolist()):
        print(f"{row['source_row']:>3}  {metadata['labels'][int(row['target'])]:<10} "
              f"{metadata['labels'][label]:<10}  {p:.3f}")
    expected = torch.tensor([int(r["target"]) for r in records])
    print("Correct:", int((predicted == expected).sum()), "/", len(records))


if __name__ == "__main__":
    main()

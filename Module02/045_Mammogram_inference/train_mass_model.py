"""How we made weights.pt, metadata.json and demo.csv. You don't need to run this.

Nothing here was tuned using the demo records.
"""
import csv
import hashlib
import json

import torch
from mass_model import HERE, LABELS, architecture, prepare

SEED = 497045
FIELDS = ["birads", "age", "shape", "margin", "density", "severity"]


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = HERE / "mammographic_masses.data"
    records = []
    for index, row in enumerate(csv.reader(source.open()), start=1):
        if "?" in row:
            continue    # 131 of the 961 records have a missing value. We leave them out.
        original = dict(zip(FIELDS, row))
        records.append(dict(source_row=index, age=int(original["age"]),
                            shape=int(original["shape"]), margin=int(original["margin"]),
                            density=int(original["density"]),
                            birads=int(original["birads"]),
                            target=int(original["severity"])))
    train, heldout = [], []
    for label in (0, 1):
        indices = [i for i, r in enumerate(records) if r["target"] == label]
        order = torch.randperm(len(indices)).tolist()
        count = round(len(indices) * 0.2)
        heldout.extend(indices[i] for i in order[:count])
        train.extend(indices[i] for i in order[count:])
    age = torch.tensor([[float(records[i]["age"])] for i in train])
    metadata = dict(seed=SEED, continuous=["age"], labels=LABELS,
                    mean=age.mean(0).tolist(),
                    std=age.std(0, correction=0).tolist(),
                    shape_order=[1, 2, 3, 4], margin_order=[1, 2, 3, 4, 5],
                    density_levels=[1, 2, 3, 4],
                    input_order=["age", "shape", "margin", "density"],
                    input_shape=["N", 11], output_shape=["N", 2],
                    train_rows=[records[i]["source_row"] for i in train],
                    heldout_rows=[records[i]["source_row"] for i in heldout],
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    torch_version=str(torch.__version__), updates=500,
                    learning_rate=0.01, weight_decay=0.02)
    x = prepare(records, metadata)
    y = torch.tensor([r["target"] for r in records])
    model = architecture()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.02)
    for _ in range(500):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x[train]), y[train])
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        predictions = model(x[heldout]).argmax(1)
    confusion = [[int(((y[heldout] == a) & (predictions == b)).sum())
                  for b in (0, 1)] for a in (0, 1)]
    metadata["heldout_confusion_actual_by_predicted"] = confusion
    metadata["heldout_accuracy"] = float((predictions == y[heldout]).float().mean())
    torch.save(model.state_dict(), HERE / "weights.pt")
    (HERE / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Save every held-out record, in file order. No cherry-picking!
    with (HERE / "demo.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["source_row", "age", "shape", "margin",
                                                  "density", "birads", "target"])
        writer.writeheader()
        writer.writerows(records[i] for i in sorted(heldout))
    print(json.dumps({"train": len(train), "heldout": len(heldout),
                      "confusion": confusion, "accuracy": metadata["heldout_accuracy"]}))


if __name__ == "__main__":
    main()

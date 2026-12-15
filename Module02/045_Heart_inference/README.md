# Heart-disease classifier

A small model we trained for this course. Give it four measurements and a
chest-pain category from a patient record and it predicts whether heart
disease was recorded: absence or presence.

This was the demo for an earlier version of lecture M2-045. The lecture now
uses `045_Mammogram_inference`. This one is an extra.

**This is a classroom example, not a medical tool.** It labels old records. It
does not predict anyone's future.

## Files

| File | What it is |
|---|---|
| `heart_inference.py` | A script that classifies all 61 demo records. |
| `heart_model.py` | Two helpers: `load_model()` and `prepare()`. |
| `weights.pt` | The learned weights and biases. |
| `metadata.json` | Feature order, training means and standard deviations, labels. |
| `demo.csv` | The 61 records the model was **not** trained on. |
| `processed.cleveland.data` | All 303 records, as downloaded. |
| `heart-disease.names` | The original description of every column. |
| `train_heart_model.py` | How we made the weights, metadata and demo file. You don't need to run it. |

Keep `weights.pt` and `metadata.json` together. The saved means, standard
deviations and labels only make sense with these weights.

## Input preparation

The model wants a float32 tensor of shape `(N, 8)`: one row per patient. A
single patient is `(1, 8)`.

**Columns 0 to 3** are measurements, in this order (also in
`metadata["continuous"]`):

| Column | Key | Measurement | Unit |
|---|---|---|---|
| 0 | `age` | Age | years |
| 1 | `trestbps` | Resting blood pressure | mm Hg |
| 2 | `chol` | Serum cholesterol | mg/dL |
| 3 | `thalach` | Maximum heart rate achieved | beats/min |

Standardize each one before the model sees it:

```python
x = (measurements - mean) / std
```

Use `metadata["mean"]` and `metadata["std"]`. They came from the 242 training
records (population standard deviation, `correction=0`). Don't compute new
ones from the patients you are classifying!

**Columns 4 to 7** are the chest-pain category `cp` as a one-hot vector:

| `cp` | Meaning | One-hot |
|---|---|---|
| 1 | Typical angina | `[1, 0, 0, 0]` |
| 2 | Atypical angina | `[0, 1, 0, 0]` |
| 3 | Non-anginal pain | `[0, 0, 1, 0]` |
| 4 | Asymptomatic | `[0, 0, 0, 1]` |

The codes start at 1, so subtract one before `one_hot(..., num_classes=4)`.
Don't standardize these four values.

`prepare(records, metadata)` does all of this for you. Give it a list of
dictionaries with the original values, like the rows `csv.DictReader` returns.
It has no way to fill in a missing value. (These five columns have none in the
303 records.)

The actual diagnosis (`target`) and `source_row` are **not** inputs.

## Interpreting outputs

`model(x)` returns shape `(N, 2)`: two scores for each patient. The columns
are in the order of `metadata["labels"]`:

| Column | Label | Meaning in these records |
|---|---|---|
| 0 | `absence` | The original diagnosis code `num` was 0. |
| 1 | `presence` | The original diagnosis code `num` was 1, 2, 3 or 4. |

The larger score is the prediction. `scores.argmax(dim=1)` gives one column
index per patient.

`scores.softmax(dim=1)` rescales each row so its two scores are positive and
add up to one. The winner stays the same. These are still not probabilities
you can trust, and certainly not medical ones.

## Try it

You need PyTorch. A CPU is plenty, and nothing
needs a network connection. Run this from the demo's folder:

```python
import csv
import torch
from heart_model import load_model, prepare

model, metadata = load_model()
with open("demo.csv", newline="") as file:
    records = list(csv.DictReader(file))

x = prepare(records[:3], metadata)
with torch.inference_mode():
    scores = model(x)

class_ids = scores.argmax(dim=1)
print([metadata["labels"][i] for i in class_ids.tolist()])
# ['presence', 'presence', 'absence']
```

Or classify all 61 demo records:

```sh
python heart_inference.py
```

## The lecture notebook

The notebook from the lecture is added to this folder after the lecture is
recorded. Open it from here so it can find the helpers, the model files and
the data.

## How good is it?

Not very! It gets 41 of the 61 demo records right (67%). The second demo
record is one of the mistakes, and the model gives it a large score anyway.

That is one small test, not a benchmark, and nothing like a clinical study.

## How it was trained

You don't need any of this to use the model.

- A random shuffle (seed 497030) kept 20% of each class out of training: 61
  records in `demo.csv`, 242 for training. `metadata.json` lists which rows
  went where.
- The network is 8 → 12 → 2 with ReLU after the hidden layer.
- Training was 500 updates of Adam on all 242 records at once, with learning
  rate 0.01 and weight decay 0.02.
- We chose these settings before looking at any predictions for the demo
  records.
- We trained with PyTorch 2.2.2, then checked the saved weights with PyTorch
  2.15.0 in the course Docker image. Retrain with other versions and the
  numbers can change a little.

## Data

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989).
[Heart Disease](https://doi.org/10.24432/C52P4X). UCI Machine Learning
Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`processed.cleveland.data` and `heart-disease.names` come from
`https://archive.ics.uci.edu/static/public/45/heart+disease.zip`, unchanged.

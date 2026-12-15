# Mammographic-mass classifier

A small model we trained for this course. A radiologist found a mass on a
mammogram and described it. Give the model the patient's age and that
description and it predicts what the biopsy found: benign or malignant.

This is the demo for lectures M2-040 and M2-045.

**This is a classroom example, not a medical tool.** It labels old records. It
does not diagnose anyone.

## Files

| File | What it is |
|---|---|
| `mass_inference.py` | A script that classifies all 166 test records. |
| `mass_model.py` | Two helpers: `load_model()` and `prepare()`. |
| `weights.pt` | The learned weights and biases. |
| `metadata.json` | Input order, the training mean and standard deviation of age, labels. |
| `test.csv` | The 166 records the model was **not** trained on. |
| `mammographic_masses.data` | All 961 records, as downloaded. |
| `mammographic_masses.names` | The original description of every column. |
| `train_mass_model.py` | How we made the weights, metadata and test file. You don't need to run it. |

Keep `weights.pt` and `metadata.json` together. The saved mean, standard
deviation and labels only make sense with these weights.

## The columns

`test.csv` has one row per mass:

| Column | Kind | Values |
|---|---|---|
| `source_row` | row ID | The record's line in `mammographic_masses.data`. Not an input. |
| `age` | continuous | The patient's age in years. |
| `shape` | categorical | 1 round, 2 oval, 3 lobular, 4 irregular |
| `margin` | categorical | 1 circumscribed, 2 microlobulated, 3 obscured, 4 ill-defined, 5 spiculated |
| `density` | ordinal | 1 high, 2 iso, 3 low, 4 fat-containing |
| `birads` | ordinal | The radiologists' own rating of the mass. Not an input. See below. |
| `target` | label | 0 benign, 1 malignant: what the biopsy found. Not an input. |

The margin is the edge of the mass. Density compares the mass with the tissue
around it ("iso" means about the same). Notice that the density codes run
from high to low: the **smallest** code is the densest.

## Input preparation

The model wants a float32 tensor of shape `(N, 11)`: one row per mass. A
single mass is `(1, 11)`.

| Columns | What | How |
|---|---|---|
| 0 | `age` | Standardized: `(age - mean) / std` |
| 1 to 4 | `shape` | One-hot, four positions |
| 5 to 9 | `margin` | One-hot, five positions |
| 10 | `density` | The code itself, 1 to 4, as a float |

Use `metadata["mean"]` and `metadata["std"]` for age. They came from the 664
training records (population standard deviation, `correction=0`). Don't
compute new ones from the records you are classifying!

The shape and margin codes start at 1, so subtract one before
`one_hot(...)`. Don't standardize the one-hot values or the density code.

`prepare(records, metadata)` does all of this for you. Give it a list of
dictionaries with the original values, like the rows `csv.DictReader` returns.
It has no way to fill in a missing value.

## Interpreting outputs

`model(x)` returns shape `(N, 2)`: two scores for each mass. Each score is
between 0 and 1, and the two add up to 1. The columns are in the order of
`metadata["labels"]`:

| Column | Label | Meaning in these records |
|---|---|---|
| 0 | `benign` | The biopsy found the mass benign. |
| 1 | `malignant` | The biopsy found the mass malignant. |

The larger score is the prediction. `scores.argmax(dim=1)` gives one column
index per mass.

The scores look like probabilities, but don't trust them as probabilities,
and certainly not as medical ones. The model from `load_model()` ends with a
step that rescales each row's two scores so they are positive and add up to 1.
We look at that step later in the course.

## Try it

You need PyTorch. A CPU is plenty, and nothing needs a network connection.
Run this from the demo's folder:

```python
import csv
import torch
from mass_model import load_model, prepare

model, metadata = load_model()
with open("test.csv", newline="") as file:
    records = list(csv.DictReader(file))

x = prepare(records[:3], metadata)
with torch.inference_mode():
    scores = model(x)

class_ids = scores.argmax(dim=1)
print([metadata["labels"][i] for i in class_ids.tolist()])
# ['benign', 'malignant', 'malignant']
```

Or classify all 166 test records:

```sh
python mass_inference.py
```

## The lecture notebook

The notebook from the lecture is added to this folder after the lecture is
recorded. Open it from here so it can find the helpers, the model files and
the data.

## How good is it?

It gets 132 of the 166 test records right (80%). Always answering "benign"
would get 85 (51%).

## The radiologists' rating

`birads` is the BI-RADS assessment: two physicians looked at the mammogram and
rated the mass, from 1 (definitely benign) to 5 (highly suggestive of
malignancy). It is their answer to our question, so the model does not get to
see it.

It makes a nice comparison, though. Call a mass malignant when its rating is 5
and you get 136 of the 166 test records right (82%). Our model gets 132 from
the age and three descriptions, without the image.

That is one small test, not a benchmark, and nothing like a clinical study.

## How it was trained

You don't need any of this to use the model.

- 131 of the 961 records have a missing value (a `?`), or 130 if you ignore
  the rating. We left out all 131 and kept the 830 complete ones.
- A random shuffle (seed 497045) kept 20% of each class out of training: 166
  records in `test.csv`, 664 for training. `metadata.json` lists which rows
  went where.
- The network is 11 → 12 → 2 with ReLU after the hidden layer.
- Training was 500 updates of Adam on all 664 records at once, with learning
  rate 0.01 and weight decay 0.02.
- We chose these settings before looking at any predictions for the test
  records.
- We trained with PyTorch 2.2.2. Retrain with another version and the numbers
  can change a little.

Some ratings in the full file are outside 1 to 5 (a few 0s and 6s, and one
55). None of those landed in `test.csv`.

## Data

Elter, M. (2007). [Mammographic Mass](https://doi.org/10.24432/C53K6Z). UCI
Machine Learning Repository,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The masses were
found on mammograms at the Institute of Radiology of the University
Erlangen-Nuremberg between 2003 and 2006.

`mammographic_masses.data` and `mammographic_masses.names` come from
`https://archive.ics.uci.edu/static/public/161/mammographic+mass.zip`,
unchanged.

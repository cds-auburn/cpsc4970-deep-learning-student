# Iris classifier

A small model we trained for this course. Give it an iris's four measurements
(in cm) and it predicts the species: setosa, versicolor or virginica.

This is the demo for lecture M2-030.

## Files

| File | What it is |
|---|---|
| `iris_inference.py` | A script that classifies all 25 test samples. |
| `iris_model.py` | Two helpers: `load_model()` and `prepare()`. |
| `weights.pt` | The learned weights and biases. |
| `metadata.json` | Feature order, training means and standard deviations, labels. |
| `test.csv` | The 25 samples the model was **not** trained on. |
| `iris.csv` | All 150 samples. |
| `train_iris_model.py` | How we made the weights, metadata and test file. You don't need to run it. |

Keep `weights.pt` and `metadata.json` together. The saved means, standard
deviations and labels only make sense with these weights.

## Input preparation

The model wants a float32 tensor of shape `(N, 4)`: one row per flower. A
single flower is `(1, 4)`.

The columns are sepal length, sepal width, petal length and petal width, in
that order, all in cm. (The same order is in `metadata["features"]`.)

Standardize each column before the model sees it:

```python
x = (measurements - mean) / std
```

Use `metadata["mean"]` and `metadata["std"]`. They came from the 125 training
samples (population standard deviation, `correction=0`). Don't compute new
ones from the flowers you are classifying!

`prepare(measurements, metadata)` does this for you. Give it centimeters, not
values you already standardized.

The species is **not** an input.

## Interpreting outputs

`model(x)` returns shape `(N, 3)`: three scores for each flower. The columns
are in the order of `metadata["labels"]`:

| Column | Label |
|---|---|
| 0 | `setosa` |
| 1 | `versicolor` |
| 2 | `virginica` |

The largest score is the prediction. `scores.argmax(dim=1)` gives one column
index per flower.

The scores are not probabilities.

## Try it

You need PyTorch and NumPy. A CPU is plenty.
Run this from the demo's folder:

```python
import numpy as np
import torch
from iris_model import load_model, prepare

model, metadata = load_model()
data = np.loadtxt("test.csv", delimiter=",", skiprows=1, dtype=np.float32)
test_x = torch.from_numpy(data[:, :4])

x = prepare(test_x[:3], metadata)
with torch.inference_mode():
    scores = model(x)

class_ids = scores.argmax(dim=1)
print([metadata["labels"][i] for i in class_ids.tolist()])
# ['virginica', 'setosa', 'virginica']
```

Or classify all 25 test samples:

```sh
python iris_inference.py
```

## The lecture notebook

The notebook from the lecture is added to this folder after the lecture is
recorded. Open it from here so it can find the helpers, the model files and
the data.

## How good is it?

It gets 22 of the 25 test samples right (88%). The three mistakes are all
versicolor flowers predicted as virginica.

That is one small test, not a benchmark.

Skip the standardization and it gets 6 of 25. Preprocessing matters!

## How it was trained

You don't need any of this to use the model.

- A random shuffle (seed 497040) put 25 samples in `test.csv` and left 125 for
  training. The test file has 10 setosa, 9 versicolor and 6 virginica.
  `metadata.json` lists which rows went where.
- The network is 4 → 8 → 3 with ReLU after the hidden layer.
- Training was 500 updates of Adam on all 125 samples at once, with learning
  rate 0.01 and weight decay 0.02.
- We chose these settings before looking at any test predictions.
- We used Python 3.14.7, PyTorch 2.15.0 and NumPy 2.5.5 in the course Docker
  image. Retrain with other versions and the numbers can change a little.

## Data

Fisher, R. A. (1936). [Iris](https://doi.org/10.24432/C56C76). UCI Machine
Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`iris.csv` is the copy distributed with scikit-learn 1.6.1 (BSD 3-Clause),
from
`https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.6.1/sklearn/datasets/data/iris.csv`.
The lecture loads the same file from that URL.

Both CSV files have one header line, then four measurements in cm and a
species code on each line: 0 = setosa, 1 = versicolor, 2 = virginica.

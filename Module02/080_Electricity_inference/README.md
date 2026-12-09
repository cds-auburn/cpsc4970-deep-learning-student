# Electricity-demand forecaster

A small model we trained for the course. Give it one week of half-hourly
electricity demand and it predicts the next half hour.

This is the demo for lecture M2-080.

## The model

A linear model: 336 inputs, one output. Each input is multiplied by its own
learned weight, the results are added, and one more learned number (the bias)
is added to that. That's 337 parameters. In PyTorch it is `nn.Linear(336, 1)`.

We trained it on Great Britain's national demand for every half hour from 2001
through 2023: 402,864 week-long histories, each with the half hour that
follows. Nothing from 2024 on was used.

## Files

| File | What it is |
|---|---|
| `demand_model.py` | Three helpers: `load_model()`, `make_windows()` and `forecast()`. |
| `weights.pt` | The trained weights. |
| `metadata.json` | The window size, and the mean and standard deviation from training. |
| `demand.csv` | Demand for every half hour, January 1, 2024 through November 13, 2026. The lecture uses this. |
| `electricity_inference.py` | A script: the lecture's numbers and plots, saved in `artifacts/results/`. |
| `example-results.json` | The numbers we got. |
| `train_demand_model.py` | How we trained the model. You don't need to run it. |
| `prepare_electricity_demo.py` | Downloads the demand data since 2001. Only needed for retraining. |
| `requirements.txt` | The libraries to install. |

## Setup

Start from the course image. From this folder:

```sh
python -m pip install -r requirements.txt
python electricity_inference.py
```

Nothing is downloaded. The model and the data are already here.

We have run this with Python 3.11 and PyTorch 2.2.2 on macOS. We have **not**
yet run it in the course Docker image. A notebook also needs Jupyter with
`ipykernel`.

## The lecture notebook

The notebook from the lecture is added to this folder after the lecture is
recorded. Open it from here so it can find the helpers, the model files and
the data.

## Input and output contract

### Input

A float tensor of shape `(N, 336)`: `N` histories. Each history is 336
consecutive half-hourly demand values, oldest first. That is one week.

Standardize the values first, with the mean and standard deviation in
`metadata.json`:

```python
x = (history - metadata["mean"]) / metadata["std"]
```

Those two numbers came from the training data. Don't recompute them from your
own history!

The model sees values only. It gets no timestamps, no temperature and no
weather.

### Output

Shape `(N, 1)`: the next half hour for each history, **standardized**. Convert
it back to MW:

```python
prediction = model(x) * metadata["std"] + metadata["mean"]
```

It is a number, not a set of class scores. There is no `argmax`.

### More than one half hour

The model only predicts one step. For a longer forecast, put each prediction
at the end of the window, drop the oldest value, and predict again.
`forecast(model, history, metadata, steps=48)` does this, starting from
histories in MW and returning MW.

Later steps are built on earlier predictions, so the misses build up.

## Our results

All from `demand.csv`, which the model never saw in training.

The lecture's example: the week of January 8–14, 2024, then January 15.

- Next half hour: 24,798 MW predicted, 24,975 MW observed.
- The day-long forecast peaks at 42,464 MW at 17:30. The observed peak was
  45,202 MW, higher than anything in the week before (43,764 MW).

Every window in the file:

| | Average miss |
|---|---|
| Next half hour, our model (49,968 predictions) | 263 MW |
| Next half hour, "same as the last half hour" | 669 MW |
| A full day ahead, our model (49,921 forecasts) | 1,385 MW |
| A full day ahead, "same time yesterday" | 1,903 MW |

Typical demand in these years is about 26,000 MW. `example-results.json` has
every number. Other library versions can give slightly different ones.

## Demand data

[NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data),
published by Great Britain's National Energy System Operator under the
[NESO Open Data Licence](https://www.neso.energy/data-portal/neso-open-licence).

Supported by National Energy SO Open Data.

`demand.csv` has two columns:

- `time_utc`: the start of the half hour.
- `national_demand_mw`: NESO's `ND` column (National Demand, MW).

NESO numbers the half hours of each local day (46 or 50 of them when the
clocks change). We converted those to UTC, so every row is 30 minutes after
the one before.

## Retraining

```sh
python prepare_electricity_demo.py
python train_demand_model.py
```

The first downloads NESO's yearly files to `artifacts/raw/`, which Git
ignores, and rebuilds `demand.csv`. The second writes `weights.pt` and
`metadata.json`.

A linear model has an exact best fit, so the training script computes it
directly. There are no epochs and no random numbers. A later module covers
how models are trained.

NESO still updates its recent files, so a rebuilt `demand.csv` may not match
ours exactly.

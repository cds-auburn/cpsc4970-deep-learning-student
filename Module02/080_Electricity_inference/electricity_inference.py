"""Run the demand model on the lecture's example, then save its numbers and the lecture's plots."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import StrMethodFormatter

from demand_model import HERE, forecast, load_model, make_windows

HISTORY, MODEL = "#16465c", "#a34700"
START = 336          # demand.csv begins January 1, 2024. The example week begins January 8.
DAY = 48             # Half hours in a day.


def style(ax):
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(labelsize=14)
    ax.yaxis.label.set_size(15)
    ax.xaxis.label.set_size(15)
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)


def plot_forecast(times, history, predictions=None, actual=None, days=7):
    """Plot the last `days` of the history, then whichever forecast layers are given.

    Every figure has the same size and vertical scale, so slides can stack them.
    """
    first = 336 - DAY * days
    fig, ax = plt.subplots(figsize=(12.5, 3.75))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.2)  # Fixed, so frames align.
    ax.plot(times[first:336], history[first:].numpy(), color=HISTORY, linewidth=2.5, label="History")
    ax.axvline(times[336], color="#333333", linestyle=":", linewidth=1.5)
    ax.text(times[336], 18600, " Forecast starts", ha="left", va="bottom", fontsize=14)
    if predictions is not None:
        ax.plot(times[336:], predictions.numpy(), color=MODEL, linestyle="--", linewidth=3, label="Forecast")
    if actual is not None:
        ax.plot(times[336:], actual.numpy(), color=HISTORY, linewidth=2, marker="o", markersize=3.5,
                label="Observed later")
    ax.set(xlim=(times[first], times[-1] + (times[1] - times[0]) / 2), ylim=(18000, 47000), ylabel="Demand (MW)")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    if days <= 3:
        ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))
        ax.xaxis.set_minor_formatter(mdates.DateFormatter("%H:%M"))
        ax.tick_params(axis="x", which="minor", labelsize=13, labelcolor="#444444")
    style(ax)
    # The legend sits above the axes: inside, it would cover a nightly minimum.
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=4, fontsize=14, frameon=False,
              borderaxespad=0.1, handlelength=2.5)
    fig.text(0.985, 0.02, "January 2024, UTC. Data: NESO. Supported by National Energy SO Open Data.",
             ha="right", va="bottom", fontsize=12, color="#444444")
    return fig


def plot_error_growth(by_step, yesterday):
    """Average miss against how far ahead the forecast is."""
    hours = [(step + 1) / 2 for step in range(DAY)]
    fig, ax = plt.subplots(figsize=(12.5, 3.75))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.2)
    ax.plot(hours, by_step, color=MODEL, linewidth=3, label="Our model, fed its own predictions")
    ax.axhline(yesterday, color=HISTORY, linestyle="--", linewidth=2, label="Rule: same time yesterday")
    ax.set(xlim=(0, 24.3), ylim=(0, 2200), xlabel="Hours ahead", ylabel="Average miss (MW)")
    ax.set_xticks(range(0, 25, 3))
    style(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, fontsize=14, frameon=False,
              borderaxespad=0.1, handlelength=2.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts/results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.switch_backend("Agg")  # Save files; a notebook importing plot_forecast keeps its own.
    plt.rcParams["svg.hashsalt"] = "M2-080"  # Reproducible SVG element IDs.

    model, metadata = load_model()
    mean, std = metadata["mean"], metadata["std"]
    values = np.loadtxt(HERE / "demand.csv", delimiter=",", skiprows=1, usecols=1)
    demand = torch.from_numpy(values).to(torch.float32)

    # The example: one week of history, then the day that follows.
    history = demand[START:START + 336]
    actual = demand[START + 336:START + 336 + DAY]
    day = forecast(model, history.unsqueeze(0), metadata)[0]
    first = datetime(2024, 1, 8)
    times = [first + timedelta(minutes=30 * step) for step in range(336 + DAY)]

    # Every window in the file: one half hour ahead.
    window_x, window_y = make_windows(demand, 336)
    with torch.inference_mode():
        predicted = model((window_x - mean) / std).squeeze(1) * std + mean
    miss = (predicted - window_y).abs()
    last_value = (window_x[:, -1] - window_y).abs()

    # Every possible day-long forecast in the file.
    starts = torch.arange(336, len(demand) - DAY + 1)
    histories = demand[starts.unsqueeze(1) + torch.arange(-336, 0)]
    later = demand[starts.unsqueeze(1) + torch.arange(DAY)]
    day_miss = (forecast(model, histories, metadata) - later).abs()
    yesterday = (demand[starts.unsqueeze(1) + torch.arange(DAY) - DAY] - later).abs()

    results = {
        "example": {
            "history_first": "2024-01-08T00:00:00Z", "forecast_first": "2024-01-15T00:00:00Z",
            "forecast_mw": day.tolist(), "observed_mw": actual.tolist(),
            "average_miss_mw": (day - actual).abs().mean().item(),
        },
        "next_half_hour": {
            "windows": len(window_y), "average_miss_mw": miss.mean().item(),
            "average_miss_same_as_last_value_mw": last_value.mean().item(),
            "fraction_within_500_mw": (miss < 500).float().mean().item(),
        },
        "day_ahead": {
            "forecasts": len(starts), "average_miss_mw": day_miss.mean().item(),
            "average_miss_by_step_mw": day_miss.mean(dim=0).tolist(),
            "average_miss_same_time_yesterday_mw": yesterday.mean().item(),
        },
    }
    (HERE / "example-results.json").write_text(json.dumps(results, indent=2) + "\n")

    # Week-long views show the forecast beside every known day. The comparisons
    # keep one known day, so the forecast day fills half of the width.
    for name, pred, obs, days in [
        ("history", None, None, 7), ("forecast", day, None, 7),
        ("forecast-day", day, None, 1), ("observed", day, actual, 1),
    ]:
        fig = plot_forecast(times, history, pred, obs, days)
        fig.savefig(args.output_dir / f"M2-080-{name}.svg")
        plt.close(fig)
    fig = plot_error_growth(day_miss.mean(dim=0).tolist(), yesterday.mean().item())
    fig.savefig(args.output_dir / "M2-080-error-growth.svg")
    plt.close(fig)

    print("Next half hour:", round(day[0].item()), "MW forecast,", round(actual[0].item()), "MW observed")
    print(f"All {len(window_y):,} windows: average miss {miss.mean().item():.0f} MW "
          f"(same-as-last-value rule: {last_value.mean().item():.0f} MW)")
    print(f"All {len(starts):,} day-long forecasts: average miss {day_miss.mean().item():.0f} MW "
          f"(same-time-yesterday rule: {yesterday.mean().item():.0f} MW)")
    print("Saved to", args.output_dir)


if __name__ == "__main__":
    main()

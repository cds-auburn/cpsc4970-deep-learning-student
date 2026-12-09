"""Download NESO's yearly demand files and join them. Only needed to retrain the model.

Writes two files:
    artifacts/neso-half-hourly-all.csv   every half hour since 2001 (training reads this)
    demand.csv                           2024 onward (the lecture reads this)

Standard library only. Yearly files are kept in artifacts/raw/ and not downloaded again.
"""

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
RAW = HERE / "artifacts/raw"
PACKAGE = "https://api.neso.energy/api/3/action/datapackage_show?id=historic-demand-data"
LONDON = ZoneInfo("Europe/London")
FORMATS = ["%Y-%m-%d", "%d-%b-%Y", "%d-%b-%y"]   # The yearly files don't agree.
DEMO_START = "2024-01-01"
DEMO_END = "2026-11-13"                           # Last complete day when we built demand.csv.


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    with urlopen(PACKAGE, timeout=120) as response:
        resources = json.load(response)["result"]["resources"]
    for resource in resources:
        path = RAW / f"{resource['name'][-4:]}.csv"
        if resource["format"] == "CSV" and not path.exists():
            with urlopen(resource["path"], timeout=300) as response:
                path.write_bytes(response.read())


def parse_date(text):
    for pattern in FORMATS:
        try:
            return datetime.strptime(text.title(), pattern).date()
        except ValueError:
            pass
    raise ValueError(f"Unrecognized date: {text}")


def start_utc(day, period):
    """Settlement period 1 starts at local midnight. Each one lasts 30 minutes."""
    midnight = datetime(day.year, day.month, day.day, tzinfo=LONDON).astimezone(timezone.utc)
    return midnight + timedelta(minutes=30 * (period - 1))


def main():
    download()
    rows = []
    for path in sorted(RAW.glob("*.csv")):
        with path.open(newline="") as stream:
            for record in csv.DictReader(stream):
                if record.get("FORECAST_ACTUAL_INDICATOR", "A") != "A":
                    continue  # The current year's file ends with forecasts.
                day = parse_date(record["SETTLEMENT_DATE"])
                rows.append((start_utc(day, int(record["SETTLEMENT_PERIOD"])), int(record["ND"])))
    rows.sort()
    rows = [(time.strftime("%Y-%m-%dT%H:%M:%SZ"), demand) for time, demand in rows]
    if any(datetime.fromisoformat(b[0][:-1]) - datetime.fromisoformat(a[0][:-1]) != timedelta(minutes=30)
           for a, b in zip(rows, rows[1:])):
        raise ValueError("The half hours are not consecutive")

    demo = [row for row in rows if DEMO_START <= row[0][:10] <= DEMO_END]
    for path, selected in [(HERE / "artifacts/neso-half-hourly-all.csv", rows), (HERE / "demand.csv", demo)]:
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["time_utc", "national_demand_mw"])
            writer.writerows(selected)
        print(f"{path.name}: {len(selected):,} half hours, {selected[0][0]} through {selected[-1][0]}")


if __name__ == "__main__":
    main()

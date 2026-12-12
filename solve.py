"""Structural flat-price model, using only released training features and labels.

Run: python solve.py --validate
Output: submission.csv. No third-party dependencies.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "itmo-hdu-flat-price-prediction-2026-2027"
DISTRICT = {
    "Centralnyj": 180000, "Kirovskij": 140000,
    "Krasnoselskij": 140000, "Moskovskij": 200000,
    "Nevskij": 150000, "Petrogradskij": 190000,
    "Vyborgskij": 140000,
}
ROOM_PENALTY = (0.0, 0.03, 0.05, 0.07, 0.08)


def predict(r):
    rooms = int(r["rooms_count"])
    floor = int(r["floor"])
    floor_max = int(r["floor_max"])
    extra_count = int(r["extra_area_count"])
    q = (
        1.12
        + 0.01 * (r["gas"] == "Yes")
        + 0.01 * (r["hot_water"] == "Yes")
        + 0.15 * (r["central_heating"] == "Yes")
        + 0.09 * (float(r["kitchen_area"]) > 10)
        + 0.04 * (float(r["bath_area"]) > 15)
        + 0.03 * (int(r["year"]) < 1940)
        + 0.02 * (float(r["ceil_height"]) > 3)
        - 0.02 * (floor_max >= 10)
        - 0.04 * (floor == 1)
        - 0.01 * (floor == floor_max)
        + 0.02 * (extra_count == 1)
        + 0.015 * (extra_count == 2)
        - ROOM_PENALTY[min(rooms, 4)]
    )
    return float(r["total_area"]) * DISTRICT[r["district_name"]] * (13 / 12) * q


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def metrics(errors):
    return {
        "n": len(errors),
        "RMSE": math.sqrt(fmean(e * e for e in errors)),
        "MAE": fmean(abs(e) for e in errors),
        "mean_error": fmean(errors),
        "min_error": min(errors),
        "max_error": max(errors),
        "outside_250000": sum(abs(e) > 250000.5 for e in errors),
    }


def validate(path):
    errors = [predict(r) - float(r["price"]) for r in read_rows(path)]
    print("All training data (descriptive, not leaderboard):", metrics(errors))
    for j in range(5):
        lo, hi = j * len(errors) // 5, (j + 1) * len(errors) // 5
        print(f"Block {j + 1} (descriptive):", metrics(errors[lo:hi]))
    print("Residual histogram, width 50000:",
          [sum(-250000 + j * 50000 <= e < -200000 + j * 50000
               for e in errors) for j in range(10)])
    print("Uniform-noise theoretical RMSE:", 250000 / math.sqrt(3))
    print("Uniform-noise theoretical MAE:", 125000)


def submit(test_path, output_path):
    ids = set()
    count = 0
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("index", "price"))
        for r in read_rows(test_path):
            idx = r["index"]
            if idx in ids:
                raise ValueError(f"Duplicate index: {idx}")
            ids.add(idx)
            value = predict(r)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid prediction: {idx}")
            writer.writerow((idx, math.floor(value + 0.5)))
            count += 1
    if not count:
        raise ValueError("Empty test data")
    print(f"Written {count} predictions: {output_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=ROOT / "submission.csv")
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()
    if args.validate:
        validate(args.data_dir / "data.csv")
    submit(args.data_dir / "test.csv", args.output)


if __name__ == "__main__":
    main()

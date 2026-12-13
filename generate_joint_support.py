"""Reconstructed Joint Support candidate; not the original lost experiment.

Usage: python generate_joint_support.py --validate
Uses only released training labels and test features. Standard library only.
"""
import argparse
import csv
import math
from pathlib import Path
from solve import DATA, DISTRICT, predict, read_rows

BOUND = 250000
SCALE = 18_000_000
SEEDS = (0, 193, 913, 2213)
GROUPS = tuple(sorted(DISTRICT))


def rounded(x):
    return math.floor(x + 0.5)


def fit(rows):
    # Joint feasible support: e - BOUND <= b_g + alpha*x <= e + BOUND.
    groups = {g: [] for g in GROUPS}
    for g, p, e in rows:
        groups[g].append((p / SCALE, e))
    if any(not items for items in groups.values()):
        raise ValueError("Missing district in fit")

    def bounds(alpha):
        result = {}
        for g, items in groups.items():
            lo, hi = -math.inf, math.inf
            for x, e in items:
                z = e - alpha*x
                lo = max(lo, z - BOUND)
                hi = min(hi, z + BOUND)
            result[g] = (lo, hi)
        return result

    def feasible(alpha):
        return all(lo <= hi + 1e-9 for lo, hi in bounds(alpha).values())

    if not feasible(0):
        raise ValueError("Baseline support is infeasible")

    def edge(sign):
        inside, outside = 0.0, float(sign)
        while feasible(outside):
            inside, outside = outside, outside * 2
            if abs(outside) > 1e8:
                raise ValueError("Unbounded slope")
        for _ in range(40):
            mid = (inside + outside) / 2
            if feasible(mid):
                inside = mid
            else:
                outside = mid
        return inside

    alpha = (edge(-1) + edge(1)) / 2
    offsets = {g: (lo+hi)/2 for g, (lo, hi) in bounds(alpha).items()}
    return alpha, offsets


def correction(g, p, model):
    alpha, offsets = model
    return rounded(offsets[g] + alpha*p/SCALE)


def folds(n, seed):
    if seed == 0:
        return [i*5//n for i in range(n)]
    result = []
    for _ in range(n):
        seed = (1664525*seed + 1013904223) & 0xffffffff
        result.append(seed*5//2**32)
    return result


def validate(rows):
    base = math.sqrt(sum(e*e for _, _, e in rows)/len(rows))
    deltas = []
    for seed in SEEDS:
        ids = folds(len(rows), seed)
        squared = 0
        for k in range(5):
            model = fit(row for row, f in zip(rows, ids) if f != k)
            squared += sum((e-correction(g,p,model))**2
                           for (g,p,e), f in zip(rows,ids) if f == k)
        rmse = math.sqrt(squared/len(rows))
        deltas.append(rmse-base)
        print(f"seed={seed}: base={base:.8f}, candidate={rmse:.8f}, delta={rmse-base:+.8f}")
    print("Mean delta:", sum(deltas)/len(deltas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("submission_joint_support.csv"))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    rows = []
    for r in read_rows(args.data_dir / "data.csv"):
        p = rounded(predict(r))
        rows.append((r["district_name"], p, int(r["price"])-p))
    if args.validate:
        validate(rows)
    model = fit(rows)
    assert all(abs(e-correction(g,p,model)) <= BOUND for g,p,e in rows)
    print("Coefficients:", model)
    predictions, ids = [], set()
    for r in read_rows(args.data_dir / "test.csv"):
        p = rounded(predict(r))
        price = p + correction(r["district_name"], p, model)
        idx = r["index"]
        if idx in ids or price <= 0 or not math.isfinite(price):
            raise ValueError(f"Invalid prediction: {idx}")
        ids.add(idx)
        predictions.append((idx,price))
    if not predictions:
        raise ValueError("Empty test data")
    with args.output.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("index","price"))
        w.writerows(predictions)
    print("Written:", len(ids), args.output)


if __name__ == "__main__":
    main()

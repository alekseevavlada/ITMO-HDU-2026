"""Bounded proportional price correction by district and extra-area count.
Run python refine_joint_price.py --validate. Standard library only.
"""
import argparse
import csv
import math
from pathlib import Path
from solve import predict, read_rows, DATA

BOUND = 250000
SCALE = 10_000_000
SCHEMES = [(s, 5) for s in (0, 393031, 481101, 661021, 853171, 938471, 165431, 289013, 85103, 712337, 55927)] + [(10201, 10), (80399, 10), (116999, 2), (781003, 2)]

def key(row):
    return row["district_name"], int(row["extra_area_count"])

def base(row):
    return math.floor(predict(row) + 0.5)

def fit(rows):
    bounds = {}
    for group, p, e in rows:
        lo, hi, a, b = bounds.get(group, (-math.inf, math.inf, -math.inf, math.inf))
        x = p / SCALE
        bounds[group] = (max(lo, e-BOUND), min(hi, e+BOUND),
                         max(a, (e-BOUND)/x), min(b, (e+BOUND)/x))
    assert all(lo <= hi and a <= b for lo, hi, a, b in bounds.values())
    return {g: ((lo+hi)/2, (a+b)/2) for g, (lo,hi,a,b) in bounds.items()}

def fold_ids(n, seed, k):
    if seed == 0:
        return [i*k//n for i in range(n)]
    result = []
    for _ in range(n):
        seed = (1664525*seed+1013904223) & 0xffffffff
        result.append(seed*k//2**32)
    return result

def validate(rows):
    for seed, k in SCHEMES:
        folds = fold_ids(len(rows), seed, k)
        sums = [0.0, 0.0, 0.0]
        for j in range(k):
            coeff = fit(row for row, f in zip(rows, folds) if f != j)
            for (g,p,e), f in zip(rows, folds):
                if f != j:
                    continue
                m, c = coeff.get(g, (0.0, 0.0))
                for i, d in enumerate((0, m, c*p/SCALE)):
                    sums[i] += (e-d)**2
        scores = [math.sqrt(s/len(rows)) for s in sums]
        print(seed, k, scores, "delta vs joint:", scores[2]-scores[1])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("submission_joint_price.csv"))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    rows = []
    for r in read_rows(args.data_dir / "data.csv"):
        p = base(r)
        rows.append((key(r), p, int(r["price"])-p))
    if args.validate:
        validate(rows)
    coeff = fit(rows)
    assert all(abs(e-math.floor(coeff[g][1]*p/SCALE+0.5)) <= BOUND for g,p,e in rows)
    ids = set()
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("index", "price"))
        for r in read_rows(args.data_dir / "test.csv"):
            p = base(r)
            d = math.floor(coeff.get(key(r), (0,0))[1]*p/SCALE+0.5)
            assert r["index"] not in ids and p+d > 0
            ids.add(r["index"])
            writer.writerow((r["index"], p+d))
    print("Written:", len(ids), args.output)

if __name__ == "__main__":
    main()

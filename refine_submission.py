"""District midrange correction. Place next to solve.py in ITMO-HDU-2026.
Run: python refine_submission.py --validate
Creates submission_refined.csv, leaving submission.csv untouched.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

from solve import predict

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'itmo-hdu-flat-price-prediction-2026-2027'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def rounded(x):
    return math.floor(x + 0.5)


def fit(records):
    bounds = {}
    for district, residual in records:
        lo, hi = bounds.get(district, (math.inf, -math.inf))
        bounds[district] = min(lo, residual), max(hi, residual)
    return {d: rounded((lo + hi) / 2) for d, (lo, hi) in bounds.items()}


def validate(records):
    mse_base, mse_new = [], []
    n = len(records)
    for k in range(5):
        lo, hi = k*n//5, (k+1)*n//5
        offsets = fit(records[:lo] + records[hi:])
        valid = records[lo:hi]
        a = fmean(e*e for d, e in valid)
        b = fmean((e-offsets[d])**2 for d, e in valid)
        mse_base.append(a)
        mse_new.append(b)
        print(f'Fold {k+1}: baseline={math.sqrt(a):.6f}, refined={math.sqrt(b):.6f}')
    print(f'Pooled RMSE: {math.sqrt(fmean(mse_base)):.6f} -> {math.sqrt(fmean(mse_new)):.6f}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DATA)
    p.add_argument('--output', type=Path, default=ROOT / 'submission_refined.csv')
    p.add_argument('--validate', action='store_true')
    args = p.parse_args()
    records = [(r['district_name'], int(r['price']) - rounded(predict(r)))
               for r in rows(args.data_dir / 'data.csv')]
    if args.validate:
        validate(records)
    offsets = fit(records)
    print('District offsets:', offsets)
    test = list(rows(args.data_dir / 'test.csv'))
    if len(test) != len({r['index'] for r in test}):
        raise ValueError('Duplicate test indices')
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['index', 'price'])
        for r in test:
            value = rounded(predict(r)) + offsets[r['district_name']]
            if value <= 0:
                raise ValueError('Invalid predicted price')
            writer.writerow([r['index'], value])
    print(f'Written {len(test)} predictions: {args.output}')


if __name__ == '__main__':
    main()

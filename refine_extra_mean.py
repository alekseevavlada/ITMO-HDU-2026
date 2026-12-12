"""Experimental candidate for Kaggle: mean residual by extra_area_count.

Run: python refine_extra_mean.py --validate
Output: submission_extra_mean.csv (original submissions are not overwritten).
Five contiguous 20k folds: base RMSE 144378.896576, district midrange
144378.741589, full extra-area-count mean 144377.735113.
The small gain is not statistically established; Kaggle score is unknown.
The underlying structural formula was previously fitted on all training data.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from solve import DATA, ROOT, predict, read_rows
from refine_submission import fit as fit_district


def rounded(value):
    return math.floor(value + 0.5)


def fit(records):
    sums = defaultdict(int)
    counts = defaultdict(int)
    for group, _, error in records:
        sums[group] += error
        counts[group] += 1
    return {group: rounded(total / counts[group])
            for group, total in sums.items()}


def validate(records):
    totals = [0, 0, 0]
    n = len(records)
    for k in range(5):
        lo, hi = k * n // 5, (k + 1) * n // 5
        train = records[:lo] + records[hi:]
        valid = records[lo:hi]
        offsets = fit(train)
        district = fit_district([(d, e) for _, d, e in train])
        errors = [0, 0, 0]
        for group, d, e in valid:
            errors[0] += e ** 2
            errors[1] += (e - district.get(d, 0)) ** 2
            errors[2] += (e - offsets.get(group, 0)) ** 2
        for j, value in enumerate(errors):
            totals[j] += value
        print(f'Fold {k + 1}: ' +
              ', '.join(f'{math.sqrt(v / len(valid)):.6f}' for v in errors))
    print('Pooled RMSE (base, district, extra mean): ' +
          ', '.join(f'{math.sqrt(v / n):.6f}' for v in totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'submission_extra_mean.csv')
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    records = [(int(r['extra_area_count']), r['district_name'],
                int(r['price']) - rounded(predict(r)))
               for r in read_rows(args.data_dir / 'data.csv')]
    if not records:
        raise ValueError('Empty training data')
    if args.validate:
        validate(records)
    offsets = fit(records)
    print('Offsets:', offsets)
    seen = set()
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['index', 'price'])
        for r in read_rows(args.data_dir / 'test.csv'):
            idx = r['index']
            if idx in seen:
                raise ValueError(f'Duplicate index: {idx}')
            seen.add(idx)
            value = rounded(predict(r)) + offsets.get(int(r['extra_area_count']), 0)
            if value <= 0:
                raise ValueError(f'Invalid price: {idx}')
            writer.writerow([idx, value])
    if not seen:
        raise ValueError('Empty test data')
    print(f'Written {len(seen)} predictions: {args.output}')


if __name__ == '__main__':
    main()

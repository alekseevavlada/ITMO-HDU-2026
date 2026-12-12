"""Bounded-noise correction by district and extra_area_count.

Generate: python refine_district_extra_midrange.py
Validate: python refine_district_extra_midrange.py --validate

Only published training labels and train/test features are used.
The structural formula in solve.py is fixed and was previously fitted to
all training data. CV evaluates the additional correction only.
Repeated splits reuse observations; they are not independent datasets.
Kaggle score is unknown. No leaderboard calibration is performed.
"""
import argparse
import csv
import math
from pathlib import Path

from solve import DATA, ROOT, DISTRICT, predict, read_rows

SEEDS = (0, 2411, 19037, 71371, 91271, 801141, 123891, 89123)
NOISE_BOUND = 250000
MASK = 0xffffffff


def rounded(x):
    return math.floor(x + 0.5)


def hash32(index, seed):
    x = (index ^ seed) & MASK
    x = ((x ^ (x >> 16)) * 0x45d9f3b) & MASK
    x = ((x ^ (x >> 16)) * 0x45d9f3b) & MASK
    return (x ^ (x >> 16)) & MASK


def group(row):
    return row['district_name'], int(row['extra_area_count'])


def fit(records, key):
    bounds = {}
    for row, e in records:
        g = key(row)
        lo, hi = bounds.get(g, (math.inf, -math.inf))
        bounds[g] = min(lo, e), max(hi, e)
    return bounds


def midrange(bounds, key):
    lo, hi = bounds.get(key, (0, 0))
    return (lo + hi) / 2


def prior_midrange(bounds, key, cap):
    if key not in bounds:
        return 0
    lo, hi = bounds[key]
    left = max(-cap, hi - NOISE_BOUND)
    right = min(cap, lo + NOISE_BOUND)
    if left > right:
        raise ValueError('Incompatible noise bound and prior')
    return (left + right) / 2


def validate(records):
    names = ('base', 'district', 'district_extra', 'shrink_0.5',
             'prior_200', 'rate_extra', 'area', 'extra_area_mean')
    results = {name: [] for name in names}
    wins = dict.fromkeys(names, 0)
    n = len(records)
    for seed in SEEDS:
        folds = ([min(4, i * 5 // n) for i in range(n)] if seed == 0
                 else [hash32(int(r['index']), seed) % 5
                       for r, _ in records])
        totals = dict.fromkeys(names, 0)
        for fold in range(5):
            train = [r for i, r in enumerate(records) if folds[i] != fold]
            valid = [r for i, r in enumerate(records) if folds[i] == fold]
            district = fit(train, lambda r: r['district_name'])
            joint = fit(train, group)
            rate = fit(train, lambda r: (DISTRICT[r['district_name']],
                                        int(r['extra_area_count'])))
            area = fit(train, lambda r: math.floor(float(r['total_area']) / 20))
            sums, counts = {}, {}
            for row, e in train:
                g = int(row['extra_area_count'])
                sums[g] = sums.get(g, 0) + e
                counts[g] = counts.get(g, 0) + 1
            block = dict.fromkeys(names, 0)
            for r, e in valid:
                g = group(r)
                m = midrange(joint, g)
                offsets = (0, midrange(district, r['district_name']),
                           m, m / 2, prior_midrange(joint, g, 200),
                           midrange(rate, (DISTRICT[r['district_name']], g[1])),
                           midrange(area, math.floor(float(r['total_area']) / 20)),
                           sums.get(g[1], 0) / counts.get(g[1], 1))
                for name, correction in zip(names, offsets):
                    block[name] += (e - rounded(correction)) ** 2
            for name in names:
                totals[name] += block[name]
                wins[name] += block[name] < block['base']
        base = math.sqrt(totals['base'] / n)
        print(f'Seed {seed}: baseline RMSE {base:.6f}')
        for name in names:
            rmse = math.sqrt(totals[name] / n)
            results[name].append(rmse - base)
            print(f'  {name:18s} {rmse:.6f} delta={rmse-base:+.6f}')
    print('Repeated CV summary (negative delta is better):')
    for name in names:
        d = results[name]
        print(f'{name:18s} mean_delta={sum(d)/len(d):+.6f} '
              f'worst_delta={max(d):+.6f} wins={wins[name]}/{len(SEEDS)*5}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'submission_district_extra_midrange.csv')
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    records = [(r, int(r['price']) - rounded(predict(r)))
               for r in read_rows(args.data_dir / 'data.csv')]
    if not records or any(abs(e) > NOISE_BOUND for _, e in records):
        raise ValueError('Empty training data or incompatible noise bound')
    if args.validate:
        validate(records)
    bounds = fit(records, group)
    offsets = {g: rounded(midrange(bounds, g)) for g in bounds}
    print('Group corrections:', offsets)
    seen = set()
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['index', 'price'])
        for r in read_rows(args.data_dir / 'test.csv'):
            idx = r['index']
            if idx in seen:
                raise ValueError(f'Duplicate index: {idx}')
            seen.add(idx)
            value = rounded(predict(r)) + offsets[group(r)]
            if value <= 0:
                raise ValueError(f'Invalid prediction: {idx}')
            writer.writerow([idx, value])
    if not seen:
        raise ValueError('Empty test data')
    print(f'Written {len(seen)} predictions: {args.output}')


if __name__ == '__main__':
    main()

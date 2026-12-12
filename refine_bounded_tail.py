"""Bounded tail correction; uses released training labels and features only.
Run python refine_bounded_tail.py --validate. Kaggle score unknown.
The structural base model was previously fitted on all training data.
"""
import argparse
import csv
import math
from pathlib import Path
from solve import DATA, ROOT, predict, read_rows

BOUND = 250000
TAIL = 20000
CAP = 200

def rounded(x):
    return math.floor(x + 0.5)

def clip(x, lo, hi):
    return min(hi, max(lo, x))

def key(r):
    return r['district_name'], int(r['extra_area_count'])

def tailkey(r):
    return int(r['extra_area_count']), math.floor(float(r['extra_area']) / 2)

def fit(records):
    groups, tails = {}, {}
    for r, e in records:
        g, h = key(r), tailkey(r)
        lo, hi = groups.get(g, (math.inf, -math.inf))
        groups[g] = min(lo, e), max(hi, e)
        signed, count = tails.get(h, (0, 0))
        if abs(e) > BOUND - TAIL:
            signed += 1 if e > 0 else -1
            count += 1
        tails[h] = signed, count
    return groups, tails

def offsets(r, model):
    groups, tails = model
    g, h = key(r), tailkey(r)
    if g not in groups:
        return 0, 0
    low, high = groups[g]
    L, U = high - BOUND, low + BOUND
    if L > U:
        raise ValueError('Incompatible residual bounds')
    joint = rounded((low + high) / 2)
    m = (max(-500, L) + min(500, U)) / 2
    signed, count = tails.get(h, (0, 0))
    d = clip(TAIL * signed / count, -CAP, CAP) if count else 0
    return joint, rounded(clip(m + d, L, U))

def hash32(index, seed):
    x = (index ^ seed) & 0xffffffff
    x = ((x ^ (x >> 16)) * 0x45d9f3b) & 0xffffffff
    x = ((x ^ (x >> 16)) * 0x45d9f3b) & 0xffffffff
    return (x ^ (x >> 16)) & 0xffffffff

def validate(records):
    n = len(records)
    plans = [(s, 5) for s in (0, 551921, 391417, 885733, 71382, 412839, 195831, 298537)]
    plans += [(s, 10) for s in (0, 21981, 791103, 114731, 71431)]
    plans += [(s, 2) for s in (0, 55181, 191931)]
    for seed, k in plans:
        folds = [hash32(int(r['index']), seed) % k if seed else min(k - 1, i*k//n)
                 for i, (r, _) in enumerate(records)]
        total = [0, 0, 0]
        wins = [0, 0]
        for f in range(k):
            model = fit((r, e) for i, (r, e) in enumerate(records) if folds[i] != f)
            s = [0, 0, 0]
            for i, (r, e) in enumerate(records):
                if folds[i] != f:
                    continue
                j, c = offsets(r, model)
                s[0] += e*e
                s[1] += (e-j)**2
                s[2] += (e-c)**2
            wins[0] += s[2] < s[0]
            wins[1] += s[2] < s[1]
            total = [a+b for a,b in zip(total,s)]
        base, joint, bounded = (math.sqrt(v/n) for v in total)
        print(f'seed={seed:7d} k={k:2d} base={base:.6f} '
              f'joint={joint-base:+.6f} bounded={bounded-base:+.6f} '
              f'vs_joint={bounded-joint:+.6f} wins={wins}')

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=DATA)
    ap.add_argument('--output', type=Path, default=ROOT/'submission_bounded_tail.csv')
    ap.add_argument('--validate', action='store_true')
    args = ap.parse_args()
    records = [(r, int(r['price'])-rounded(predict(r))) for r in read_rows(args.data_dir/'data.csv')]
    if not records or any(abs(e)>BOUND for _,e in records):
        raise ValueError('Invalid training residuals')
    if args.validate:
        validate(records)
    model = fit(records)
    if any(abs(e-offsets(r,model)[1])>BOUND for r,e in records):
        raise ValueError('Bound violated')
    seen = set()
    with args.output.open('w', encoding='utf-8', newline='') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow(('index','price'))
        for r in read_rows(args.data_dir/'test.csv'):
            idx = r['index']
            price = rounded(predict(r)) + offsets(r,model)[1]
            if idx in seen or price <= 0:
                raise ValueError(f'Invalid test row: {idx}')
            seen.add(idx)
            w.writerow((idx,price))
    if not seen:
        raise ValueError('Empty test')
    print(f'Written {len(seen)} predictions to {args.output}')

if __name__ == '__main__':
    main()

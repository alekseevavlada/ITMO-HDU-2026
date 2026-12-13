# Joint Support reconstruction, 2026-12-13

Original generator and coefficients were not recoverable. This is a new reproducible implementation of the recovered formula: p = round(structural base), e = price - p, x = p/18000000, prediction = p + floor(b_district + alpha*x + 0.5). Joint constraints e-250000 <= b_district + alpha*x <= e+250000. Select midpoint of feasible alpha interval by bisection and midpoint of feasible district offsets at that alpha. No tuning to leaderboard, no test labels used.

Actual validation computed in JavaScript using the repository's 100000 train rows; Python generator mirrors the method and was not separately executed. Four 5-fold pooled RMSE comparisons with the uncorrected structural baseline (not with the best Kaggle submission):

| Seed | Base RMSE | Candidate RMSE | Delta |
|---|---:|---:|---:|
| 0 (sequential) | 144378.89657564 | 144378.77902691 | -0.11754873 |
| 193 | 144378.89657564 | 144378.81189720 | -0.08467844 |
| 913 | 144378.89657564 | 144378.81063729 | -0.08593835 |
| 2213 | 144378.89657564 | 144378.88824371 | -0.00833193 |

Mean delta -0.07412436, 4/4 wins, repeated folds not independent; statistical significance not established. Earlier reported candidate delta -0.12172 is NOT reproduced. No official Kaggle score verified; do not assume improvement over 143824.75908949. Full-train feasible slope range [-89.3878728195,39.2900434683]; alpha=-25.0489146756; zero violations after rounding. Test CSV generated from fitted coefficients, 100000 unique positive integer predictions, correction range [-98,33]. Prior submission files not overwritten.

Run: python generate_joint_support.py --validate

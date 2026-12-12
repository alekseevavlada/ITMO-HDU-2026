# Bounded tail correction: experiments 2026-12-12

Target public RMSE 143824.55, not verified on Kaggle. Latest reported best 143824.75908949; extra mean 143831.92598417. No test labels, solution examples, external labels, or leaderboard fitting used.

100,000 training rows, base rounded RMSE 144378.896576. Initial screening 29 group definitions x 14 correction rules x 4 five-fold schemes; then 22 combined rules x 8 five-fold schemes, with additional 10-fold and 2-fold sensitivity checks. All correction fits excluded the validation fold. The base formula was previously selected on all training rows. Repeated splits reuse labels; model selection bias remains.

| Method | mean delta RMSE (8 x 5 folds) | worst scheme delta | fold wins vs base | training bound violations (full fit) |
|---|---:|---:|---:|---:|
| district_extra midrange | -0.637549 | -0.092034 | 34/40 | 0 |
| midrange plus 3 tail corrections | -1.275870 | -0.680058 | 33/40 | 31 |
| midrange plus area tail | -1.167833 | -0.726937 | 33/40 | 33 |
| bounded tail (selected) | -1.051483 | -0.598697 | 37/40 | 0 |

Selected bounded tail beat district_extra in 27/40 folds. Approximate paired 95% interval for delta vs district_extra on sequential 5-fold [-1.4631, +0.1547], not adjusted for selection or fold dependence.

## Additional sensitivity checks (delta vs base)

| seed | k | district_extra | bounded tail |
|---:|---:|---:|---:|
| 0 | 10 | -0.634945 | -1.247235 |
| 21981 | 10 | -0.420126 | -1.283132 |
| 791103 | 10 | -0.553952 | -1.089489 |
| 114731 | 10 | -0.448721 | -1.064152 |
| 71431 | 10 | -0.400219 | -1.086454 |
| 0 | 2 | -0.473859 | -0.690892 |
| 55181 | 2 | -1.320403 | -2.123620 |
| 191931 | 2 | -0.086873 | -1.166793 |

Bounded tail beats prior joint model in all eight additional pooled comparisons. This is evidence of local stability, not independent confirmation.

## Chosen formula

For group g=(district, extra count), L=max(residual)-250000, U=min(residual)+250000, m=(max(-500,L)+min(500,U))/2.
For h=(extra count, floor(extra_area/2)), d=clip(20000*(N_positive-N_negative)/(N_positive+N_negative),-200,200) with tails beyond +/-230000; zero if no observations in tails. Prediction = round(base)+round(clip(m+d,L,U)). Rounding is floor(x+0.5).
Full fit preserves training bound, unlike more aggressive variants. Tail correction is heuristic, not evidence of nonzero conditional mean.
Test CSV: 100000 unique positive integer predictions, RMS correction vs base 151.075173, max absolute 393; 95052 predictions differ from previous joint model, RMS difference 109.508587.
Generation: python refine_bounded_tail.py --validate
Numerical experiments and CSV generated in JavaScript; Python code mirrors the method and was not independently executed in this environment. Old submissions unchanged. Official score and crossing 143824.55 unknown.

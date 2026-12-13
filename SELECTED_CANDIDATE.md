# Selected candidate for Kaggle

Selected: Joint Price (bounded proportional correction, district × extra-area count).

Upload `submission_selected.csv`. It is byte-for-byte identical to `submission_joint_price.csv`, not a new prediction. Generator: `refine_joint_price.py`. Evidence: `ANALYSIS_JOINT_PRICE_2026-12-13.md`.

Mean pooled CV delta vs structural baseline: -0.734598 (stage 1), -0.791954 (stage 2). Wins vs additive joint correction: 16/16 pooled comparisons (15 distinct schemes). Approximate paired interval vs joint includes zero: [-0.498734, +0.184739]. No statistically conclusive improvement or official Kaggle score established. Best user-reported Kaggle score: 143824.75908949. Prior submissions unchanged. Joint Support generator was unavailable; it was not reconstructed or published.

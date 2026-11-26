# Ablation (Paired CV) — Feature Set Comparison

- Reference: `calendar_route` | seed: 42 | sample: 1,000,000 | val_sample: 500,000 | n_estimators: 800 | class_weight: balanced
- Noise floor: ±0.002 (differences below this threshold are treated as noise)

## Comparison Table

| feature_set      |   macro_f1_mean |   macro_f1_std |   delta_vs_reference | delta_per_fold          |   recall_severe_mean |   log_loss_mean | verdict      |
|:-----------------|----------------:|---------------:|---------------------:|:------------------------|---------------------:|----------------:|:-------------|
| calendar_route   |        0.394268 |      0.012893  |          0           | +0.0000 +0.0000 +0.0000 |             0.317609 |        0.929798 | reference    |
| baseline         |        0.385753 |      0.0166909 |         -0.00851505  | -0.0149 -0.0051 -0.0056 |             0.402322 |        0.97943  | DROP         |
| calendar         |        0.392663 |      0.012716  |         -0.00160546  | -0.0011 -0.0021 -0.0016 |             0.323873 |        0.937333 | inconclusive |
| geometry         |        0.386529 |      0.0163974 |         -0.00773937  | -0.0135 -0.0050 -0.0048 |             0.40513  |        0.978189 | DROP         |
| plus_route       |        0.394728 |      0.0130395 |          0.000459201 | -0.0002 +0.0014 +0.0002 |             0.31826  |        0.92742  | inconclusive |
| final_no_arrival |        0.39426  |      0.0136121 |         -8.303e-06   | -0.0009 +0.0001 +0.0008 |             0.324261 |        0.931814 | inconclusive |

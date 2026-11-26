# Ablation (Paired CV) — Feature Set Comparison

- Reference: `final` | seed: 42 | sample: 1,000,000 | val_sample: 500,000 | n_estimators: 800 | class_weight: balanced
- Noise floor: ±0.002 (differences below this threshold are treated as noise)

## Comparison Table

| feature_set      |   macro_f1_mean |   macro_f1_std |   delta_vs_reference | delta_per_fold          |   recall_severe_mean |   log_loss_mean | verdict      |
|:-----------------|----------------:|---------------:|---------------------:|:------------------------|---------------------:|----------------:|:-------------|
| final            |        0.394268 |      0.012893  |            0         | +0.0000 +0.0000 +0.0000 |             0.317609 |        0.929798 | reference    |
| final_no_arrival |        0.39426  |      0.0136121 |           -8.303e-06 | -0.0009 +0.0001 +0.0008 |             0.324261 |        0.931814 | inconclusive |

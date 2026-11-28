# CV (expanding window) — feature set 'final'

- MLflow run: `fecfbda858e345dd828540e40005a8e3`

## Metric summary

- **macro_f1**: mean 0.4054 ± 0.0136 (worst 0.3871)
- **recall_severe_delay**: mean 0.1859 ± 0.0413 (worst 0.1275)
- **balanced_accuracy**: mean 0.4121 ± 0.0182 (worst 0.3865)
- **quadratic_kappa**: mean 0.1707 ± 0.0357 (worst 0.1227)
- **log_loss**: mean 0.8152 ± 0.0185 (worst 0.8412)
- **precision_severe_delay**: mean 0.1563 ± 0.0220 (worst 0.1335)
- **roc_auc**: mean 0.6274 ± 0.0256 (worst 0.5918)

## Folds

| fold | train rows | val rows | macro-F1 | severe recall | log-loss |
| --- | --- | --- | --- | --- | --- |
| winter | 1,000,000 | 500,000 | 0.3871 | 0.1275 | 0.8000 |
| spring | 1,000,000 | 500,000 | 0.4090 | 0.2118 | 0.8412 |
| summer | 1,000,000 | 500,000 | 0.4200 | 0.2183 | 0.8043 |

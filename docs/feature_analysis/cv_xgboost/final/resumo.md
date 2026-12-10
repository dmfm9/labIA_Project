# CV (expanding window) — feature set 'final'

- MLflow run: `cab32ffb038d4383aa9715ffb634e81a`

## Metric summary

- **macro_f1**: mean 0.3963 ± 0.0120 (worst 0.3819)
- **recall_severe_delay**: mean 0.2708 ± 0.0520 (worst 0.1982)
- **balanced_accuracy**: mean 0.4216 ± 0.0189 (worst 0.3953)
- **quadratic_kappa**: mean 0.1608 ± 0.0334 (worst 0.1183)
- **log_loss**: mean 0.8967 ± 0.0205 (worst 0.9257)
- **precision_severe_delay**: mean 0.1405 ± 0.0203 (worst 0.1188)
- **roc_auc**: mean 0.6237 ± 0.0242 (worst 0.5903)

## Folds

| fold | train rows | val rows | macro-F1 | severe recall | log-loss |
| --- | --- | --- | --- | --- | --- |
| winter | 1,000,000 | 500,000 | 0.3819 | 0.1982 | 0.8811 |
| spring | 1,000,000 | 500,000 | 0.3955 | 0.2963 | 0.9257 |
| summer | 1,000,000 | 500,000 | 0.4113 | 0.3178 | 0.8834 |

# CV (expanding window) — feature set 'final'

- MLflow run: `54319e8f7b0247579febef882951cf11`

## Metric summary

- **macro_f1**: mean 0.4048 ± 0.0134 (worst 0.3873)
- **recall_severe_delay**: mean 0.2253 ± 0.0485 (worst 0.1568)
- **balanced_accuracy**: mean 0.4190 ± 0.0199 (worst 0.3909)
- **quadratic_kappa**: mean 0.1706 ± 0.0358 (worst 0.1232)
- **log_loss**: mean 0.8471 ± 0.0206 (worst 0.8761)
- **precision_severe_delay**: mean 0.1506 ± 0.0212 (worst 0.1276)
- **roc_auc**: mean 0.6276 ± 0.0261 (worst 0.5913)

## Folds

| fold | train rows | val rows | macro-F1 | severe recall | log-loss |
| --- | --- | --- | --- | --- | --- |
| winter | 1,000,000 | 500,000 | 0.3873 | 0.1568 | 0.8301 |
| spring | 1,000,000 | 500,000 | 0.4074 | 0.2557 | 0.8761 |
| summer | 1,000,000 | 500,000 | 0.4198 | 0.2634 | 0.8350 |

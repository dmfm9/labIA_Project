# CV (expanding window) — feature set 'baseline'

- MLflow run: `47277b77e6624bc488afc5da22eea1e9`

## Metric summary

- **macro_f1**: mean 0.3443 ± 0.0647 (worst 0.2648)
- **recall_severe_delay**: mean 0.3444 ± 0.0786 (worst 0.2333)
- **balanced_accuracy**: mean 0.3485 ± 0.0660 (worst 0.2667)
- **quadratic_kappa**: mean 0.0409 ± 0.1127 (worst -0.0976)
- **log_loss**: mean 1.0947 ± 0.0146 (worst 1.1050)
- **precision_severe_delay**: mean 0.3794 ± 0.0714 (worst 0.2800)
- **roc_auc**: mean 0.5014 ± 0.0677 (worst 0.4409)

## Folds

| fold | train rows | val rows | macro-F1 | severe recall | log-loss |
| --- | --- | --- | --- | --- | --- |
| winter | 365 | 90 | 0.2648 | 0.2333 | 1.1050 |
| spring | 455 | 91 | 0.3449 | 0.4000 | 1.1050 |
| summer | 546 | 89 | 0.4232 | 0.4000 | 1.0740 |

# Ablation (CV) - Feature Set Comparison

- Experience: `flight-delay-cv` | reference: `baseline`
- Profile: `seed=42` | `sample=1,000,000` | `val_sample=500,000` | `n_estimators=800` | `class_weight=balanced` | `early_stopping=30`
- Folds (ordem): `winter` (2023-01..03), `spring` (2023-04..06), `summer` (2023-07..09)
- Noise floor: `±0.002`

## Comparative table - Default parameters

| feature_set | macro_f1_mean | macro_f1_std | delta_vs_reference | delta_per_fold | recall_severe_mean | log_loss_mean | verdict |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| baseline | 0.3858 | 0.0167 | 0.0000 | +0.0000 +0.0000 +0.0000 | 0.4023 | 0.9795 | reference |
| final | 0.3943 | 0.0129 | +0.0085 | +0.0149 +0.0051 +0.0055 | 0.3176 | 0.9298 | KEEP |

## Comparative Table - Fine-tuned Parameters(`old_params` vs `trial18_params`)

| feature_set | macro_f1_mean | macro_f1_std | delta_vs_reference | delta_per_fold | recall_severe_mean | log_loss_mean | verdict |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| baseline (old_params) | 0.3906 | 0.0149 | 0.0000 | +0.0000 +0.0000 +0.0000 | 0.2848 | 0.9101 | reference |
| final (old_params) | 0.4005 | 0.0125 | +0.0099 | +0.0132 +0.0091 +0.0074 | 0.2308 | 0.8622 | KEEP |
| final (trial18_params) | 0.4003 | 0.0129 | +0.0097 | +0.0133 +0.0073 +0.0085 | 0.2407 | 0.8648 | KEEP |
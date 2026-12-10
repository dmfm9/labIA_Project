
# Feature analysis — Results (docs/feature_analysis)

Complete documentation of the feature selection study. All experiments share the **aligned configuration** described below; the exact metadata for each execution is available in the `meta.json` / `settings.json` file in each subfolder.

## Aligned Configuration (Valid for All LightGBM Experiments)

| Parameter | Value | Notes |
| --- | --- | --- |
| seed | 42 | Same across A, B, C, D, cv and ablation |
| Training sample | 1,000,000 | Default for all scripts |
| class_weight | balanced | |
| LightGBM hyperparameters | `base_params("balanced", 800)` | Identical to `cv.py` / `ablation.py` |
| early stopping | 30 rounds on validation | Same convention as `cv.py`; optimistic but consistent across all candidates |
| test split | **Never read** | Study invariant |

Legitimate differences (documented, not configuration misalignments):

- **Step A** is descriptive (rates by feature range), with no model involved.
- **Step B** deliberately uses Logistic Regression (reference baseline); only the data configuration is aligned (sample/seed).
- **cv/ablation** evaluate using temporal windows (folds), so the validation rows necessarily differ from those in the single-split evaluation used by C/D.
- **C/D** use `build_features` (first-generation feature engineering); the final confirmation uses `FeatureEngineer` in `cv.py` / `ablation.py`.

## Folder Structure

| Folder | Contents | Source |
| --- | --- | --- |
| `correlation/` | Pearson correlation matrix for numeric engineered features | `feature_analysis/correlation_matrix.py` |
| `step_a/` | Rates by feature range, association ranking, drift | `feature_analysis/feature_rate.py` |
| `step_b/` | Logistic baseline (`metrics.json`, `meta.json`) | `feature_analysis/baseline_logistic.py` |
| `step_c/` | Group-based ablation, single split | `feature_analysis/feature_ablation.py` |
| `step_d/` | Candidate new features, single split | `feature_analysis/evaluate_candidates.py` |
| `cv/<feature_set>/` | `cv_report.json` + `summary.md` | `feature_analysis/cv.py` (or exported from MLflow) |
| `ablation/` | `ablation_summary.csv` + `ablation_report.md` + `cv_reports/` | `feature_analysis/ablation.py` (or exported from MLflow) |

## Reproducing the analysis

```bash
python feature_analysis/correlation_matrix.py  # Pearson correlation matrix
python feature_analysis/feature_rate.py            # A
python feature_analysis/baseline_logistic.py       # B
python feature_analysis/feature_ablation.py        # C
python feature_analysis/evaluate_candidates.py     # D
python feature_analysis/cv.py --feature-set final  # CV (saves here + MLflow)
python feature_analysis/ablation.py                # Paired comparison
python feature_analysis/export_mlflow_reports.py   # Exports previous MLflow runs here
```

## Established Conclusions (Summary)

- Retained: `route`, `calendar`, `arrival`.
- Discarded: `geometry`, `traffic`, `delay_rate` (see `ablation/`).
- The `arrival` group (`arrival_minutes`, `arrival_sin`, `arrival_cos`) had a neutral impact at Step C (Δ = +0.0007) and was confirmed via paired ablation in Time-Split CV (`final` vs. `final_no_arrival`, Δ = -0.00001; verdict: `inconclusive` given the noise of ±0.002), and was therefore retained in the final set of 18 features.
- Partial blocks (`baseline` and `calendar`): Evaluated against `calendar_route` in `ablation_sets/`, `baseline` suffers severe degradation (`DROP`, Δ = -0.0085) and `calendar` loses performance across all three seasons (Δ = -0.0016, `inconclusive`, worsening log-loss from 0.9298 to 0.9373), confirming the usefulness of combining `calendar` and `route`.
- To be confirmed with seeds 7 and 123: conclusions within the noise floor (±0.002 macro-F1).

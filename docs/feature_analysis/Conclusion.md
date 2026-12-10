# Feature analysis — Results (docs/feature_analysis)

Complete documentation of the feature selection study and cross-validated model comparison. All experiments share the **aligned configuration** described below; the exact metadata for each execution is available in the `meta.json` / `settings.json` file in each subfolder.

## Aligned Configuration (Valid for All CV & Ablation Experiments)

| Parameter | Value | Notes |
| --- | --- | --- |
| seed | 42 | Same across A, B, C, D, CV, and ablation (`seed=7` used for Optuna search and secondary verification) |
| Training sample | 1,000,000 | Default per fold (`val_sample = 500,000`) |
| class_weight | balanced | `class_weight="balanced"` in LightGBM; balanced sample weights in XGBoost |
| Base hyperparameters | `base_params(..., 800)` | Default baseline; tuned candidates evaluated via `--params-file config/*_best_params.json` |
| early stopping | 30 rounds on validation | Same convention across `cv.py` and `ablation.py`; optimistic but consistent across all candidates |
| test split | **Never read** | Study invariant |

Legitimate differences (documented, not configuration misalignments):

- **Step A** is descriptive (rates by feature range), with no model involved.
- **Step B** deliberately uses Logistic Regression (reference baseline); only the data configuration is aligned (sample/seed).
- **cv/ablation** evaluate using temporal windows (`winter`, `spring`, `summer`), so the validation rows necessarily differ from those in the single-split evaluation used by C/D.
- **C/D** use `build_features` (first-generation feature engineering); final confirmation and model tuning use `FeatureEngineer` in `cv.py` / `ablation.py`.

## Folder Structure

| Folder / File | Contents | Source |
| --- | --- | --- |
| `correlation/` | Pearson correlation matrix for numeric engineered features | `feature_analysis/correlation_matrix.py` |
| `step_a/` | Rates by feature range, association ranking, drift | `feature_analysis/feature_rate.py` |
| `step_b/` | Logistic baseline (`metrics.json`, `meta.json`) | `feature_analysis/baseline_logistic.py` |
| `step_c/` | Group-based ablation, single split | `feature_analysis/feature_ablation.py` |
| `step_d/` | Candidate new features, single split | `feature_analysis/evaluate_candidates.py` |
| `cv/<feature_set>/` | LightGBM `cv_report.json` + `summary.md` | `feature_analysis/cv.py` (or exported from MLflow) |
| `cv_xgboost*/` | XGBoost `cv_report.json` + `summary.md` (default, old params, tuned) | `feature_analysis/cv.py --model xgboost` |
| `xgboost_trials.csv` | Optuna 20-trial CV tuning history for XGBoost (`seed=7`) | `src/tune_xgboost.py` |
| `ablation/` | `ablation_summary.csv` + `ablation_report.md` + `cv_reports/` | `feature_analysis/ablation.py` (or exported from MLflow) |

## Reproducing the analysis

```bash
python feature_analysis/correlation_matrix.py  # Pearson correlation matrix
python feature_analysis/feature_rate.py            # A
python feature_analysis/baseline_logistic.py       # B
python feature_analysis/feature_ablation.py        # C
python feature_analysis/evaluate_candidates.py     # D
python feature_analysis/cv.py --feature-set final  # LightGBM CV (saves here + MLflow)
python feature_analysis/cv.py --model xgboost --feature-set final --params-file config/xgboost_best_params.json
python feature_analysis/ablation.py                # Paired comparison
python feature_analysis/export_mlflow_reports.py   # Exports previous MLflow runs here
```

## Established Conclusions (Summary)

- Retained: `route`, `calendar`, `arrival`.
- Discarded: `geometry`, `traffic`, `delay_rate` (see `ablation/`).
- The `arrival` group (`arrival_minutes`, `arrival_sin`, `arrival_cos`) had a neutral impact at Step C (Δ = +0.0007) and was confirmed via paired ablation in Time-Split CV (`final` vs. `final_no_arrival`, Δ = -0.00001; verdict: `inconclusive` given the noise of ±0.002), and was therefore retained in the final set of 18 features.
- Partial blocks (`baseline` and `calendar`): Evaluated against `calendar_route` in `ablation_sets/`, `baseline` suffers severe degradation (`DROP`, Δ = -0.0085) and `calendar` loses performance across all three seasons (Δ = -0.0016, `inconclusive`, worsening log-loss from 0.9298 to 0.9373), confirming the usefulness of combining `calendar` and `route`.
- To be confirmed with seeds 7 and 123: conclusions within the noise floor (±0.002 macro-F1).

## Model Comparison & CV Tuning (`final` = 18 features, `seed=42`)

- **Random Forest excluded:** Discarded before CV due to high memory footprint and latency relative to VM constraints (4 GB RAM, 300 MB promotion gate).
- **Aligned Optuna tuning:** Both LightGBM and XGBoost were tuned over 20 trials (`1M` train / `500k` val, `seed=7`) on Time-Split CV `macro-F1`, then evaluated on `seed=42`:

| Model & Configuration | Macro-F1 (Mean ± Std) | Worst Fold (Winter) | Severe Recall | Log-Loss |
| --- | :---: | :---: | :---: | :---: |
| LightGBM (`baseline`, default) | `0.3858 ± 0.0167` | `0.3646` | `0.4023` | `0.9795` |
| LightGBM (`final`, default) | `0.3943 ± 0.0129` | `0.3795` | `0.3176` | `0.9298` |
| LightGBM (`final`, Trial 18 — `lightgbm_best_params.json`) | `0.4003 ± 0.0129` | `0.3849` | `0.2407` | `0.8648` |
| XGBoost (`final`, default) | `0.3963 ± 0.0120` | `0.3819` | `0.2708` | `0.8967` |
| XGBoost (`final`, pre-feature `old_params`) | `0.4054 ± 0.0136` | `0.3871` | `0.1859` | `0.8152` |
| **XGBoost (`final`, Trial 17 — `xgboost_best_params.json`)** | **`0.4048 ± 0.0134`** | **`0.3873`** | **`0.2253`** | **`0.8471`** |

LightGBM Trial 18 selection: Ties old_params on macro-F1 within noise (0.4003 vs. 0.4005), achieves the best winter fold (0.3849), recovers +0.0099 in recall_severe_delay (0.2407 vs. 0.2308), generalizes identically across seed=7 (0.4008) and seed=42 (0.4003), and uses lighter trees (num_leaves=174) than Trial 19 (num_leaves=252).

- **Takeaways:**
  - `final` (18 features) adds `+0.0085` to `+0.0099` `macro-F1` over `baseline` independently of tuning and reduces seasonal variance.
  - **LightGBM Trial 18** matches `old_params` (`0.4003` vs. `0.4005`) while improving winter (`0.3849`) and `recall_severe_delay` (`0.2407`).
  - **XGBoost Trial 17** matches `old_params` within noise (`0.4048` vs. `0.4054`), improves winter (`0.3873`), recovers `+0.0394` in `recall_severe_delay` (`0.2253` vs. `0.1859`) with shallower trees (`max_depth=11`), and outperforms tuned LightGBM across all seasons (`+0.0045` mean `macro-F1`).
  - **Production notes:** CV caps trees at `800` (use `--n-estimators 1200–2000` for `--sample 0` full training); promoting a tuned model over a default baseline requires `RESET_REFERENCE=true` due to the precision/recall trade-off on `severe_delay`.

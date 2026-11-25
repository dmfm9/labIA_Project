
"""Step C of the feature study: Ablation Study with LightGBM (read-only, local execution).

Reads the prepared Parquet files, reuses build_features,
and writes the results to docs/feature_analysis/feature_ablation/. The test set is never read.

Profile aligned with cv.py/ablation.py: same hyperparameters (base_params + n_estimators
+ early stopping), same training sample, and same seed — see meta.json.

    python feature_analysis/feature_ablation.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet_lib
import lightgbm as lgb
from sklearn.metrics import f1_score

# Allows the script to run without installing the project
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.features import build_features  # noqa: E402
from data.schema import FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402
from train_lightgbm import base_params  # noqa: E402  (same hyperparameters as cv.py)

# Definition of feature groups for the ablation study
FEATURE_GROUPS = {
    "airline": ["Reporting_Airline"],
    "origin": ["Origin"],
    "dest": ["Dest"],
    "departure": ["departure_minutes", "departure_sin", "departure_cos"],
    "arrival": ["arrival_minutes", "arrival_sin", "arrival_cos"],
    "distance_duration": ["CRSElapsedTime", "Distance"],
    "month": ["month"],
    "day_of_week": ["day_of_week"]
}

def load_split(path: Path, sample: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Loads the processed split using the efficient row-group method."""
    columns = [*FEATURE_COLUMNS, TARGET_COLUMN]
    parquet = parquet_lib.ParquetFile(path)
    total = parquet.metadata.num_rows
    fraction = 1.0 if not sample or sample >= total else sample / total

    parts = []
    for i in range(parquet.num_row_groups):
        part = parquet.read_row_group(i, columns=columns).to_pandas()
        if fraction < 1:
            part = part.sample(frac=fraction, random_state=seed + i)
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)

    X = build_features(raw.loc[:, list(FEATURE_COLUMNS)]).reset_index(drop=True)
    y = raw[TARGET_COLUMN].astype(str)
    return X, y

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ensures categorical columns are natively handled as 'category' by LightGBM."""
    df = df.copy()
    categorical_cols = ["Reporting_Airline", "Origin", "Dest", "month", "day_of_week"]
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df

def train_and_evaluate(X_train, y_train, X_val, y_val, features_subset, params):
    """Trains LightGBM using the aligned configuration and returns the validation macro-F1.

    Early stopping is performed on the validation set itself: slightly optimistic, but
    identical for all candidates (following the same convention as cv.py).
    """
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train[features_subset], y_train,
        eval_set=[(X_val[features_subset], y_val)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    preds = model.predict(X_val[features_subset])
    return float(f1_score(y_val, preds, average='macro'))

def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--sample", type=int, default=1_000_000, help="Number of training rows to sample. Default aligned with cv.py (--sample).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=800, help="Default aligned with cv.py/ablation.py.")
    parser.add_argument("--params-file", type=Path, help="LightGBM parameter JSON file (same as cv.py).")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/feature_analysis/feature_ablation"))
    args = parser.parse_args(argv)

    params = base_params(args.class_weight, args.n_estimators)
    if args.params_file:
        params.update(json.loads(args.params_file.read_text()))
    params.setdefault("random_state", args.seed)
    params.setdefault("n_jobs", -1)
    params.setdefault("verbose", -1)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets for the ablation study...")
    X_train_raw, y_train = load_split(args.data_dir / "train.parquet", args.sample, args.seed)
    X_val_raw, y_val = load_split(args.data_dir / "validation.parquet", sample=0, seed=args.seed)

    X_train = prepare_features(X_train_raw)
    X_val = prepare_features(X_val_raw)

    all_features = [col for cols in FEATURE_GROUPS.values() for col in cols if col in X_train.columns]

    print(f"\n[Baseline] Training with all {len(all_features)} features...")
    baseline_f1 = train_and_evaluate(X_train, y_train, X_val, y_val, all_features, params)
    print(f"Baseline Macro-F1 (All features): {baseline_f1:.4f}")

    # 1. Leave-One-Group-Out (LOGO)
    print("\n--- Running Leave-One-Group-Out (LOGO) ---")
    logo_results = []
    for group_name, group_cols in FEATURE_GROUPS.items():
        subset = [f for f in all_features if f not in group_cols]
        print(f"Testing without feature group: {group_name}...")
        f1 = train_and_evaluate(X_train, y_train, X_val, y_val, subset, params)
        drop = baseline_f1 - f1  # A positive drop indicates that the feature group was useful
        logo_results.append({
            "group": group_name,
            "macro_f1": f1,
            "drop_when_removed": drop
        })

    df_logo = pd.DataFrame(logo_results).sort_values("drop_when_removed", ascending=False)

    # 2. Only-One (Group Isolation)
    print("\n--- Running Only-One (Isolated Groups) ---")
    only_results = []
    for group_name, group_cols in FEATURE_GROUPS.items():
        valid_cols = [c for c in group_cols if c in all_features]
        if not valid_cols:
            continue
        print(f"Testing with feature group only: {group_name}...")
        f1 = train_and_evaluate(X_train, y_train, X_val, y_val, valid_cols, params)
        only_results.append({
            "group": group_name,
            "macro_f1": f1
        })

    df_only = pd.DataFrame(only_results).sort_values("macro_f1", ascending=False)

    # Consolidate results
    summary_df = df_logo.merge(df_only, on="group", suffixes=("_without_group", "_only_group"))
    summary_df["baseline_f1"] = baseline_f1

    print("\n=== Final Ablation Summary ===")
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Save local artifacts
    csv_path = args.output_dir / "ablation_summary.csv"
    summary_df.to_csv(csv_path, index=False)
    
    report_path = args.output_dir / "ablation_report.md"
    report_content = (
        "# Step C: Ablation Study (LightGBM)\n\n"
        f"- **Baseline Macro-F1 (All features):** `{baseline_f1:.4f}`\n"
        f"- **Training Rows:** `{len(X_train):,}` | **Validation Rows:** `{len(X_val):,}`\n\n"
        "## Results by Group\n\n"
        + summary_df.to_markdown(index=False)
        + "\n\n## Conclusions\n"
        "- Groups with the highest `drop_when_removed` are the most critical to the model.\n"
        "- Groups with a high isolated `macro_f1` demonstrate strong individual predictive power.\n"
    )
    report_path.write_text(report_content, encoding="utf-8")

    meta = {
        "step": "C",
        "model": "lightgbm",
        "feature_builder": "build_features (previous generation; confirmed with FeatureEngineer in cv.py)",
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "sample": args.sample,
        "val_sample": 0,
        "seed": args.seed,
        "class_weight": args.class_weight,
        "n_estimators": args.n_estimators,
        "early_stopping_rounds": 30,
        "params": {k: v for k, v in params.items() if k != "verbose"},
        "params_file": str(args.params_file) if args.params_file else None,
    }
    (args.output_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    print(f"\nResults saved locally to: {args.output_dir.resolve()}")

if __name__ == "__main__":
    main()

"""Step B of the feature study: Logistic Regression as a baseline (read-only).

Does not modify the pipeline: reads the already prepared parquet files, reuses build_features
and writes the results to docs/feature_analysis/baseline_logistic/. The test set is never read.

    python feature_analysis/baseline_logistic.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet_lib

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, balanced_accuracy_score, cohen_kappa_score, log_loss, recall_score

# Allows the script to run without installing the project
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.features import build_features  # noqa: E402
from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402

CATEGORICAL_COLS = ["Reporting_Airline", "Origin", "Dest", "month", "day_of_week"]
NUMERICAL_COLS = [
    "CRSElapsedTime", "Distance", 
    "departure_minutes", "departure_sin", "departure_cos",
    "arrival_minutes", "arrival_sin", "arrival_cos"
]

def load_split(path: Path, sample: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Loads the processed split using the same efficient row-group method."""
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

def group_rare_categories(df_train: pd.DataFrame, df_val: pd.DataFrame, categorical_cols: list[str], min_count: int = 500):
    """Groups categories with fewer than `min_count` occurrences in the training set as 'OTHER'."""
    df_train = df_train.copy()
    df_val = df_val.copy()
    
    for col in categorical_cols:
        counts = df_train[col].value_counts()
        valid_cats = counts[counts >= min_count].index
        
        df_train[col] = df_train[col].apply(lambda x: x if x in valid_cats else "OTHER").astype(str)
        df_val[col] = df_val[col].apply(lambda x: x if x in valid_cats else "OTHER").astype(str)
        
    return df_train, df_val

def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--sample", type=int, default=1_000_000, help="Number of training rows to sample; 0 uses all rows.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-count", type=int, default=500, help="Rare categories are grouped into OTHER.")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/feature_analysis/baseline_logistic"))
    parser.add_argument("--mlflow", action="store_true", help="Logs the results to MLflow.")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading training dataset...")
    X_train_raw, y_train = load_split(args.data_dir / "train.parquet", args.sample, args.seed)
    
    print("Loading validation dataset...")
    X_val_raw, y_val = load_split(args.data_dir / "validation.parquet", sample=0, seed=args.seed)

    # Keep only the required columns
    cols_to_use = CATEGORICAL_COLS + NUMERICAL_COLS
    X_train = X_train_raw[cols_to_use].copy()
    X_val = X_val_raw[cols_to_use].copy()

    # Ensure correct data types
    for col in NUMERICAL_COLS:
        X_train[col] = X_train[col].astype(float)
        X_val[col] = X_val[col].astype(float)

    for col in CATEGORICAL_COLS:
        X_train[col] = X_train[col].astype(str)
        X_val[col] = X_val[col].astype(str)

    print(f"Grouping rare categories (< {args.min_count} occurrences)...")
    X_train, X_val = group_rare_categories(X_train, X_val, CATEGORICAL_COLS, min_count=args.min_count)

    # Preprocessor: OneHotEncoder for categorical features, StandardScaler for numerical features
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), CATEGORICAL_COLS),
            ('num', StandardScaler(), NUMERICAL_COLS)
        ]
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            multi_class='multinomial',
            solver='lbfgs',
            class_weight='balanced',
            max_iter=1000,
            random_state=args.seed,
            n_jobs=-1
        ))
    ])

    print(f"Training Logistic Regression with {len(X_train):,} training rows...")
    pipeline.fit(X_train, y_train)

    print("Evaluating on the validation set...")
    preds = pipeline.predict(X_val)
    probs = pipeline.predict_proba(X_val)

    # Retrieve the model's sorted classes
    classes = pipeline.named_steps['classifier'].classes_
    severe_idx = list(classes).index('severe_delay') if 'severe_delay' in classes else -1

    metrics = {
        "macro_f1": float(f1_score(y_val, preds, average='macro')),
        "balanced_accuracy": float(balanced_accuracy_score(y_val, preds)),
        "cohen_kappa": float(cohen_kappa_score(y_val, preds)),
        "log_loss": float(log_loss(y_val, probs)),
        "severe_delay_recall": float(recall_score(y_val, preds, labels=classes, average=None)[severe_idx])
    }

    print("\n--- Baseline Results (Logistic Regression) ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    # Save metrics to JSON
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nResults saved to {metrics_path.resolve()}")

    # Profile metadata
    meta = {
        "step": "B",
        "model": "logistic_regression",
        "note": "Logistic baseline: intentionally different model; data aligned with A/C/D.",
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "sample": args.sample,
        "seed": args.seed,
        "min_count": args.min_count,
        "class_weight": "balanced",
        "val_sample": 0,
    }
    (args.output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.mlflow:
        import mlflow
        os.environ["MLFLOW_EXPERIMENT_NAME"] = os.environ.get("MLFLOW_EXPERIMENT_NAME") or "feature-study"
        mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
        with mlflow.start_run(run_name="step-b-logistic-baseline"):
            mlflow.set_tag("step", "B")
            mlflow.log_params({"sample": args.sample, "seed": args.seed, "min_count": args.min_count})
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(metrics_path))

    return args.output_dir

if __name__ == "__main__":
    main()
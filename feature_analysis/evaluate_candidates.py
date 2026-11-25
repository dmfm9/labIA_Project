
"""Step D of the feature study: Comprehensive evaluation of candidate new features (read-only, local execution).

Does not modify the official pipeline: reads the raw/processed data, reuses the project's
standard data loading procedure, evaluates multiple candidate feature families derived from
the complete schema, and generates a formal report in docs/feature_analysis/evaluate_candidates/
to support future feature selection decisions.

Aligned with cv.py/ablation.py: uses the same hyperparameters (base_params + n_estimators
+ early stopping), training sample size, and random seed — see meta.json.

    python feature_analysis/evaluate_candidates.py
"""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import f1_score

# Allows the script to run without installing the project (following the same convention as feature_rates.py)
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.features import build_features  # noqa: E402
from data.schema import FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402
from train_lightgbm import base_params  # noqa: E402  (same hyperparameters as cv.py)


def load_raw_and_features(path: Path, sample: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Loads a data split while preserving both the existing features and the raw columns required for candidate generation."""
    # Load the existing feature columns together with additional raw columns required to evaluate candidate features
    extra_raw_cols = [
        "FlightDate", "DayofMonth", "Quarter", "CRSDepTime", "DepTimeBlk", 
        "DistanceGroup", "OriginWac", "DestWac"
    ]
    columns = list(set([*FEATURE_COLUMNS, TARGET_COLUMN, *extra_raw_cols]))
    
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    fraction = 1.0 if not sample or sample >= total else sample / total

    parts = []
    for i in range(parquet.num_row_groups):
        part = parquet.read_row_group(i, columns=[c for c in columns if c in parquet.schema.names]).to_pandas()
        if fraction < 1:
            part = part.sample(frac=fraction, random_state=seed + i)
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)

    # Build the project's official features
    X_base = build_features(raw.loc[:, [c for c in FEATURE_COLUMNS if c in raw.columns]]).reset_index(drop=True)
    y = raw[TARGET_COLUMN].astype(str)
    
    return raw, X_base, y


def engineer_candidates(raw: pd.DataFrame, X_base: pd.DataFrame, y_train_ref: pd.Series = None, is_train: bool = True, train_stats: dict = None) -> tuple[pd.DataFrame, dict]:
    """Generates all candidate features while preventing data leakage."""
    X = X_base.copy()
    
    # 1. Combined Route
    if "Origin" in X.columns and "Dest" in X.columns:
        X["route"] = X["Origin"].astype(str) + "_" + X["Dest"].astype(str)

    # 2. Scheduled Speed
    if "Distance" in X.columns and "CRSElapsedTime" in X.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            X["scheduled_speed"] = np.where(
                X["CRSElapsedTime"] > 0, X["Distance"] / X["CRSElapsedTime"], 0.0
            )

    # 3. Fine-Grained Calendar Features (DayofMonth, Quarter, DepTimeBlk)
    if "DayofMonth" in raw.columns:
        X["day_of_month"] = raw["DayofMonth"].astype(int)
    if "Quarter" in raw.columns:
        X["quarter"] = raw["Quarter"].astype(int)
    if "DepTimeBlk" in raw.columns:
        X["dep_time_blk"] = raw["DepTimeBlk"].astype(str)

    # 4. Geographic Features and Groups (DistanceGroup, WAC)
    for col in ["DistanceGroup", "OriginWac", "DestWac"]:
        if col in raw.columns:
            X[col.lower()] = raw[col].astype(str)

    # 5. Leakage-Safe Target Encoding (Historical Severe Delay Rate)
    # Calculated exclusively on the training set and mapped to the validation set
    stats = train_stats or {}
    if is_train:
        temp = pd.DataFrame({
            "airline": X["Reporting_Airline"],
            "origin": X["Origin"],
            "target_severe": (y_train_ref == "severe_delay").astype(int)
        })
        global_mean = temp["target_severe"].mean()
        
        airline_rates = temp.groupby("airline")["target_severe"].mean().to_dict()
        origin_rates = temp.groupby("origin")["target_severe"].mean().to_dict()
        
        stats = {
            "global_mean": global_mean,
            "airline_rates": airline_rates,
            "origin_rates": origin_rates
        }

    global_mean = stats.get("global_mean", 0.1)
    airline_rates = stats.get("airline_rates", {})
    origin_rates = stats.get("origin_rates", {})

    X["airline_severe_rate"] = X["Reporting_Airline"].map(airline_rates).fillna(global_mean)
    X["origin_severe_rate"] = X["Origin"].map(origin_rates).fillna(global_mean)

    return X, stats


def train_and_evaluate(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, features: list[str], params: dict) -> float:
    """Trains a LightGBM model using the aligned configuration and returns the macro-F1 score on the validation set.

    Early stopping is performed on the validation set itself: this introduces a slight degree of optimism,
    but the same convention is applied consistently across all candidates (following cv.py).
    """
    X_tr = X_train[features].copy()
    X_va = X_val[features].copy()
    
    # Explicitly define columns that must always be treated as categorical by LightGBM
    categorical_candidates = ["Reporting_Airline", "Origin", "Dest", "route", "dep_time_blk", "distancegroup", "originwac", "destwac"]
    
    for col in features:
        if col in categorical_candidates or X_tr[col].dtype == object or str(X_tr[col].dtype).startswith("string"):
            X_tr[col] = X_tr[col].astype("category")
            X_va[col] = X_va[col].astype("category")
        else:
            # Ensure all remaining features are converted to numeric types (float/int)
            X_tr[col] = pd.to_numeric(X_tr[col], errors="coerce").fillna(0)
            X_va[col] = pd.to_numeric(X_va[col], errors="coerce").fillna(0)
            
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr, y_train,
        eval_set=[(X_va, y_val)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    preds = model.predict(X_va)
    return float(f1_score(y_val, preds, average="macro"))


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--sample", type=int, default=1_000_000, help="Number of training rows to sample. Default aligned with cv.py (--sample).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=800, help="Default aligned with cv.py/ablation.py.")
    parser.add_argument("--params-file", type=Path, help="JSON file containing LightGBM parameters (same configuration as cv.py).")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/feature_analysis/evaluate_candidates"))
    args = parser.parse_args(argv)

    params = base_params(args.class_weight, args.n_estimators)
    if args.params_file:
        params.update(json.loads(args.params_file.read_text()))
    params.setdefault("random_state", args.seed)
    params.setdefault("n_jobs", -1)
    params.setdefault("verbose", -1)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data and preparing datasets...")
    raw_train, X_train_base, y_train = load_raw_and_features(args.data_dir / "train.parquet", args.sample, args.seed)
    raw_val, X_val_base, y_val = load_raw_and_features(args.data_dir / "validation.parquet", sample=0, seed=args.seed)

    print("Engineering candidate features...")
    X_train, train_stats = engineer_candidates(raw_train, X_train_base, y_train, is_train=True)
    X_val, _ = engineer_candidates(raw_val, X_val_base, is_train=False, train_stats=train_stats)

    # Current official baseline (excluding the 'arrival' feature due to redundancy, as established in our previous analysis)
    base_features = [
        "Reporting_Airline", "Origin", "Dest", "month", "day_of_week",
        "CRSElapsedTime", "Distance", "departure_minutes", "departure_sin", "departure_cos"
    ]
    base_features = [f for f in base_features if f in X_train.columns]

    print(f"\n[Baseline] Training with the {len(base_features)} existing features...")
    baseline_f1 = train_and_evaluate(X_train, y_train, X_val, y_val, base_features, params)
    print(f"Baseline Macro-F1: {baseline_f1:.4f}")

    # Candidate feature groups to evaluate individually and in combination
    candidate_groups = {
        "route_combined": ["route"],
        "scheduled_speed": ["scheduled_speed"],
        "calendar_fine": ["day_of_month", "quarter", "dep_time_blk"],
        "geography_wac": ["distancegroup", "originwac", "destwac"],
        "historical_target_encoding": ["airline_severe_rate", "origin_severe_rate"],
        "all_candidates_combined": [
            "route", "scheduled_speed", "day_of_month", "quarter", 
            "dep_time_blk", "distancegroup", "originwac", "destwac", 
            "airline_severe_rate", "origin_severe_rate"
        ]
    }

    results = []
    for group_name, cand_cols in candidate_groups.items():
        valid_cols = [c for c in cand_cols if c in X_train.columns]
        if not valid_cols:
            continue
        features_to_test = base_features + valid_cols
        print(f"Evaluating candidate feature group: {group_name}...")
        f1 = train_and_evaluate(X_train, y_train, X_val, y_val, features_to_test, params)
        diff = f1 - baseline_f1
        results.append({
            "candidate_group": group_name,
            "macro_f1": f1,
            "diff_vs_baseline": diff,
            "approved_gain": bool(diff > 0.005)  # Project quality gate threshold
        })

    df_results = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    
    print("\n=== Final Candidate Evaluation Summary ===")
    print(df_results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Save formal artifacts for the report
    csv_path = args.output_dir / "candidates_summary.csv"
    df_results.to_csv(csv_path, index=False)
    
    report_path = args.output_dir / "candidates_report.md"
    report_content = (
        "# Step D: Candidate New Feature Evaluation\n\n"
        f"- **Baseline Macro-F1 (Current Features, Excluding Redundancies):** `{baseline_f1:.4f}`\n"
        f"- **Training Rows:** `{len(X_train):,}` | **Validation Rows:** `{len(X_val):,}`\n"
        f"- **Approval Criterion (Quality Gate):** Improvement greater than `+0.005`\n\n"
        "## Results by Candidate Feature Group\n\n"
        + df_results.to_markdown(index=False)
        + "\n\n## Technical Conclusions\n"
        "- This study evaluates whether introducing new sources of predictive signal (such as historical rates and routes) can improve upon the current predictive performance ceiling.\n"
        "- Feature groups achieving `approved_gain: True` represent viable candidates for future pipeline enhancements in `src/`.\n"
    )
    report_path.write_text(report_content, encoding="utf-8")

    meta = {
        "step": "D",
        "model": "lightgbm",
        "feature_builder": "build_features (previous generation; final confirmation performed with FeatureEngineer in cv.py)",
        "baseline_f1": baseline_f1,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "sample": args.sample,
        "val_sample": 0,
        "seed": args.seed,
        "class_weight": args.class_weight,
        "n_estimators": args.n_estimators,
        "early_stopping_rounds": 30,
        "params": {k: v for k, v in params.items() if k != "verbose"},
        "params_file": str(args.params_file) if args.params_file else None
    }
    (args.output_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    print(f"\nFormal reports generated and saved to: {args.output_dir.resolve()}")
    return args.output_dir


if __name__ == "__main__":
    main()

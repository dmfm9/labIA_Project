"""Train an XGBoost delay-severity classifier, log it to MLflow and write a results report."""

import argparse
import json
import os
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight

from data.models import XGBDelayModel
from evaluation import evaluate_raw_test, flat_metrics, print_summary, timed_evaluation, write_report
from registry import (
    DEFAULT_EXPERIMENT, experiment_name, log_and_register, log_data_manifest, log_feature_set,
    resolve_registry_env,
)
from utils import DEFAULT_FEATURE_SET, prepare_training_data


def base_params(n_estimators: int = 2000) -> dict:
    """Defaults; early stopping on validation picks the actual number of trees."""
    return dict(
        objective="multi:softprob", n_estimators=n_estimators, learning_rate=0.1, max_depth=8,
        tree_method="hist", enable_categorical=True, eval_metric="mlogloss",
        early_stopping_rounds=30, random_state=42, n_jobs=-1,
    )


def sample_weights(y: pd.Series, class_weight: str) -> np.ndarray | None:
    """XGBoost has no class_weight option; balanced weights go in per row instead."""
    return None if class_weight == "none" else compute_sample_weight("balanced", y)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="Reports are written to OUTPUT_DIR/<run id>/.")
    parser.add_argument("--feature-set", type=Path, default=DEFAULT_FEATURE_SET,
                        help="JSON listing the feature blocks, e.g. config/feature_set.json.")
    parser.add_argument("--sample", type=int, default=0,
                        help="Training rows to sample; 0 uses all.")
    parser.add_argument("--val-sample", type=int, default=0,
                        help="Validation rows to sample; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=2000)
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Also score the test split; use only for the final model.")
    parser.add_argument("--params-file", type=Path,
                        help="JSON of XGBoost parameters, e.g. best_params.json from tune_xgboost.py.")
    args = parser.parse_args(argv)
    model_name, commit_sha = resolve_registry_env()
    
    prepared = prepare_training_data(args.data_dir, args.sample, args.val_sample, args.feature_set)
    X_train, y_train, X_val, y_val = prepared.X_train, prepared.y_train, prepared.X_val, prepared.y_val

    params = base_params(args.n_estimators)
    if args.params_file:
        params.update(json.loads(args.params_file.read_text()))

    commit = commit_sha or "local"
    mlflow.set_experiment(experiment_name(DEFAULT_EXPERIMENT))
    with mlflow.start_run(run_name=f"xgboost-{commit[:7]}") as run:
        mlflow.set_tags({
            "model_type": "xgboost",
            "git_sha": commit,
            "trigger": os.environ.get("TRIGGER_REASON", "manual"),
        })
        mlflow.log_params({**params, "class_weight": args.class_weight, "sample": args.sample,
                           "train_rows": len(X_train)})
        if args.params_file:
            mlflow.log_artifact(str(args.params_file), "params")
        log_feature_set(prepared.engineer, X_train.columns)
        log_data_manifest(args.data_dir)

        model = xgb.XGBClassifier(**params)
        started = time.perf_counter()
        model.fit(
            X_train, y_train,
            sample_weight=sample_weights(y_train, args.class_weight),
            eval_set=[(X_val, y_val)],
            verbose=50,
        )
        training_seconds = time.perf_counter() - started
        best_iteration = model.best_iteration + 1  # trees kept; XGBoost counts from 0
        mlflow.log_metrics({"training_seconds": training_seconds, "best_iteration": best_iteration})

        python_model = XGBDelayModel(model.get_booster()[:best_iteration], prepared.categories, prepared.engineer)
        evaluation = {"validation": timed_evaluation(y_val, model.predict_proba, X_val)}
        if args.evaluate_test:
            evaluation["test"] = evaluate_raw_test(python_model, args.data_dir)
        for split, result in evaluation.items():
            mlflow.log_metrics(flat_metrics(split, result))

        output_dir = args.output_dir / run.info.run_id
        write_report(output_dir, {
            "run_id": run.info.run_id,
            "params": {**params, "class_weight": args.class_weight},
            "feature_set": prepared.engineer.to_config(),
            "train_rows": len(X_train),
            "best_iteration": best_iteration,
            "training_seconds": training_seconds,
            "evaluation": evaluation,
        })
        mlflow.log_artifacts(str(output_dir), "report")

        log_and_register(python_model, args.data_dir, evaluation)

    print_summary(evaluation, training_seconds)
    print(f"\nRun {run.info.run_id}; report written to {output_dir.resolve()}")
    return output_dir


if __name__ == "__main__":
    main()
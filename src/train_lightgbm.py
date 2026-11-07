"""Train a LightGBM delay-severity classifier, log it to MLflow and write a results report."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, log_loss,
    precision_recall_fscore_support, roc_auc_score,
)

from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from data.features import build_features
from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN
import data.models
from utils import (
    evaluate_raw_test, experiment_name, fix_categories, flat_metrics, load, log_data_manifest,
    log_and_register, print_summary, timed_evaluation, write_report,
)

DEFAULT_EXPERIMENT = "flight-delay-lightgbm"


def base_params(class_weight: str = "balanced", n_estimators: int = 2000) -> dict:
    """Defaults; early stopping on validation picks the actual number of trees."""
    return dict(
        objective="multiclass", n_estimators=n_estimators, learning_rate=0.1, num_leaves=63,
        class_weight=None if class_weight == "none" else "balanced",
        random_state=42, n_jobs=-1, verbose=-1,
    )


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="Reports are written to OUTPUT_DIR/<run id>/.")
    parser.add_argument("--sample", type=int, default=1_000_000,
                        help="Training rows to sample; 0 uses all.")
    parser.add_argument("--val-sample", type=int, default=0,
                        help="Validation rows to sample; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=2000)
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Also score the test split; use only for the final model.")
    parser.add_argument("--params-file", type=Path,
                        help="JSON of LightGBM parameters, e.g. best_params.json from tune_lightgbm.py.")
    args = parser.parse_args(argv)

    if os.environ.get("COMMIT_SHA") and not os.environ.get("MLFLOW_MODEL_NAME"):
        raise SystemExit("COMMIT_SHA is set but MLFLOW_MODEL_NAME is not.")

    X_train, y_train = load("train", args.data_dir, args.sample)
    X_val, y_val = load("validation", args.data_dir, args.val_sample)
    categories = fix_categories(X_train, X_val)

    params = base_params(args.class_weight, args.n_estimators)
    if args.params_file:
        params.update(json.loads(args.params_file.read_text()))

    commit = os.environ.get("COMMIT_SHA", "local")
    mlflow.set_experiment(experiment_name(DEFAULT_EXPERIMENT))
    with mlflow.start_run(run_name=f"lightgbm-{commit[:7]}") as run:
        mlflow.set_tags({
            "model_type": "lightgbm",
            "git_sha": commit,
            "trigger": os.environ.get("TRIGGER_REASON", "manual"),
        })
        mlflow.log_params({**params, "sample": args.sample, "train_rows": len(X_train)})
        if args.params_file:
            mlflow.log_artifact(str(args.params_file), "params")
        log_data_manifest(args.data_dir)

        model = lgb.LGBMClassifier(**params)
        started = time.perf_counter()
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)],
        )
        training_seconds = time.perf_counter() - started
        mlflow.log_metrics({"training_seconds": training_seconds, "best_iteration": model.best_iteration_})

        python_model = data.models.LightGBMDelayModel(model.booster_, categories)
        evaluation = {"validation": timed_evaluation(y_val, model.predict_proba, X_val)}
        if args.evaluate_test:
            evaluation["test"] = evaluate_raw_test(python_model, args.data_dir)
        for split, result in evaluation.items():
            mlflow.log_metrics(flat_metrics(split, result))

        output_dir = args.output_dir / run.info.run_id
        write_report(output_dir, {
            "run_id": run.info.run_id,
            "params": params,
            "train_rows": len(X_train),
            "best_iteration": model.best_iteration_,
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

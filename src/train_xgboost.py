"""Train an XGBoost delay-severity classifier, log it to MLflow and write a results report."""

import argparse
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight

from data.features import build_features
from data.schema import CLASS_NAMES
from utils import (
    evaluate_raw_test, experiment_name, fix_categories, flat_metrics, load, log_data_manifest,
    log_and_register, print_summary, timed_evaluation, write_report,
)


DEFAULT_EXPERIMENT = "flight-delay-xgboost"


class DelayModel(mlflow.pyfunc.PythonModel):
    """Raw BTS records in, delay classes out: the same feature code at train and serve time."""

    def __init__(self, booster: xgb.Booster, categories: dict[str, list[str]]):
        self.booster = booster  # already cut at the best iteration
        self.categories = categories  # learned from training records only

    def predict_proba(self, model_input: pd.DataFrame) -> np.ndarray:
        X = build_features(model_input)
        for col, cats in self.categories.items():
            X[col] = pd.Categorical(X[col], categories=cats)  # unseen codes become missing
        return self.booster.predict(xgb.DMatrix(X, enable_categorical=True))

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        return np.asarray(CLASS_NAMES)[self.predict_proba(model_input).argmax(axis=1)]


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
    parser.add_argument("--sample", type=int, default=1_000_000, help="Training rows to sample; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=2000)
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Also score the test split; use only for the final model.")
    parser.add_argument("--params-file", type=Path,
                        help="JSON of XGBoost parameters, e.g. best_params.json from tune_xgboost.py.")
    args = parser.parse_args(argv)

    X_train, y_train = load("train", args.data_dir, args.sample)
    X_val, y_val = load("validation", args.data_dir)
    categories = fix_categories(X_train, X_val)

    params = base_params(args.n_estimators)
    if args.params_file:
        params.update(json.loads(args.params_file.read_text()))

    mlflow.set_experiment(experiment_name(DEFAULT_EXPERIMENT))
    with mlflow.start_run() as run:
        mlflow.set_tag("model_type", "xgboost")
        mlflow.log_params({**params, "class_weight": args.class_weight, "sample": args.sample,
                           "train_rows": len(X_train)})
        if args.params_file:
            mlflow.log_artifact(str(args.params_file), "params")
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

        python_model = DelayModel(model.get_booster()[:best_iteration], categories)
        evaluation = {"validation": timed_evaluation(y_val, model.predict_proba, X_val)}
        if args.evaluate_test:
            evaluation["test"] = evaluate_raw_test(python_model, args.data_dir)
        for split, result in evaluation.items():
            mlflow.log_metrics(flat_metrics(split, result))

        output_dir = args.output_dir / run.info.run_id
        write_report(output_dir, {
            "run_id": run.info.run_id,
            "params": {**params, "class_weight": args.class_weight},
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

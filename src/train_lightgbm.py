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
from utils import (
    evaluate_raw_test, experiment_name, fix_categories, flat_metrics, load, log_data_manifest,
    log_and_register, print_summary, timed_evaluation, write_report,
)

CATEGORICAL = ["Reporting_Airline", "Origin", "Dest"]
DEFAULT_EXPERIMENT = "flight-delay-lightgbm"
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

# Declared rather than inferred: all inputs are required, so integer times cannot be missing.
SIGNATURE = ModelSignature(
    inputs=Schema([
        ColSpec("string", "FlightDate"), ColSpec("string", "Reporting_Airline"),
        ColSpec("string", "Origin"), ColSpec("string", "Dest"),
        ColSpec("long", "CRSDepTime"), ColSpec("long", "CRSArrTime"),
        ColSpec("double", "CRSElapsedTime"), ColSpec("double", "Distance"),
    ]),
    outputs=Schema([ColSpec("string")]),
)


class DelayModel(mlflow.pyfunc.PythonModel):
    """Raw BTS records in, delay classes out: the same feature code at train and serve time."""

    def __init__(self, booster: lgb.Booster, categories: dict[str, list[str]]):
        self.booster = booster
        self.categories = categories  # learned from training records only

    def predict_proba(self, model_input: pd.DataFrame) -> np.ndarray:
        X = build_features(model_input)
        for col, cats in self.categories.items():
            X[col] = pd.Categorical(X[col], categories=cats)  # unseen codes become NaN
        return self.booster.predict(X)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        return np.asarray(CLASS_NAMES)[self.predict_proba(model_input).argmax(axis=1)]








def base_params(class_weight: str = "balanced", n_estimators: int = 2000) -> dict:
    """Defaults; early stopping on validation picks the actual number of trees."""
    return dict(
        objective="multiclass", n_estimators=n_estimators, learning_rate=0.1, num_leaves=63,
        class_weight=None if class_weight == "none" else "balanced",
        random_state=42, n_jobs=-1, verbose=-1,
    )

SCALAR_METRICS = (
    "accuracy", "balanced_accuracy", "macro_f1", "quadratic_kappa", "roc_auc", "log_loss", "predict_seconds",
)


def evaluate(y_true: pd.Series, y_pred: np.ndarray, proba: np.ndarray | None = None) -> dict:
    """Overall and per-class metrics; macro averages weight the three classes equally.

    Quadratic kappa treats the classes as ordered, so on_time predicted as severe_delay costs
    more than as moderate_delay. With probabilities, macro one-vs-rest ROC-AUC measures ranking
    independently of the class weighting, and log-loss measures calibration.
    """
    labels = list(range(len(CLASS_NAMES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0,
    )
    result = {
        "rows": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "quadratic_kappa": cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic"),
    }
    if proba is not None:
        result["log_loss"] = log_loss(y_true, proba, labels=labels)
        if set(y_true) == set(labels):  # ROC-AUC is undefined for a class with no examples
            result["roc_auc"] = roc_auc_score(y_true, proba, labels=labels, multi_class="ovr", average="macro")
    return result | {
        "per_class": {
            name: {"precision": precision[i], "recall": recall[i], "f1": f1[i], "support": int(support[i])}
            for i, name in enumerate(CLASS_NAMES)
        },
        # Rows are true classes, columns are predicted classes.
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def headline(result: dict) -> str:
    parts = [f"accuracy {result['accuracy']:.3f}", f"balanced accuracy {result['balanced_accuracy']:.3f}",
             f"macro-F1 {result['macro_f1']:.3f}", f"quadratic kappa {result['quadratic_kappa']:.3f}"]
    if "roc_auc" in result:
        parts.append(f"ROC-AUC {result['roc_auc']:.3f}")
    if "log_loss" in result:
        parts.append(f"log-loss {result['log_loss']:.3f}")
    return " · ".join(parts)


def prediction_time(result: dict) -> str:
    seconds = result["predict_seconds"]
    return f"{seconds:.2f} s ({1e6 * seconds / result['rows']:.1f} µs per row)"


def log_serving_model(python_model: DelayModel, data_dir: Path) -> None:
    # Raw records as the API receives them; JSON integers arrive as int64.
    example = pd.read_parquet(data_dir / "validation.parquet", columns=list(FEATURE_COLUMNS)).head(5)
    example = example.astype({"CRSDepTime": "int64", "CRSArrTime": "int64"})
    mlflow.pyfunc.log_model(
        name="model",
        python_model=python_model,
        input_example=example,
        signature=SIGNATURE,
        code_paths=[str(Path(__file__).parent / "data")],
    )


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
                        help="JSON of LightGBM parameters, e.g. best_params.json from tune_lightgbm.py.")
    args = parser.parse_args(argv)

    model_name = os.environ.get("MLFLOW_MODEL_NAME")
    commit_sha = os.environ.get("COMMIT_SHA")
    if commit_sha and not model_name:
        raise SystemExit(
            "COMMIT_SHA is set but MLFLOW_MODEL_NAME is not."
        )

    X_train, y_train = load("train", args.data_dir, args.sample)
    X_val, y_val = load("validation", args.data_dir)
    categories = fix_categories(X_train, X_val)

    params = base_params(args.class_weight, args.n_estimators)
    if args.params_file:
        params.update(json.loads(args.params_file.read_text()))

    mlflow.set_experiment(experiment_name())
    with mlflow.start_run() as run:
        mlflow.set_tag("model_type", "lightgbm")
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

        python_model = DelayModel(model.booster_, categories)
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

        # Raw records as the API receives them; JSON integers arrive as int64.
        example = pd.read_parquet(args.data_dir / "validation.parquet", columns=list(FEATURE_COLUMNS)).head(5)
        example = example.astype({"CRSDepTime": "int64", "CRSArrTime": "int64"})
        
        model_name = os.environ.get("MLFLOW_MODEL_NAME")
        info = mlflow.pyfunc.log_model(
            name="model", python_model=python_model, input_example=example,
            signature=SIGNATURE, code_paths=[str(Path(__file__).parent / "data")],
            registered_model_name=model_name,      
        )

    if model_name:
        client = mlflow.MlflowClient()
        version = info.registered_model_version
        val = evaluation["validation"]
        tags = {
            "git_sha": os.environ.get("COMMIT_SHA", "local"),
            "trigger": os.environ.get("TRIGGER_REASON", "manual"),
            "validation_macro_f1": f"{val['macro_f1']:.6f}",
            "validation_recall_severe_delay": f"{val['per_class']['severe_delay']['recall']:.6f}",
        }
        for key, value in tags.items():
            client.set_model_version_tag(model_name, version, key, value)
        if sha := os.environ.get("COMMIT_SHA"):
            client.set_registered_model_alias(model_name, sha, version)
    
    log_and_register(python_model, args.data_dir, evaluation)
    print_summary(evaluation, training_seconds)
    print(f"\nRun {run.info.run_id}; report written to {output_dir.resolve()}")
    return output_dir


if __name__ == "__main__":
    main()

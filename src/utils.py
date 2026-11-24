"""Módulo de utilidades partilhadas para treino, avaliação, relatórios e registo no MLflow."""

import hashlib
import json
import os
import time
import tempfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, log_loss,
    precision_recall_fscore_support, roc_auc_score,
)

from data.feature_engineer import FeatureEngineer
from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN

CATEGORICAL = ["Reporting_Airline", "Origin", "Dest"]
DEFAULT_EXPERIMENT = "flight-delay-classifier"
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}
# Resolved from this file, so it works from the repository root, from tests and inside the Docker image.
DEFAULT_FEATURE_SET = Path(__file__).resolve().parents[1] / "config" / "feature_set.json"

SIGNATURE = ModelSignature(
    inputs=Schema([
        ColSpec("string", "FlightDate"), ColSpec("string", "Reporting_Airline"),
        ColSpec("string", "Origin"), ColSpec("string", "Dest"),
        ColSpec("long", "CRSDepTime"), ColSpec("long", "CRSArrTime"),
        ColSpec("double", "CRSElapsedTime"), ColSpec("double", "Distance"),
    ]),
    outputs=Schema([ColSpec("string")]),
)

SCALAR_METRICS = (
    "accuracy", "balanced_accuracy", "macro_f1", "quadratic_kappa", "roc_auc", "log_loss", "predict_seconds",
)


def load_raw(split: str, data_dir: Path, sample: int | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Raw flight records (the 8 API fields) and numeric labels. Features are built later, by the engineer."""
    cols = list(FEATURE_COLUMNS) + [TARGET_COLUMN]
    pf = pq.ParquetFile(data_dir / f"{split}.parquet")
    total = pf.metadata.num_rows

    if sample and sample < total:
        keep = np.sort(np.random.default_rng(42).choice(total, size=sample, replace=False))
        parts, offset = [], 0
        for i in range(pf.num_row_groups):
            n = pf.metadata.row_group(i).num_rows
            idx = keep[(keep >= offset) & (keep < offset + n)] - offset
            if len(idx):
                parts.append(pf.read_row_group(i, columns=cols).take(idx).to_pandas())
            offset += n
        frame = pd.concat(parts, ignore_index=True)
    else:
        frame = pf.read(columns=cols).to_pandas()

    return frame.loc[:, list(FEATURE_COLUMNS)], frame[TARGET_COLUMN].map(CLASS_INDEX)


def fix_categories(X_train: pd.DataFrame, *others: pd.DataFrame) -> dict[str, list[str]]:
    for col in CATEGORICAL:
        X_train[col] = X_train[col].astype("category")
        for X in others:
            X[col] = pd.Categorical(X[col], categories=X_train[col].cat.categories)
    return {col: X_train[col].cat.categories.tolist() for col in CATEGORICAL}


@dataclass
class TrainingData:
    engineer: FeatureEngineer          # fitted on the training rows only; goes inside the saved model
    categories: dict[str, list[str]]   # airline / airport categories of the training rows
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series


def prepare_training_data(
    data_dir: Path, sample: int | None = None, val_sample: int | None = None,
    feature_set: Path = DEFAULT_FEATURE_SET,
) -> TrainingData:
    """The single place where training features are built: training, tuning and the saved model share it.

    Everything learned (route medians, categories) comes from the training rows; validation rows are
    only transformed. With --sample the statistics are fitted on the sample, so use --sample 0 for
    the final model.
    """
    raw_train, y_train = load_raw("train", data_dir, sample)
    raw_val, y_val = load_raw("validation", data_dir, val_sample)
    engineer = FeatureEngineer.from_config(feature_set)
    X_train = engineer.fit_features(raw_train)
    X_val = engineer.features(raw_val)
    categories = fix_categories(X_train, X_val)
    return TrainingData(engineer, categories, X_train, y_train, X_val, y_val)


def log_feature_set(engineer: FeatureEngineer, columns) -> None:
    """Record which features a run used, so every model version can be traced to its feature set."""
    mlflow.log_params({
        "feature_set": engineer.name,
        "feature_blocks": ",".join(engineer.blocks) or "none",
        "feature_stateful": ",".join(engineer.stateful) or "none",
        "n_features": len(columns),
    })
    mlflow.log_dict({**engineer.to_config(), "columns": list(columns)}, "feature_set.json")


def experiment_name(default: str = DEFAULT_EXPERIMENT) -> str:
    return os.environ.get("MLFLOW_EXPERIMENT_NAME") or default


def evaluate(y_true: pd.Series, y_pred: np.ndarray, proba: np.ndarray | None = None) -> dict:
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
        if set(y_true) == set(labels):
            result["roc_auc"] = roc_auc_score(y_true, proba, labels=labels, multi_class="ovr", average="macro")
    return result | {
        "per_class": {
            name: {"precision": precision[i], "recall": recall[i], "f1": f1[i], "support": int(support[i])}
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def timed_evaluation(y_true: pd.Series, predict_proba, X: pd.DataFrame) -> dict:
    started = time.perf_counter()
    proba = predict_proba(X)
    seconds = time.perf_counter() - started
    return {**evaluate(y_true, proba.argmax(axis=1), proba), "predict_seconds": seconds}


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


def flat_metrics(split: str, result: dict) -> dict[str, float]:
    metrics = {f"{split}_{key}": result[key] for key in SCALAR_METRICS if key in result}
    for name, values in result["per_class"].items():
        for key in ("precision", "recall", "f1"):
            metrics[f"{split}_{key}_{name}"] = values[key]
    return metrics


def write_report(output_dir: Path, report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, default=float))

    lines = [
        "# Training report", "",
        f"- MLflow run: `{report['run_id']}`",
        f"- Class weight: `{report['params'].get('class_weight')}`, training rows: {report['train_rows']:,}",
    ]
    if report.get("feature_set"):
        lines.append(f"- Feature set: `{report['feature_set']['name']}`")
    if report.get("best_iteration") is not None:
        lines.append(f"- Best iteration: {report['best_iteration']}")
    lines += [f"- Training time: {report['training_seconds']:.0f} s", ""]
    for split, result in report["evaluation"].items():
        lines += [
            f"## {split.capitalize()} ({result['rows']:,} rows)", "",
            headline(result), "",
            f"Prediction time: {prediction_time(result)}", "",
            "| Class | Precision | Recall | F1 | Support |", "| --- | ---: | ---: | ---: | ---: |",
        ]
        for name, v in result["per_class"].items():
            lines.append(f"| {name} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']:,} |")
        lines += ["", "Confusion matrix (rows: true, columns: predicted)", "",
                  "| | " + " | ".join(CLASS_NAMES) + " |", "| --- |" + " ---: |" * len(CLASS_NAMES)]
        for name, row in zip(CLASS_NAMES, result["confusion_matrix"]):
            lines.append(f"| **{name}** | " + " | ".join(f"{n:,}" for n in row) + " |")
        lines.append("")
        pd.DataFrame(result["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
            output_dir / f"confusion_matrix_{split}.csv"
        )
    (output_dir / "report.md").write_text("\n".join(lines))


def print_summary(evaluation: dict, training_seconds: float) -> None:
    print(f"\nTRAINING TIME {training_seconds:.1f} s")
    for split, result in evaluation.items():
        print(f"\n{split.upper()} ({result['rows']:,} rows)  {headline(result)}")
        print(f"  prediction time {prediction_time(result)}")
        print(f"  {'class':<16}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>12}")
        for name, v in result["per_class"].items():
            print(f"  {name:<16}{v['precision']:>10.3f}{v['recall']:>10.3f}{v['f1']:>10.3f}{v['support']:>12,}")
        print("  confusion matrix (rows: true, columns: predicted)")
        for name, row in zip(CLASS_NAMES, result["confusion_matrix"]):
            print(f"  {name:<16}" + "".join(f"{n:>12,}" for n in row))


def log_data_manifest(data_dir: Path) -> None:
    manifest = data_dir / "manifest.json"
    if manifest.exists():
        mlflow.log_param("data_manifest_sha256", hashlib.sha256(manifest.read_bytes()).hexdigest())
        mlflow.log_artifact(str(manifest), "data")


def evaluate_raw_test(python_model, data_dir: Path) -> dict:
    test = pd.read_parquet(data_dir / "test.parquet")
    return timed_evaluation(
        test[TARGET_COLUMN].map(CLASS_INDEX), python_model.predict_proba, test.loc[:, list(FEATURE_COLUMNS)],
    )


def model_size_mb(python_model) -> float:
    """Tamanho aproximado do modelo serializado, escrito em disco (não duplica a RAM)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.joblib"
        joblib.dump(python_model, path)
        return path.stat().st_size / 1e6


def log_and_register(python_model, data_dir: Path, evaluation: dict) -> None:
    """Função única universal para registar o modelo no MLflow Registry, aplicar tags e aliases."""
    model_name = os.environ.get("MLFLOW_MODEL_NAME")
    commit_sha = os.environ.get("COMMIT_SHA")
    if commit_sha and not model_name:
        raise SystemExit("COMMIT_SHA is set but MLFLOW_MODEL_NAME is not.")

    example = pd.read_parquet(data_dir / "validation.parquet", columns=list(FEATURE_COLUMNS)).head(5)
    example = example.astype({"CRSDepTime": "int64", "CRSArrTime": "int64"})

    # O gate usa estes valores para garantir comparações justas e limitar o custo do modelo.
    mlflow.log_metric("model_size_mb", model_size_mb(python_model))
    mlflow.log_param("val_rows", evaluation["validation"]["rows"])

    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=python_model,
        input_example=example,
        signature=SIGNATURE,
        code_paths=[str(Path(__file__).parent / "data")],
        registered_model_name=model_name,
    )

    if model_name:
        client = mlflow.MlflowClient()
        version = info.registered_model_version
        val = evaluation["validation"]
        tags = {
            "git_sha": os.environ.get("COMMIT_SHA", "local"),
            "trigger": os.environ.get("TRIGGER_REASON", "manual"),
            "val_rows": str(val["rows"]),
            "validation_macro_f1": f"{val['macro_f1']:.6f}",
            "validation_recall_severe_delay": f"{val['per_class']['severe_delay']['recall']:.6f}",
        }
        for key, value in tags.items():
            client.set_model_version_tag(model_name, version, key, value)
        if sha := os.environ.get("COMMIT_SHA"):
            client.set_registered_model_alias(model_name, sha, version)
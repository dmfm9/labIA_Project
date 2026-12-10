"""Metrics, test-set scoring and report writing. Does not import MLflow."""

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, log_loss,
    precision_recall_fscore_support, roc_auc_score,
)

from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN

CLASS_INDEX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

SCALAR_METRICS: tuple[str, ...] = (
    "accuracy", "balanced_accuracy", "macro_f1", "quadratic_kappa", "roc_auc", "log_loss", "predict_seconds",
)


def encode_target(series: pd.Series, split: str) -> pd.Series:
    """Map class names to integer indices; fail fast on unknown labels."""
    encoded = series.map(CLASS_INDEX)
    if encoded.isna().any():
        unknown = series[encoded.isna()].unique().tolist()
        raise ValueError(f"Unknown target labels in '{split}' split: {unknown}")
    return encoded.astype("int64")


def evaluate(
    y_true: pd.Series | np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None = None,
) -> dict[str, Any]:
    labels = list(range(len(CLASS_NAMES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0,
    )
    result: dict[str, Any] = {
        "rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "quadratic_kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")),
    }
    if proba is not None:
        result["log_loss"] = float(log_loss(y_true, proba, labels=labels))
        if set(y_true) == set(labels):
            result["roc_auc"] = float(
                roc_auc_score(y_true, proba, labels=labels, multi_class="ovr", average="macro")
            )
    result["per_class"] = {
        name: {
            "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]), "support": int(support[i]),
        }
        for i, name in enumerate(CLASS_NAMES)
    }
    result["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return result


def timed_evaluation(
    y_true: pd.Series | np.ndarray, predict_proba: Callable[[pd.DataFrame], np.ndarray], X: pd.DataFrame,
) -> dict[str, Any]:
    started = time.perf_counter()
    proba = predict_proba(X)
    seconds = time.perf_counter() - started
    return {**evaluate(y_true, proba.argmax(axis=1), proba), "predict_seconds": seconds}


def evaluate_raw_test(python_model: Any, data_dir: Path, batch_size: int = 250_000) -> dict[str, Any]:
    """Score raw test records through the pyfunc wrapper in bounded batches (latency includes feature building)."""
    labels: list[np.ndarray] = []
    probas: list[np.ndarray] = []
    seconds = 0.0
    parquet_file = pq.ParquetFile(data_dir / "test.parquet")
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=[*FEATURE_COLUMNS, TARGET_COLUMN]):
        frame = batch.to_pandas()
        labels.append(encode_target(frame.pop(TARGET_COLUMN), "test").to_numpy())
        started = time.perf_counter()
        probas.append(python_model.predict_proba(frame))
        seconds += time.perf_counter() - started
    proba = np.concatenate(probas)
    y_true = np.concatenate(labels)
    return {**evaluate(y_true, proba.argmax(axis=1), proba), "predict_seconds": seconds}


def flat_metrics(split: str, result: dict[str, Any]) -> dict[str, float]:
    metrics = {f"{split}_{key}": float(result[key]) for key in SCALAR_METRICS if key in result}
    for name, values in result["per_class"].items():
        for key in ("precision", "recall", "f1"):
            metrics[f"{split}_{key}_{name}"] = float(values[key])
    return metrics


def headline(result: dict[str, Any]) -> str:
    parts = [
        f"accuracy {result['accuracy']:.3f}", f"balanced accuracy {result['balanced_accuracy']:.3f}",
        f"macro-F1 {result['macro_f1']:.3f}", f"quadratic kappa {result['quadratic_kappa']:.3f}",
    ]
    if "roc_auc" in result:
        parts.append(f"ROC-AUC {result['roc_auc']:.3f}")
    if "log_loss" in result:
        parts.append(f"log-loss {result['log_loss']:.3f}")
    return " · ".join(parts)


def prediction_time(result: dict[str, Any]) -> str:
    seconds = result["predict_seconds"]
    return f"{seconds:.2f} s ({1e6 * seconds / max(result['rows'], 1):.1f} µs per row)"


def write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")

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
        lines += [
            "", "Confusion matrix (rows: true, columns: predicted)", "",
            "| | " + " | ".join(CLASS_NAMES) + " |", "| --- |" + " ---: |" * len(CLASS_NAMES),
        ]
        for name, row in zip(CLASS_NAMES, result["confusion_matrix"]):
            lines.append(f"| **{name}** | " + " | ".join(f"{n:,}" for n in row) + " |")
        lines.append("")
        pd.DataFrame(result["confusion_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
            output_dir / f"confusion_matrix_{split}.csv"
        )
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def print_summary(evaluation: dict[str, Any], training_seconds: float) -> None:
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
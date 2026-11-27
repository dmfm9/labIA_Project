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
import pyarrow.parquet as pq
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, log_loss,
    precision_recall_fscore_support, roc_auc_score,
)

from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from data.features import build_features
from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN

CATEGORICAL = ["Reporting_Airline", "Origin", "Dest"]
DEFAULT_EXPERIMENT = "flight-delay-lightgbm"
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}
# Rows decoded and featurised at a time; feature validation needs about 0.8 GB per million rows.
BATCH_ROWS = 250_000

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


def raw_batches(path: Path, columns: list[str], rows: np.ndarray | None = None):
    """Stream record batches of a parquet file, optionally keeping only the given sorted row positions.

    Only the requested columns are read and at most one batch is decoded at a time: reading the
    whole file, provenance strings included, needs several GB for the training split.
    """
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=columns):
        start, offset = offset, offset + batch.num_rows
        if rows is not None:
            lo, hi = np.searchsorted(rows, [start, offset])
            batch = batch.take(rows[lo:hi] - start)
        if batch.num_rows:
            yield batch.to_pandas()


def load(split: str, data_dir: Path, sample: int | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Features and labels for a split; `sample` draws the same rows, in the same order, as
    DataFrame.sample(n=sample, random_state=42) on the whole file."""
    path = data_dir / f"{split}.parquet"
    rows = order = None
    if sample:
        total = pq.ParquetFile(path).metadata.num_rows
        picked = np.random.RandomState(42).choice(total, size=min(sample, total), replace=False)
        order = np.argsort(picked)
        rows = picked[order]

    parts, labels = [], []
    for frame in raw_batches(path, [*FEATURE_COLUMNS, TARGET_COLUMN], rows):
        labels.append(frame.pop(TARGET_COLUMN).map(CLASS_INDEX).to_numpy())
        features = build_features(frame)
        for col in CATEGORICAL:  # codes, not millions of Python strings
            features[col] = features[col].astype("category")
        parts.append(features)
    for col in CATEGORICAL:  # one category set for all batches, so concat keeps the dtype and copies once
        categories = sorted(set().union(*(part[col].cat.categories for part in parts)))
        categories = pd.Index(categories, dtype=parts[0][col].cat.categories.dtype)
        for part in parts:
            part[col] = part[col].cat.set_categories(categories)
    X = pd.concat(parts, ignore_index=True)
    del parts
    y = pd.Series(np.concatenate(labels), name=TARGET_COLUMN)
    if order is not None:  # batches arrive in file order; restore the sampled order
        restore = np.argsort(order)
        X, y = X.take(restore).reset_index(drop=True), y.take(restore).reset_index(drop=True)
    return X, y


def fix_categories(X_train: pd.DataFrame, *others: pd.DataFrame) -> dict[str, list[str]]:
    """Fix category values from training only; unseen codes elsewhere become NaN."""
    for col in CATEGORICAL:
        X_train[col] = X_train[col].astype("category")
        for X in others:
            X[col] = pd.Categorical(X[col], categories=X_train[col].cat.categories)
    return {col: X_train[col].cat.categories.tolist() for col in CATEGORICAL}


def base_params(class_weight: str = "balanced", n_estimators: int = 2000) -> dict:
    """Defaults; early stopping on validation picks the actual number of trees."""
    return dict(
        objective="multiclass", n_estimators=n_estimators, learning_rate=0.1, num_leaves=63,
        class_weight=None if class_weight == "none" else "balanced",
        random_state=42, n_jobs=-1, verbose=-1,
    )


def experiment_name(default: str = DEFAULT_EXPERIMENT) -> str:
    # MLflow reads MLFLOW_TRACKING_URI itself; the CI workflows also set the experiment name.
    return os.environ.get("MLFLOW_EXPERIMENT_NAME") or default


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


def timed_evaluation(y_true: pd.Series, predict_proba, X: pd.DataFrame) -> dict:
    """Score one split, timing the prediction call alone."""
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
        f"- Class weight: `{report['params']['class_weight']}`, training rows: {report['train_rows']:,}",
    ]
    if report.get("best_iteration") is not None:  # models without early stopping omit it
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


def evaluate_raw_test(python_model: mlflow.pyfunc.PythonModel, data_dir: Path) -> dict:
    """Score raw test records through the saved wrapper, exactly as the API will.

    The timing therefore includes building features from the raw records. Records are scored a
    batch at a time to bound memory; the prediction time is the sum over batches.
    """
    labels, probas, seconds = [], [], 0.0
    for frame in raw_batches(data_dir / "test.parquet", [*FEATURE_COLUMNS, TARGET_COLUMN]):
        labels.append(frame.pop(TARGET_COLUMN).map(CLASS_INDEX).to_numpy())
        started = time.perf_counter()
        probas.append(python_model.predict_proba(frame))
        seconds += time.perf_counter() - started
    proba = np.concatenate(probas)
    return {**evaluate(pd.Series(np.concatenate(labels)), proba.argmax(axis=1), proba), "predict_seconds": seconds}


def log_serving_model(python_model: mlflow.pyfunc.PythonModel, data_dir: Path) -> None:
    # Raw records as the API receives them; JSON integers arrive as int64.
    first = pq.ParquetFile(data_dir / "validation.parquet").iter_batches(batch_size=5, columns=list(FEATURE_COLUMNS))
    example = next(first).to_pandas().astype({"CRSDepTime": "int64", "CRSArrTime": "int64"})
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

        log_serving_model(python_model, args.data_dir)

    print_summary(evaluation, training_seconds)
    print(f"\nRun {run.info.run_id}; report written to {output_dir.resolve()}")
    return output_dir


if __name__ == "__main__":
    main()

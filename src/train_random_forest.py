"""Train a random forest delay-severity classifier, log it to MLflow and write a results report."""

import argparse
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from data.features import build_features
from data.schema import CLASS_NAMES
from utils import (
    evaluate_raw_test, experiment_name, fix_categories, flat_metrics, load, log_data_manifest,
    log_and_register, print_summary, timed_evaluation, write_report,
)

DEFAULT_EXPERIMENT = "flight-delay-random-forest"


def to_codes(X: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Scikit-learn forests need numbers: training categories become integer codes, unseen ones NaN."""
    X = X.copy()
    for col, cats in categories.items():
        codes = pd.Categorical(X[col], categories=cats).codes
        X[col] = np.where(codes < 0, np.nan, codes)
    return X


class DelayModel(mlflow.pyfunc.PythonModel):
    """Raw BTS records in, delay classes out: the same feature code at train and serve time."""

    def __init__(self, forest: RandomForestClassifier, categories: dict[str, list[str]]):
        self.forest = forest
        self.categories = categories  # learned from training records only

    def predict_proba(self, model_input: pd.DataFrame) -> np.ndarray:
        return self.forest.predict_proba(to_codes(build_features(model_input), self.categories))

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        return np.asarray(CLASS_NAMES)[self.predict_proba(model_input).argmax(axis=1)]


def base_params(class_weight: str = "balanced", n_estimators: int = 200) -> dict:
    """Defaults; leaf size and row subsampling keep the saved forest to a few hundred MB."""
    return dict(
        n_estimators=n_estimators, min_samples_leaf=100, max_features="sqrt", max_samples=0.5,
        class_weight=None if class_weight == "none" else "balanced",
        random_state=42, n_jobs=-1,
    )


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="Reports are written to OUTPUT_DIR/<run id>/.")
    parser.add_argument("--sample", type=int, default=1_000_000, help="Training rows to sample; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Also score the test split; use only for the final model.")
    parser.add_argument("--params-file", type=Path,
                        help="JSON of forest parameters, e.g. best_params.json from tune_random_forest.py.")
    args = parser.parse_args(argv)

    X_train, y_train = load("train", args.data_dir, args.sample)
    X_val, y_val = load("validation", args.data_dir)
    categories = fix_categories(X_train, X_val)
    X_train, X_val = to_codes(X_train, categories), to_codes(X_val, categories)

    params = base_params(args.class_weight, args.n_estimators)
    if args.params_file:
        params.update(json.loads(args.params_file.read_text()))

    mlflow.set_experiment(experiment_name(DEFAULT_EXPERIMENT))
    with mlflow.start_run() as run:
        mlflow.set_tag("model_type", "random_forest")
        mlflow.log_params({**params, "sample": args.sample, "train_rows": len(X_train)})
        if args.params_file:
            mlflow.log_artifact(str(args.params_file), "params")
        log_data_manifest(args.data_dir)

        model = RandomForestClassifier(**params)
        started = time.perf_counter()
        model.fit(X_train, y_train)
        training_seconds = time.perf_counter() - started
        mlflow.log_metrics({"training_seconds": training_seconds})

        python_model = DelayModel(model, categories)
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

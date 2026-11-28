"""Train a random forest delay-severity classifier, log it to MLflow and write a results report."""

import argparse
import json
import os
import time
from pathlib import Path

import mlflow
from sklearn.ensemble import RandomForestClassifier

from data.models import RandomForestDelayModel, to_codes
from evaluation import evaluate_raw_test, flat_metrics, print_summary, timed_evaluation, write_report
from registry import (
    DEFAULT_EXPERIMENT, experiment_name, log_and_register, log_data_manifest, log_feature_set,
)
from utils import DEFAULT_FEATURE_SET, prepare_training_data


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
    parser.add_argument("--feature-set", type=Path, default=DEFAULT_FEATURE_SET,
                        help="JSON listing the feature blocks, e.g. config/feature_set.json.")
    parser.add_argument("--sample", type=int, default=0,
                        help="Training rows to sample; 0 uses all.")
    parser.add_argument("--val-sample", type=int, default=0,
                        help="Validation rows to sample; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Also score the test split; use only for the final model.")
    parser.add_argument("--params-file", type=Path,
                        help="JSON of forest parameters, e.g. best_params.json from tune_random_forest.py.")
    args = parser.parse_args(argv)

    prepared = prepare_training_data(args.data_dir, args.sample, args.val_sample, args.feature_set)
    y_train, y_val, categories = prepared.y_train, prepared.y_val, prepared.categories
    X_train, X_val = to_codes(prepared.X_train, categories), to_codes(prepared.X_val, categories)

    params = base_params(args.class_weight, args.n_estimators)
    if args.params_file:
        params.update(json.loads(args.params_file.read_text()))

    commit = os.environ.get("COMMIT_SHA", "local")
    mlflow.set_experiment(experiment_name(DEFAULT_EXPERIMENT))
    with mlflow.start_run(run_name=f"random_forest-{commit[:7]}") as run:
        mlflow.set_tags({
            "model_type": "random_forest",
            "git_sha": commit,
            "trigger": os.environ.get("TRIGGER_REASON", "manual"),
        })
        mlflow.log_params({**params, "sample": args.sample, "train_rows": len(X_train)})
        if args.params_file:
            mlflow.log_artifact(str(args.params_file), "params")
        log_feature_set(prepared.engineer, X_train.columns)
        log_data_manifest(args.data_dir)

        model = RandomForestClassifier(**params)
        started = time.perf_counter()
        model.fit(X_train, y_train)
        training_seconds = time.perf_counter() - started
        mlflow.log_metrics({"training_seconds": training_seconds})

        python_model = RandomForestDelayModel(model, categories, prepared.engineer)
        evaluation = {"validation": timed_evaluation(y_val, model.predict_proba, X_val)}
        if args.evaluate_test:
            evaluation["test"] = evaluate_raw_test(python_model, args.data_dir)
        for split, result in evaluation.items():
            mlflow.log_metrics(flat_metrics(split, result))

        output_dir = args.output_dir / run.info.run_id
        write_report(output_dir, {
            "run_id": run.info.run_id,
            "params": params,
            "feature_set": prepared.engineer.to_config(),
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
"""Train a LightGBM delay-severity classifier, log it to MLflow and write a results report."""

import argparse
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import mlflow

from data.models import LightGBMDelayModel
from utils import (
    DEFAULT_EXPERIMENT, DEFAULT_FEATURE_SET, evaluate_raw_test, experiment_name, flat_metrics, log_and_register,
    log_data_manifest, log_feature_set, prepare_training_data, print_summary, timed_evaluation, write_report,
)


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
    parser.add_argument("--feature-set", type=Path, default=DEFAULT_FEATURE_SET,
                        help="JSON listing the feature blocks, e.g. config/feature_set.json.")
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

    prepared = prepare_training_data(args.data_dir, args.sample, args.val_sample, args.feature_set)
    X_train, y_train, X_val, y_val = prepared.X_train, prepared.y_train, prepared.X_val, prepared.y_val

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
        log_feature_set(prepared.engineer, X_train.columns)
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

        python_model = LightGBMDelayModel(model.booster_, prepared.categories, prepared.engineer)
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
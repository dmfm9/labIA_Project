"""Tune a random forest with Optuna on validation macro-F1 and log every trial to MLflow.

The test split is never read here. Train the final model with the result:
    python src/train_random_forest.py --params-file config/rando_forest_best_params.json --sample 0 --evaluate-test
"""

import argparse
import json
from pathlib import Path

import mlflow
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from data.models import to_codes
from train_random_forest import base_params
from registry import (DEFAULT_EXPERIMENT, experiment_name, log_feature_set)
from utils import DEFAULT_FEATURE_SET, prepare_training_data


def search_space(trial: optuna.Trial) -> dict:
    """Parameters with the most effect on tree size, decorrelation between trees and split quality."""
    return {
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 500, log=True),
        "max_features": trial.suggest_float("max_features", 0.2, 0.8),
        "max_samples": trial.suggest_float("max_samples", 0.3, 1.0),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
    }


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--feature-set", type=Path, default=DEFAULT_FEATURE_SET)
    parser.add_argument("--output", type=Path, default=Path("config/rando_forest_best_params.json"))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--sample", type=int, default=500_000, help="Training rows per trial; 0 uses all.")
    parser.add_argument("--val-sample", type=int, default=500_000, help="Validation rows per trial; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=100, help="Trees per trial.")
    args = parser.parse_args(argv)

    prepared = prepare_training_data(args.data_dir, args.sample, args.val_sample, args.feature_set)
    y_train, y_val = prepared.y_train, prepared.y_val
    X_train = to_codes(prepared.X_train, prepared.categories)
    X_val = to_codes(prepared.X_val, prepared.categories)

    def objective(trial: optuna.Trial) -> float:
        # A forest has no boosting rounds to report, so trials run to completion without pruning.
        params = {**base_params(args.class_weight, args.n_estimators), **search_space(trial)}
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(params)
            model = RandomForestClassifier(**params).fit(X_train, y_train)
            macro_f1 = f1_score(y_val, model.predict(X_val), average="macro")
            mlflow.log_metric("val_macro_f1", macro_f1)
        return macro_f1

    study = optuna.create_study(
        study_name="random-forest-macro-f1",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    mlflow.set_experiment(experiment_name(DEFAULT_EXPERIMENT))
    with mlflow.start_run(run_name=f"optuna-random-forest-{args.trials}-trials"):
        mlflow.set_tag("model_type", "random_forest")
        mlflow.log_params({
            "trials": args.trials, "sample": args.sample, "val_sample": args.val_sample,
            "class_weight": args.class_weight, "n_estimators": args.n_estimators, "sampler": "TPE(seed=42)",
        })
        log_feature_set(prepared.engineer, X_train.columns)
        study.optimize(objective, n_trials=args.trials)

        best = study.best_params
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(best, indent=2))

        mlflow.log_metric("best_val_macro_f1", study.best_value)
        mlflow.log_artifact(str(args.output))
        trials_csv = args.output.with_name(args.output.stem.replace("_best_params", "") + "_trials.csv")
        study.trials_dataframe().to_csv(trials_csv, index=False)
        mlflow.log_artifact(str(trials_csv))

    print(f"\nBest validation macro-F1 {study.best_value:.4f} (trial {study.best_trial.number})")
    for key, value in best.items():
        print(f"  {key:<18}{value}")
    print(f"Parameters written to {args.output.resolve()}")
    return args.output


if __name__ == "__main__":
    main()
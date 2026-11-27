"""Tune a random forest with Optuna on validation macro-F1 and log every trial to MLflow.

The test split is never read here. Train the final model with the result:
    python src/train_random_forest.py --params-file outputs/tuning/random_forest/best_params.json --sample 0 --evaluate-test
"""

import argparse
import json
import warnings
from pathlib import Path

import mlflow
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from train_lightgbm import experiment_name, fix_categories, load
from train_random_forest import DEFAULT_EXPERIMENT, base_params, to_codes
from tune_lightgbm import STARTUP_TRIALS, add_stopping_arguments, run_study


def tree_steps(n_estimators: int, step: int) -> list[int]:
    """Forest sizes at which a trial is scored: every `step` trees, always ending at the full size."""
    return [*range(step, n_estimators, step), n_estimators] if step else [n_estimators]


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
    parser.add_argument("--output", type=Path, default=Path("outputs/tuning/random_forest/best_params.json"))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--sample", type=int, default=500_000, help="Training rows per trial; 0 uses all.")
    parser.add_argument("--val-sample", type=int, default=500_000, help="Validation rows per trial; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=100, help="Trees per trial.")
    parser.add_argument("--prune-step", type=int, default=25,
                        help="Score each trial every this many trees so weak ones can be pruned; 0 disables.")
    add_stopping_arguments(parser)
    args = parser.parse_args(argv)

    X_train, y_train = load("train", args.data_dir, args.sample)
    X_val, y_val = load("validation", args.data_dir, args.val_sample)
    categories = fix_categories(X_train, X_val)
    X_train, X_val = to_codes(X_train, categories), to_codes(X_val, categories)

    def objective(trial: optuna.Trial) -> float:
        params = {**base_params(args.class_weight, args.n_estimators), **search_space(trial)}
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(params)
            # Grown a step of trees at a time; warm starts draw the same tree seeds as a single fit,
            # so a trial that runs to the end gives exactly the forest it would have without pruning.
            model = RandomForestClassifier(**params, warm_start=True)
            try:
                for n_trees in tree_steps(args.n_estimators, args.prune_step):
                    with warnings.catch_warnings():
                        # The warning concerns refitting on different data; every step uses the same rows.
                        warnings.filterwarnings("ignore", "class_weight presets", UserWarning)
                        model.set_params(n_estimators=n_trees).fit(X_train, y_train)
                    macro_f1 = f1_score(y_val, model.predict(X_val), average="macro")
                    if n_trees < args.n_estimators:
                        trial.report(macro_f1, n_trees)
                        if trial.should_prune():
                            raise optuna.TrialPruned()
            except optuna.TrialPruned:
                mlflow.set_tags({"state": "pruned", "pruned_at_trees": n_trees})
                raise
            mlflow.log_metric("val_macro_f1", macro_f1)
            mlflow.set_tag("state", "complete")
        return macro_f1

    study = optuna.create_study(
        study_name="random-forest-macro-f1",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=STARTUP_TRIALS),
        # A forest's macro-F1 with its first trees ranks trials well, so weak ones stop at the first step.
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
    )

    mlflow.set_experiment(experiment_name(DEFAULT_EXPERIMENT))
    with mlflow.start_run(run_name=f"optuna-random-forest-{args.trials}-trials"):
        mlflow.set_tag("model_type", "random_forest")
        mlflow.log_params({
            "trials": args.trials, "sample": args.sample, "val_sample": args.val_sample,
            "class_weight": args.class_weight, "n_estimators": args.n_estimators, "sampler": "TPE(seed=42)",
            "pruner": "Median(5, 0)", "prune_step": args.prune_step,
            "patience": args.patience, "min_improvement": args.min_improvement,
        })
        pruned = run_study(study, objective, args)

        best = study.best_params
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(best, indent=2))

        mlflow.log_artifact(str(args.output))
        trials_csv = args.output.with_name("trials.csv")
        study.trials_dataframe().to_csv(trials_csv, index=False)
        mlflow.log_artifact(str(trials_csv))

    print(f"\nBest validation macro-F1 {study.best_value:.4f} (trial {study.best_trial.number}); "
          f"{pruned} of {len(study.trials)} trials pruned")
    for key, value in best.items():
        print(f"  {key:<18}{value}")
    print(f"Parameters written to {args.output.resolve()}")
    return args.output


if __name__ == "__main__":
    main()

"""Tune XGBoost with Optuna on validation macro-F1 and log every trial to MLflow.

The test split is never read here. Train the final model with the result:
    python src/train_xgboost.py --params-file config/xgboost_best_params.json --sample 0 --evaluate-test
"""

import argparse
import json
from pathlib import Path

import mlflow
import optuna
import xgboost as xgb
from sklearn.metrics import f1_score

from train_xgboost import base_params, sample_weights
from utils import DEFAULT_EXPERIMENT, DEFAULT_FEATURE_SET, experiment_name, log_feature_set, prepare_training_data


def search_space(trial: optuna.Trial) -> dict:
    """Parameters with the most effect on tree complexity, learning speed and regularisation."""
    return {
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        # Floor of 0.05 with --n-estimators bounds the length of a single trial.
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.3, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


class PruningCallback(xgb.callback.TrainingCallback):
    """Report validation log-loss during boosting so the pruner can stop weak trials early."""

    def __init__(self, trial: optuna.Trial, every: int = 10):
        self.trial = trial
        self.every = every

    def after_iteration(self, model, epoch: int, evals_log: dict) -> bool:
        if epoch % self.every:
            return False
        self.trial.report(-evals_log["validation_0"]["mlogloss"][-1], epoch)  # negated: the study maximises
        if self.trial.should_prune():
            raise optuna.TrialPruned()
        return False


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--feature-set", type=Path, default=DEFAULT_FEATURE_SET)
    parser.add_argument("--output", type=Path, default=Path("config/xgboost_best_params.json"))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--sample", type=int, default=500_000, help="Training rows per trial; 0 uses all.")
    parser.add_argument("--val-sample", type=int, default=500_000, help="Validation rows per trial; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=800, help="Upper bound on trees per trial.")
    args = parser.parse_args(argv)

    prepared = prepare_training_data(args.data_dir, args.sample, args.val_sample, args.feature_set)
    X_train, y_train, X_val, y_val = prepared.X_train, prepared.y_train, prepared.X_val, prepared.y_val
    weights = sample_weights(y_train, args.class_weight)

    def objective(trial: optuna.Trial) -> float:
        params = {**base_params(args.n_estimators), **search_space(trial)}
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params({**params, "class_weight": args.class_weight})
            model = xgb.XGBClassifier(**params, callbacks=[PruningCallback(trial)])
            try:
                model.fit(X_train, y_train, sample_weight=weights, eval_set=[(X_val, y_val)], verbose=False)
            except optuna.TrialPruned:
                mlflow.set_tag("state", "pruned")
                raise
            macro_f1 = f1_score(y_val, model.predict(X_val), average="macro")
            best_iteration = model.best_iteration + 1
            trial.set_user_attr("best_iteration", best_iteration)
            mlflow.log_metrics({"val_macro_f1": macro_f1, "best_iteration": best_iteration})
            mlflow.set_tag("state", "complete")
        return macro_f1

    study = optuna.create_study(
        study_name="xgboost-macro-f1",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=50),
    )

    mlflow.set_experiment(experiment_name(DEFAULT_EXPERIMENT))
    with mlflow.start_run(run_name=f"optuna-xgboost-{args.trials}-trials"):
        mlflow.set_tag("model_type", "xgboost")
        mlflow.log_params({
            "trials": args.trials, "sample": args.sample, "val_sample": args.val_sample,
            "class_weight": args.class_weight, "sampler": "TPE(seed=42)", "pruner": "Median(5, 50)",
        })
        log_feature_set(prepared.engineer, X_train.columns)
        study.optimize(objective, n_trials=args.trials)

        best = study.best_params
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(best, indent=2))

        pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        mlflow.log_metrics({"best_val_macro_f1": study.best_value, "pruned_trials": pruned})
        mlflow.log_artifact(str(args.output))
        trials_csv = args.output.with_name(args.output.stem.replace("_best_params", "") + "_trials.csv")
        study.trials_dataframe().to_csv(trials_csv, index=False)
        mlflow.log_artifact(str(trials_csv))

    print(f"\nBest validation macro-F1 {study.best_value:.4f} (trial {study.best_trial.number}, "
          f"{study.best_trial.user_attrs['best_iteration']} trees); {pruned} of {args.trials} trials pruned")
    for key, value in best.items():
        print(f"  {key:<18}{value}")
    print(f"Parameters written to {args.output.resolve()}")
    return args.output


if __name__ == "__main__":
    main()
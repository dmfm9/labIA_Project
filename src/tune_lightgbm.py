"""Tune LightGBM with Optuna on validation macro-F1 and log every trial to MLflow.

The test split is never read here. Train the final model with the result:
    python src/train_lightgbm.py --params-file outputs/tuning/lightgbm/best_params.json --sample 0 --evaluate-test
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import mlflow
import optuna
from sklearn.metrics import f1_score

from train_lightgbm import base_params, experiment_name, fix_categories, load

STARTUP_TRIALS = 10  # TPE's default: random trials before it models the search space


class StopWhenStalled:
    """Stop the study once `patience` trials after the random start-up fail to beat the best value
    by more than `min_delta`. Pruned trials count as not improving."""

    def __init__(self, patience: int, min_delta: float = 0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.stalled = None, 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state == optuna.trial.TrialState.COMPLETE and (
            self.best is None or trial.value > self.best + self.min_delta
        ):
            self.best, self.stalled = trial.value, 0
        elif trial.number >= STARTUP_TRIALS:
            self.stalled += 1
        if self.patience and self.stalled >= self.patience:
            study.stop()


def add_stopping_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--patience", type=int, default=10,
                        help="Stop after this many trials past the random start-up without improvement; 0 disables.")
    parser.add_argument("--min-improvement", type=float, default=0.001,
                        help="Validation macro-F1 gain that counts as an improvement.")


def run_study(study: optuna.Study, objective, args: argparse.Namespace) -> int:
    """Optimise until --trials or a stall; returns the number of pruned trials."""
    study.optimize(
        objective, n_trials=args.trials, callbacks=[StopWhenStalled(args.patience, args.min_improvement)],
        gc_after_trial=True,  # frees each trial's model before the next one is built
    )
    pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    mlflow.log_metrics({"best_val_macro_f1": study.best_value, "pruned_trials": pruned,
                        "trials_run": len(study.trials)})
    mlflow.set_tag("stopped_early", len(study.trials) < args.trials)
    return pruned


def search_space(trial: optuna.Trial) -> dict:
    """Parameters with the most effect on tree complexity, learning speed and regularisation."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        # Floor of 0.05 with --n-estimators bounds the length of a single trial.
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.3, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 500, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def pruning_callback(trial: optuna.Trial, every: int = 10):
    """Report validation log-loss during boosting so the pruner can stop weak trials early."""
    def callback(env: lgb.callback.CallbackEnv) -> None:
        if env.iteration % every:
            return
        trial.report(-env.evaluation_result_list[0][2], env.iteration)  # negated: the study maximises
        if trial.should_prune():
            raise optuna.TrialPruned()
    return callback


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--output", type=Path, default=Path("outputs/tuning/lightgbm/best_params.json"))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--sample", type=int, default=500_000, help="Training rows per trial; 0 uses all.")
    parser.add_argument("--val-sample", type=int, default=500_000, help="Validation rows per trial; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=800, help="Upper bound on trees per trial.")
    add_stopping_arguments(parser)
    args = parser.parse_args(argv)

    X_train, y_train = load("train", args.data_dir, args.sample)
    X_val, y_val = load("validation", args.data_dir, args.val_sample)
    fix_categories(X_train, X_val)

    def objective(trial: optuna.Trial) -> float:
        params = {**base_params(args.class_weight, args.n_estimators), **search_space(trial)}
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(params)
            model = lgb.LGBMClassifier(**params)
            try:
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(30, verbose=False), pruning_callback(trial)],
                )
            except optuna.TrialPruned:
                mlflow.set_tag("state", "pruned")
                raise
            macro_f1 = f1_score(y_val, model.predict(X_val), average="macro")
            trial.set_user_attr("best_iteration", model.best_iteration_)
            mlflow.log_metrics({"val_macro_f1": macro_f1, "best_iteration": model.best_iteration_})
            mlflow.set_tag("state", "complete")
        return macro_f1

    study = optuna.create_study(
        study_name="lightgbm-macro-f1",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=STARTUP_TRIALS),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=50),
    )

    mlflow.set_experiment(experiment_name())
    with mlflow.start_run(run_name=f"optuna-{args.trials}-trials"):
        mlflow.log_params({
            "trials": args.trials, "sample": args.sample, "val_sample": args.val_sample,
            "class_weight": args.class_weight, "sampler": "TPE(seed=42)", "pruner": "Median(5, 50)",
            "patience": args.patience, "min_improvement": args.min_improvement,
        })
        pruned = run_study(study, objective, args)

        best = {**study.best_params, "subsample_freq": 1}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(best, indent=2))

        mlflow.log_artifact(str(args.output))
        trials_csv = args.output.with_name("trials.csv")
        study.trials_dataframe().to_csv(trials_csv, index=False)
        mlflow.log_artifact(str(trials_csv))

    print(f"\nBest validation macro-F1 {study.best_value:.4f} (trial {study.best_trial.number}, "
          f"{study.best_trial.user_attrs['best_iteration']} trees); {pruned} of {len(study.trials)} trials pruned")
    for key, value in best.items():
        print(f"  {key:<18}{value}")
    print(f"Parameters written to {args.output.resolve()}")
    return args.output


if __name__ == "__main__":
    main()

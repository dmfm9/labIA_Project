"""Tune LightGBM with Optuna on time-split CV macro-F1 and log every trial to MLflow.

The test split is never read here. Train the final model with the result:
    python src/train_lightgbm.py --params-file config/lightgbm_best_params.json --sample 0 --evaluate-test
"""

import argparse
import json
from pathlib import Path

import mlflow
import optuna

from labIA_Project.feature_analysis.cv import CV_EXPERIMENT, cross_validate, load_frame
from train_lightgbm import base_params
from utils import experiment_name


def search_space(trial: optuna.Trial) -> dict:
    """Parameters with the most effect on tree complexity, learning speed and regularisation."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.3, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 500, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--output", type=Path, default=Path("config/lightgbm_best_params.json"))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--sample", type=int, default=1_000_000, help="Training rows per fold; 0 uses all.")
    parser.add_argument("--val-sample", type=int, default=500_000, help="Validation rows per fold; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=800, help="Upper bound on trees per fold.")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    frame, dates = load_frame(args.data_dir)
    mlflow.set_experiment(experiment_name(CV_EXPERIMENT))

    def objective(trial: optuna.Trial) -> float:
        params = {**base_params(args.class_weight, args.n_estimators), **search_space(trial)}
        report = cross_validate(
            frame=frame,
            dates=dates,
            feature_set="final",
            params=params,
            sample=args.sample,
            val_sample=args.val_sample,
            seed=args.seed,
            run_name=f"trial-{trial.number}",
        )
        summary = report["summary"]
        trial.set_user_attr("cv_run_id", report["run_id"])
        trial.set_user_attr("macro_f1_std", summary["macro_f1"]["std"])
        trial.set_user_attr("recall_severe_delay", summary["recall_severe_delay"]["mean"])
        trial.set_user_attr("log_loss", summary["log_loss"]["mean"])
        trial.set_user_attr("best_iteration_max", max(f["best_iteration"] for f in report["folds"]))
        return summary["macro_f1"]["mean"]

    study = optuna.create_study(
        study_name="lightgbm-cv-macro-f1",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )
    with mlflow.start_run(run_name=f"optuna-cv-{args.trials}-trials"):
        mlflow.set_tags({"model_type": "lightgbm", "feature_set": "final", "cv": "expanding_window"})
        mlflow.log_params({
            "trials": args.trials, "sample": args.sample, "val_sample": args.val_sample, "seed": args.seed,
            "class_weight": args.class_weight, "n_estimators_cap": args.n_estimators,
            "sampler": f"TPE(seed={args.seed})", "objective": "cv macro_f1 mean",
        })
        study.optimize(objective, n_trials=args.trials)

        best = {**study.best_params, "subsample_freq": 1}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(best, indent=2) + "\n")

        trials_csv = args.output.with_name(args.output.stem.replace("_best_params", "") + "_trials.csv")
        study.trials_dataframe().to_csv(trials_csv, index=False)
        mlflow.log_metric("best_cv_macro_f1", study.best_value)
        mlflow.log_artifact(str(args.output))
        mlflow.log_artifact(str(trials_csv))

    print(f"\nBest CV macro-F1 {study.best_value:.4f} ± {study.best_trial.user_attrs['macro_f1_std']:.4f} "
          f"(trial {study.best_trial.number}, severe recall {study.best_trial.user_attrs['recall_severe_delay']:.4f})")
    for key, value in best.items():
        print(f"  {key:<18}{value}")
    print(f"Parameters written to {args.output.resolve()}; trials in {trials_csv.resolve()}")
    return args.output


if __name__ == "__main__":
    main()
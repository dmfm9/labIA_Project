"""Tune XGBoost with Optuna on time-split CV macro-F1."""

import argparse
import json
from pathlib import Path

import mlflow
import optuna

from cv import CV_EXPERIMENT, cross_validate, load_frame
from train_xgboost import base_params
from registry import experiment_name


def search_space(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.3, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--output", type=Path, default=Path("config/xgboost_best_params.json"))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--sample", type=int, default=1_000_000)
    parser.add_argument("--val-sample", type=int, default=500_000)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=800)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    frame, dates = load_frame(args.data_dir)
    mlflow.set_experiment(experiment_name(CV_EXPERIMENT))

    def objective(trial: optuna.Trial) -> float:
        params = {**base_params(args.n_estimators), **search_space(trial)}
        report = cross_validate(
            frame=frame, dates=dates, feature_set="final", params=params,
            sample=args.sample, val_sample=args.val_sample, seed=args.seed,
            run_name=f"trial-{trial.number}", model_type="xgboost", class_weight=args.class_weight,
        )
        s = report["summary"]
        trial.set_user_attr("cv_run_id", report["run_id"])
        trial.set_user_attr("macro_f1_std", s["macro_f1"]["std"])
        trial.set_user_attr("recall_severe_delay", s["recall_severe_delay"]["mean"])
        trial.set_user_attr("log_loss", s["log_loss"]["mean"])
        trial.set_user_attr("best_iteration_max", max(f["best_iteration"] for f in report["folds"]))
        return s["macro_f1"]["mean"]

    study = optuna.create_study(
        study_name="xgboost-cv-macro-f1", direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )
    with mlflow.start_run(run_name=f"optuna-cv-xgboost-{args.trials}-trials"):
        mlflow.set_tags({"model_type": "xgboost", "feature_set": "final", "cv": "expanding_window"})
        mlflow.log_params({
            "trials": args.trials, "sample": args.sample, "val_sample": args.val_sample,
            "seed": args.seed, "class_weight": args.class_weight,
            "n_estimators_cap": args.n_estimators, "sampler": f"TPE(seed={args.seed})",
            "objective": "cv macro_f1 mean",
        })
        study.optimize(objective, n_trials=args.trials)

        best = study.best_params
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(best, indent=2) + "\n")
        trials_csv = args.output.with_name(args.output.stem.replace("_best_params", "") + "_trials.csv")
        study.trials_dataframe().to_csv(trials_csv, index=False)
        mlflow.log_metric("best_cv_macro_f1", study.best_value)
        mlflow.log_artifact(str(args.output))
        mlflow.log_artifact(str(trials_csv))

    t = study.best_trial
    print(f"\nBest CV macro-F1 {study.best_value:.4f} ± {t.user_attrs['macro_f1_std']:.4f} "
          f"(trial {t.number}, best_iteration_max {t.user_attrs['best_iteration_max']}/{args.n_estimators})")
    print(f"Parameters written to {args.output.resolve()}")
    return args.output


if __name__ == "__main__":
    main()
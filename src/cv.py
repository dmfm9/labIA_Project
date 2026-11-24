"""Expanding-window time-split cross-validation for the flight-delay models.

Reads train.parquet + validation.parquet only (never test.parquet) and slices them by
FlightDate into chronological folds. Everything that is learned (categories, class
weights, route medians) is fitted on each fold's training rows alone.

    python src/cv.py --feature-set baseline --sample 1000000 --val-sample 500000
    python src/cv.py --params-file config/lightgbm_best_params.json
"""

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data.feature_engineer import FeatureEngineer
from data.schema import DEFAULT_TEST_START, FEATURE_COLUMNS, TARGET_COLUMN
from train_lightgbm import base_params
from utils import CLASS_INDEX, evaluate, experiment_name, fix_categories

CV_EXPERIMENT = "flight-delay-cv"
TRAIN_START = pd.Timestamp("2022-01-01")
TEST_START = pd.Timestamp(DEFAULT_TEST_START)  # the CV must never reach this date


@dataclass(frozen=True)
class Fold:
    name: str
    val_start: pd.Timestamp
    val_end: pd.Timestamp  # exclusive


FOLDS = (
    Fold("winter", pd.Timestamp("2023-01-01"), pd.Timestamp("2023-04-01")),
    Fold("spring", pd.Timestamp("2023-04-01"), pd.Timestamp("2023-07-01")),
    Fold("summer", pd.Timestamp("2023-07-01"), pd.Timestamp("2023-10-01")),
)

# Metrics summarised across folds: name -> extractor from utils.evaluate() output.
METRICS = {
    "macro_f1": lambda r: r["macro_f1"],
    "recall_severe_delay": lambda r: r["per_class"]["severe_delay"]["recall"],
    "balanced_accuracy": lambda r: r["balanced_accuracy"],
    "quadratic_kappa": lambda r: r["quadratic_kappa"],
    "log_loss": lambda r: r["log_loss"],
    "precision_severe_delay": lambda r: r["per_class"]["severe_delay"]["precision"],
    "roc_auc": lambda r: r["roc_auc"],
}


#  Feature sets 

FeatureFn = Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]


FEATURE_SET_CONFIG = Path(__file__).resolve().parents[1] / "config" / "feature_set.json"


def engineered_features(blocks: tuple[str, ...] = (), stateful: tuple[str, ...] = ()) -> FeatureFn:
    """Same code path as serving: a FeatureEngineer fitted on the fold's training rows only."""
    def make(train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        engineer = FeatureEngineer(blocks=blocks, stateful=stateful)
        X_train = engineer.fit_features(train.loc[:, list(FEATURE_COLUMNS)])
        X_val = engineer.features(val.loc[:, list(FEATURE_COLUMNS)])
        fix_categories(X_train, X_val)  # categories come from the fold's training rows only
        return X_train, X_val
    return make


def configured_features(train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The feature set pinned in config/feature_set.json, i.e. exactly what production uses."""
    engineer = FeatureEngineer.from_config(FEATURE_SET_CONFIG)
    return engineered_features(engineer.blocks, engineer.stateful)(train, val)


# Ablation candidates. Dropped after evaluation (kept in MLflow and in the report, not here):
# geometry (gain within noise), traffic and delay_rate (no gain over route).
FEATURE_SETS: dict[str, FeatureFn] = {
    "baseline": engineered_features(),
    "calendar": engineered_features(("calendar",)),
    "day_of_month": engineered_features(("day_of_month",)),
    "holidays": engineered_features(("holidays",)),
    "geometry": engineered_features(("geometry",)),
    "stateless_all": engineered_features(("calendar", "geometry")),
    "calendar_route": engineered_features(("calendar",), ("route",)),
    "plus_route": engineered_features(("calendar", "geometry"), ("route",)),
    "final": configured_features,
}


#  Data 

def load_frame(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Raw train + validation rows and their parsed dates. The test split is never read."""
    columns = [*FEATURE_COLUMNS, TARGET_COLUMN]
    parts = [pq.read_table(Path(data_dir) / f"{name}.parquet", columns=columns).to_pandas()
             for name in ("train", "validation")]
    frame = pd.concat(parts, ignore_index=True)
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d")
    if dates.max() >= TEST_START:
        raise ValueError(f"Found flights on or after {TEST_START:%Y-%m-%d}; the test period must stay untouched.")
    return frame, dates


def subsample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return frame.sample(n=n, random_state=seed) if n and n < len(frame) else frame


#  One fold 

def run_fold(frame, dates, fold: Fold, params: dict, make_features: FeatureFn,
             sample: int, val_sample: int, seed: int = 42) -> dict:
    train = frame[(dates >= TRAIN_START) & (dates < fold.val_start)]
    val = frame[(dates >= fold.val_start) & (dates < fold.val_end)]
    if train.empty or val.empty:
        raise ValueError(f"Fold {fold.name} has an empty train or validation period.")
    train, val = subsample(train, sample, seed), subsample(val, val_sample, seed)

    X_train, X_val = make_features(train, val)
    y_train = train[TARGET_COLUMN].map(CLASS_INDEX)
    y_val = val[TARGET_COLUMN].map(CLASS_INDEX)

    model = lgb.LGBMClassifier(**params)
    started = time.perf_counter()
    # Early stopping on the fold's own validation is slightly optimistic, equally for every candidate.
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(30, verbose=False)])
    seconds = time.perf_counter() - started

    proba = model.predict_proba(X_val)
    return {
        "fold": fold.name,
        "train_rows": len(train), "val_rows": len(val),
        "train_max_date": str(train["FlightDate"].max()), "val_min_date": str(val["FlightDate"].min()),
        "best_iteration": int(model.best_iteration_), "training_seconds": seconds,
        "evaluation": evaluate(y_val, proba.argmax(axis=1), proba),
    }


def summarize(results: list[dict]) -> dict:
    """Mean, std, worst fold and per-fold values for every tracked metric."""
    summary = {}
    for name, extract in METRICS.items():
        values = np.array([extract(r["evaluation"]) for r in results], dtype=float)
        worst = values.max() if name == "log_loss" else values.min()
        summary[name] = {"mean": float(values.mean()), "std": float(values.std()),
                         "worst": float(worst), "folds": values.tolist()}
    return summary


def print_summary(feature_set: str, results: list[dict], summary: dict) -> None:
    print(f"\nTime-split CV, feature set '{feature_set}'")
    print(f"  {'fold':<10}{'train rows':>12}{'val rows':>12}{'macro-F1':>10}{'severe rec.':>13}{'severe prec.':>14}{'log-loss':>10}")
    for r in results:
        e = r["evaluation"]
        print(f"  {r['fold']:<10}{r['train_rows']:>12,}{r['val_rows']:>12,}{e['macro_f1']:>10.4f}"
              f"{e['per_class']['severe_delay']['recall']:>13.4f}{e['per_class']['severe_delay']['precision']:>14.4f}{e['log_loss']:>10.4f}")
    for name in ("macro_f1", "recall_severe_delay"):
        s = summary[name]
        print(f"  {name}: mean {s['mean']:.4f} ± {s['std']:.4f} (worst fold {s['worst']:.4f})")


#  Cross-validation of one feature set 

def cross_validate(
    frame,
    dates,
    feature_set: str,
    params: dict,
    sample: int,
    val_sample: int,
    seed: int = 42,
    params_file: Path | None = None,
    make_features: FeatureFn | None = None,
    run_name: str | None = None
) -> dict:
    """Run every fold for one feature set and log it to MLflow."""

    if make_features is None:
        make_features = FEATURE_SETS[feature_set]

    with mlflow.start_run(run_name=run_name or f"cv-{feature_set}", nested=True) as parent:
        mlflow.set_tags({
            "model_type": "lightgbm",
            "cv": "expanding_window",
            "feature_set": feature_set,
        })

        mlflow.log_params({
            **params,
            "sample": sample,
            "val_sample": val_sample,
            "seed": seed,
            "folds": ",".join(
                f"{f.name}:{f.val_start:%Y-%m-%d}..{f.val_end:%Y-%m-%d}"
                for f in FOLDS
            ),
        })

        if params_file:
            mlflow.log_artifact(str(params_file), "params")

        results = []

        for fold in FOLDS:
            result = run_fold(
                frame, dates, fold, params,
                make_features, sample, val_sample, seed
            )
            results.append(result)

            with mlflow.start_run(run_name=f"fold-{fold.name}", nested=True):
                mlflow.set_tag("fold", fold.name)

                mlflow.log_params({
                    "train_rows": result["train_rows"],
                    "val_rows": result["val_rows"],
                    "val_start": f"{fold.val_start:%Y-%m-%d}",
                    "val_end": f"{fold.val_end:%Y-%m-%d}",
                })

                mlflow.log_metrics({
                    name: extract(result["evaluation"])
                    for name, extract in METRICS.items()
                } | {
                    "best_iteration": result["best_iteration"],
                    "training_seconds": result["training_seconds"],
                })

        summary = summarize(results)

        for name, s in summary.items():
            mlflow.log_metrics({
                f"cv_{name}_mean": s["mean"],
                f"cv_{name}_std": s["std"],
                f"cv_{name}_worst": s["worst"],
            })

        report = {
            "run_id": parent.info.run_id,
            "feature_set": feature_set,
            "summary": summary,
            "folds": results,
        }

        mlflow.log_dict(
            json.loads(json.dumps(report, default=float)),
            "cv_report.json",
        )

    return report


def cv_params(class_weight: str, n_estimators: int, params_file: Path | None) -> dict:
    params = base_params(class_weight, n_estimators)
    if params_file:
        params.update(json.loads(params_file.read_text()))
    return params


#  Command line 

def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="baseline")
    parser.add_argument("--sample", type=int, default=1_000_000, help="Training rows per fold; 0 uses all.")
    parser.add_argument("--val-sample", type=int, default=500_000, help="Validation rows per fold; 0 uses all.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=800)
    parser.add_argument("--params-file", type=Path, help="JSON of LightGBM parameters.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    params = cv_params(args.class_weight, args.n_estimators, args.params_file)
    frame, dates = load_frame(args.data_dir)
    mlflow.set_experiment(experiment_name(CV_EXPERIMENT))
    report = cross_validate(frame, dates, args.feature_set, params, args.sample, args.val_sample,
                            args.seed, args.params_file)
    print_summary(args.feature_set, report["folds"], report["summary"])
    return report


if __name__ == "__main__":
    main()
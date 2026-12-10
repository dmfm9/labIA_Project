
"""Expanding-window time-split cross-validation for the flight-delay models.

Reads train.parquet + validation.parquet only (never test.parquet) and splits them by
FlightDate into chronological folds. All learned components (categories, class
weights, route medians) are fitted using each fold's training rows only.

    python feature_analysis/cv.py --feature-set baseline --sample 1000000 --val-sample 500000
    python feature_analysis/cv.py --params-file config/lightgbm_best_params.json

In addition to MLflow, the report is also saved to docs/feature_analysis/cv/<feature_set>/.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# Allows the script to run from feature_analysis/ without installing the project:
# cv.py and ablation.py depend on modules located in src/ (train_lightgbm, utils, data.*).
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data.feature_engineer import FeatureEngineer
from data.schema import DEFAULT_TEST_START, FEATURE_COLUMNS, TARGET_COLUMN
from train_lightgbm import base_params
import xgboost as xgb
from train_xgboost import base_params as xgb_base_params, sample_weights
from evaluation import CLASS_INDEX, evaluate
from registry import experiment_name
from utils import fix_categories

CV_EXPERIMENT = "flight-delay-cv"
TRAIN_START = pd.Timestamp("2022-01-01")
TEST_START = pd.Timestamp(DEFAULT_TEST_START)  # Cross-validation must never reach this date
MODELS = ("lightgbm", "xgboost")

def fit_fold_model(model_type, params, class_weight, X_train, y_train, X_val, y_val):
    """Treina um fold. Devolve (modelo, nº de árvores mantidas)."""
    if model_type == "lightgbm":
        model = lgb.LGBMClassifier(**params)  # class_weight já vem em params
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
        return model, int(model.best_iteration_)
    model = xgb.XGBClassifier(**params)  
    model.fit(X_train, y_train, sample_weight=sample_weights(y_train, class_weight),
              eval_set=[(X_val, y_val)], verbose=False)
    return model, int(model.best_iteration) + 1  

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


# Metrics summarized across folds: name -> extractor from utils.evaluate() output.
METRICS = {
    "macro_f1": lambda r: r["macro_f1"],
    "recall_severe_delay": lambda r: r["per_class"]["severe_delay"]["recall"],
    "balanced_accuracy": lambda r: r["balanced_accuracy"],
    "quadratic_kappa": lambda r: r["quadratic_kappa"],
    "log_loss": lambda r: r["log_loss"],
    "precision_severe_delay": lambda r: r["per_class"]["severe_delay"]["precision"],
    "roc_auc": lambda r: r["roc_auc"],
}


# Feature sets

FeatureFn = Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]


FEATURE_SET_CONFIG = Path(__file__).resolve().parents[1] / "config" / "feature_set.json"


def engineered_features(blocks: tuple[str, ...] = (), stateful: tuple[str, ...] = ()) -> FeatureFn:
    """Uses the same code path as serving: a FeatureEngineer fitted only on the fold's training rows."""
    def make(train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        engineer = FeatureEngineer(blocks=blocks, stateful=stateful)
        X_train = engineer.fit_features(train.loc[:, list(FEATURE_COLUMNS)])
        X_val = engineer.features(val.loc[:, list(FEATURE_COLUMNS)])
        fix_categories(X_train, X_val)  # Categories are derived only from the fold's training rows
        return X_train, X_val
    return make


def configured_features(train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Uses the feature set specified in config/feature_set.json, exactly as in production."""
    engineer = FeatureEngineer.from_config(FEATURE_SET_CONFIG)
    return engineered_features(engineer.blocks, engineer.stateful)(train, val)


# Ablation candidates. Excluded after evaluation (retained in MLflow and the report, not here):
# geometry (gain within noise), traffic and delay_rate (no improvement over route).
ARRIVAL_COLUMNS = ["arrival_minutes", "arrival_sin", "arrival_cos"]


def without(columns: list[str], make: FeatureFn) -> FeatureFn:
    """Mesmas features que `make`, removendo as colunas indicadas."""
    def wrapped(train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        X_train, X_val = make(train, val)
        return X_train.drop(columns=columns), X_val.drop(columns=columns)
    return wrapped


# Ablation candidates. Excluded after evaluation (retained in MLflow and the report, not here):
# geometry (gain within noise), traffic and delay_rate (no improvement over route).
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
    "final_no_arrival": without(ARRIVAL_COLUMNS, configured_features),
}


# Data

def load_frame(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Loads raw training and validation rows and parses their dates. The test split is never read."""
    columns = [*FEATURE_COLUMNS, TARGET_COLUMN]
    parts = [pq.read_table(Path(data_dir) / f"{name}.parquet", columns=columns).to_pandas()
             for name in ("train", "validation")]
    frame = pd.concat(parts, ignore_index=True)
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d")
    if dates.max() >= TEST_START:
        raise ValueError(f"Found flights on or after {TEST_START:%Y-%m-%d}; the test period must remain untouched.")
    return frame, dates


def subsample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return frame.sample(n=n, random_state=seed) if n and n < len(frame) else frame


# One fold

def run_fold(frame, dates, fold: Fold, params: dict, make_features: FeatureFn,
             sample: int, val_sample: int, seed: int = 42,
             model_type: str = "lightgbm", class_weight: str = "balanced") -> dict:
    train = frame[(dates >= TRAIN_START) & (dates < fold.val_start)]
    val = frame[(dates >= fold.val_start) & (dates < fold.val_end)]
    if train.empty or val.empty:
        raise ValueError(f"Fold {fold.name} has an empty training or validation period.")
    train, val = subsample(train, sample, seed), subsample(val, val_sample, seed)

    X_train, X_val = make_features(train, val)
    y_train = train[TARGET_COLUMN].map(CLASS_INDEX)
    y_val = val[TARGET_COLUMN].map(CLASS_INDEX)

    started = time.perf_counter()
    # Early stopping on the fold's own validation set is slightly optimistic, but applied equally to every candidate.
    model, best_iteration = fit_fold_model(model_type, params, class_weight,
                                           X_train, y_train, X_val, y_val)
    seconds = time.perf_counter() - started

    proba = model.predict_proba(X_val)
    return {
        "fold": fold.name,
        "train_rows": len(train), "val_rows": len(val),
        "train_max_date": str(train["FlightDate"].max()), "val_min_date": str(val["FlightDate"].min()),
        "best_iteration": best_iteration, "training_seconds": seconds,
        "evaluation": evaluate(y_val, proba.argmax(axis=1), proba),
    }


def summarize(results: list[dict]) -> dict:
    """Calculates the mean, standard deviation, worst fold, and per-fold values for each tracked metric."""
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


def save_report(report: dict, output_dir: Path) -> Path:
    """Saves cv_report.json and a summary.md alongside the other study results."""
    run_dir = output_dir / str(report["feature_set"])
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(report, default=float))
    (run_dir / "cv_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [f"# CV (expanding window) — feature set '{report['feature_set']}'", "",
             f"- MLflow run: `{report['run_id']}`", "", "## Metric summary", ""]
    for name, s in report["summary"].items():
        lines.append(f"- **{name}**: mean {s['mean']:.4f} ± {s['std']:.4f} (worst {s['worst']:.4f})")
    lines += ["", "## Folds", "",
              "| fold | train rows | val rows | macro-F1 | severe recall | log-loss |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in report["folds"]:
        e = r["evaluation"]
        lines.append(f"| {r['fold']} | {r['train_rows']:,} | {r['val_rows']:,} | {e['macro_f1']:.4f} "
                     f"| {e['per_class']['severe_delay']['recall']:.4f} | {e['log_loss']:.4f} |")
    (run_dir / "resumo.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run_dir


# Cross-validation of one feature set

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
    run_name: str | None = None,
    model_type: str = "lightgbm",
    class_weight: str = "balanced",
) -> dict:
    """Runs every fold for one feature set and logs the results to MLflow."""

    if make_features is None:
        make_features = FEATURE_SETS[feature_set]

    default_run_name = f"cv-{model_type}-{feature_set}"
    with mlflow.start_run(run_name=run_name or default_run_name, nested=True) as parent:
        mlflow.set_tags({
            "model_type": model_type,
            "cv": "expanding_window",
            "feature_set": feature_set,
        })

        extra_params = {"class_weight": class_weight} if model_type == "xgboost" else {}
        mlflow.log_params({
            **params,
            **extra_params,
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
                make_features, sample, val_sample, seed,
                model_type=model_type, class_weight=class_weight,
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
            "model": model_type,
            "feature_set": feature_set,
            "summary": summary,
            "folds": results,
        }

        mlflow.log_dict(
            json.loads(json.dumps(report, default=float)),
            "cv_report.json",
        )

    return report


def cv_params(class_weight: str, n_estimators: int, params_file: Path | None,
              model_type: str = "lightgbm") -> dict:
    params = (base_params(class_weight, n_estimators) if model_type == "lightgbm"
              else xgb_base_params(n_estimators))
    if params_file:
        params.update(json.loads(params_file.read_text()))
    return params


# Command line

def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--model", choices=MODELS, default="lightgbm")
    parser.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="baseline")
    parser.add_argument("--sample", type=int, default=1_000_000, help="Training rows per fold; 0 uses all rows.")
    parser.add_argument("--val-sample", type=int, default=500_000, help="Validation rows per fold; 0 uses all rows.")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=800)
    parser.add_argument("--params-file", type=Path, help="JSON file containing model parameters.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/feature_analysis/cv"),
                        help="Local directory for cv_report.json and summary.md (in addition to MLflow).")
    args = parser.parse_args(argv)

    params = cv_params(args.class_weight, args.n_estimators, args.params_file, model_type=args.model)
    frame, dates = load_frame(args.data_dir)
    mlflow.set_experiment(experiment_name(CV_EXPERIMENT))
    report = cross_validate(frame, dates, args.feature_set, params, args.sample, args.val_sample,
                            args.seed, args.params_file,
                            model_type=args.model, class_weight=args.class_weight)
    print_summary(args.feature_set, report["folds"], report["summary"])
    run_dir = save_report(report, args.output_dir)
    print(f"\nLocal report saved to {run_dir.resolve()}")
    return report


if __name__ == "__main__":
    main()
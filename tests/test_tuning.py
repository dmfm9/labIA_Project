"""Tests for memory-bounded loading and for the early stopping and pruning of the tuning studies."""

import json

import mlflow
import optuna
import pandas as pd
import pytest

import train_lightgbm
from data.features import build_features
from data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from train_lightgbm import CATEGORICAL, CLASS_INDEX, load
from tune_lightgbm import STARTUP_TRIALS, StopWhenStalled
from tune_random_forest import main as tune_forest, tree_steps


@pytest.mark.parametrize("sample", [0, 100, 10_000])
def test_streamed_load_matches_sampling_the_whole_file(processed_dir, monkeypatch, sample):
    monkeypatch.setattr(train_lightgbm, "BATCH_ROWS", 64)  # many batches, each missing some categories

    X, y = load("train", processed_dir, sample)

    frame = pd.read_parquet(processed_dir / "train.parquet")
    if sample:
        frame = frame.sample(n=min(sample, len(frame)), random_state=42)
    expected = build_features(frame.loc[:, list(FEATURE_COLUMNS)]).reset_index(drop=True)
    for col in CATEGORICAL:
        expected[col] = expected[col].astype("category")
    pd.testing.assert_frame_equal(X, expected)
    pd.testing.assert_series_equal(y, frame[TARGET_COLUMN].map(CLASS_INDEX).reset_index(drop=True))


def study_with(values: list[float | None], patience: int, min_delta: float = 0.0) -> optuna.Study:
    """Run one trial per value; None stands for a pruned trial."""
    study = optuna.create_study(direction="maximize")

    def objective(trial):
        value = values[trial.number]
        if value is None:
            raise optuna.TrialPruned()
        return value

    study.optimize(objective, n_trials=len(values), callbacks=[StopWhenStalled(patience, min_delta)])
    return study


def test_study_stops_once_trials_after_the_start_up_stop_improving():
    values = [0.1] * STARTUP_TRIALS + [0.5, 0.4, None, 0.3, 0.2, 0.9]

    assert len(study_with(values, patience=4).trials) == STARTUP_TRIALS + 5  # 0.9 is never reached
    assert len(study_with(values, patience=0).trials) == len(values)


def test_random_start_up_trials_never_count_towards_patience():
    values = [0.5] + [0.1] * (STARTUP_TRIALS - 1) + [0.1, 0.1, 0.1]

    assert len(study_with(values, patience=1).trials) == STARTUP_TRIALS + 1


def test_gains_below_the_minimum_improvement_count_as_stalled():
    values = [0.1] * STARTUP_TRIALS + [0.5, 0.5005, 0.5008, 0.9]

    assert len(study_with(values, patience=2, min_delta=0.001).trials) == STARTUP_TRIALS + 3


def test_forest_is_scored_every_step_and_always_at_full_size():
    assert tree_steps(100, 25) == [25, 50, 75, 100]
    assert tree_steps(100, 30) == [30, 60, 90, 100]
    assert tree_steps(20, 25) == [20]
    assert tree_steps(100, 0) == [100]


def test_forest_tuning_prunes_and_records_how_the_study_ended(processed_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-forest-pruning")
    params_file = tmp_path / "best_params.json"

    tune_forest([
        "--data-dir", str(processed_dir), "--output", str(params_file), "--trials", "8",
        "--sample", "0", "--val-sample", "0", "--n-estimators", "20", "--prune-step", "5",
    ])

    trials = pd.read_csv(tmp_path / "trials.csv")
    assert set(trials["state"]) <= {"COMPLETE", "PRUNED"}
    assert {"min_samples_leaf", "max_features", "max_samples", "criterion"} <= set(json.loads(params_file.read_text()))
    parent = mlflow.search_runs(experiment_names=["test-forest-pruning"],
                                filter_string="tags.mlflow.runName LIKE 'optuna-%'").iloc[0]
    assert parent["metrics.trials_run"] == len(trials)
    assert parent["metrics.pruned_trials"] == (trials["state"] == "PRUNED").sum()
    best_complete = trials.loc[trials["state"] == "COMPLETE", "value"].max()
    assert parent["metrics.best_val_macro_f1"] == pytest.approx(best_complete)

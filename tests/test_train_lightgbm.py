"""Tests for model training, tuning, the results report and the saved serving model."""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN
from train_lightgbm import evaluate, main
from tune_lightgbm import main as tune_main


def synthetic_split(rows: int, start: str, seed: int) -> pd.DataFrame:
    """Flights whose delay class depends on departure hour, so the model has a signal to learn."""
    rng = np.random.default_rng(seed)
    hours = rng.integers(5, 23, rows)
    delay_class = np.where(hours >= 19, "severe_delay", np.where(hours >= 14, "moderate_delay", "on_time"))
    return pd.DataFrame({
        "FlightDate": (pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, 60, rows), unit="D")).strftime("%Y-%m-%d"),
        "Reporting_Airline": rng.choice(["AA", "DL", "UA"], rows),
        "Origin": rng.choice(["JFK", "ORD", "ATL"], rows),
        "Dest": rng.choice(["LAX", "SFO", "SEA"], rows),
        "CRSDepTime": (hours * 100).astype("int32"),
        "CRSArrTime": (((hours + 3) % 24) * 100).astype("int32"),
        "CRSElapsedTime": rng.uniform(60, 400, rows),
        "Distance": rng.uniform(200, 2500, rows),
        TARGET_COLUMN: delay_class,
    })


@pytest.fixture
def processed_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    for split, rows, start, seed in (("train", 600, "2022-01-01", 0), ("validation", 150, "2023-07-01", 1),
                                     ("test", 150, "2023-10-01", 2)):
        synthetic_split(rows, start, seed).to_parquet(data_dir / f"{split}.parquet")
    return data_dir


def test_evaluate_reports_every_class_and_a_true_by_predicted_matrix():
    result = evaluate(pd.Series([0, 0, 1, 2]), np.array([0, 1, 1, 0]))

    assert result["accuracy"] == 0.5
    assert set(result["per_class"]) == set(CLASS_NAMES)
    assert result["per_class"]["severe_delay"]["recall"] == 0.0
    assert result["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [1, 0, 0]]


def test_one_command_trains_reports_and_saves_a_raw_input_model(processed_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-training")

    output_dir = main([
        "--data-dir", str(processed_dir), "--output-dir", str(tmp_path / "outputs"),
        "--sample", "0", "--n-estimators", "50", "--evaluate-test",
    ])

    report = json.loads((output_dir / "report.json").read_text())
    assert set(report["evaluation"]) == {"validation", "test"}
    assert sum(map(sum, report["evaluation"]["test"]["confusion_matrix"])) == 150
    assert (output_dir / "report.md").exists()
    assert (output_dir / "confusion_matrix_validation.csv").exists()

    run = mlflow.get_run(report["run_id"])
    assert "validation_recall_severe_delay" in run.data.metrics
    assert "test_macro_f1" in run.data.metrics

    model = mlflow.pyfunc.load_model(f"runs:/{report['run_id']}/model")
    raw = synthetic_split(3, "2026-12-01", 3).loc[:, list(FEATURE_COLUMNS)]
    raw.loc[0, "Origin"] = "QQQ"  # an airport never seen in training
    raw[["CRSDepTime", "CRSArrTime"]] = raw[["CRSDepTime", "CRSArrTime"]].astype("int64")
    predictions = model.predict(raw)

    assert len(predictions) == 3
    assert set(predictions) <= set(CLASS_NAMES)


def test_tuned_parameters_feed_the_training_command(processed_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-tuning")
    params_file = tmp_path / "best_params.json"

    tune_main([
        "--data-dir", str(processed_dir), "--output", str(params_file),
        "--trials", "3", "--sample", "0", "--val-sample", "0", "--n-estimators", "30",
    ])

    best = json.loads(params_file.read_text())
    assert {"num_leaves", "learning_rate", "min_child_samples", "reg_lambda"} <= set(best)
    assert (tmp_path / "trials.csv").exists()

    output_dir = main([
        "--data-dir", str(processed_dir), "--output-dir", str(tmp_path / "outputs"),
        "--sample", "0", "--n-estimators", "30", "--params-file", str(params_file),
    ])
    run = mlflow.get_run(json.loads((output_dir / "report.json").read_text())["run_id"])
    assert run.data.params["num_leaves"] == str(best["num_leaves"])

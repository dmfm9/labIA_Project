"""Tests for model training, tuning, the results report and the saved serving model."""

import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_split
from data.schema import CLASS_NAMES, FEATURE_COLUMNS
from train_lightgbm import main
from evaluation import evaluate
from tune_lightgbm import main as tune_main


def test_evaluate_reports_every_class_and_a_true_by_predicted_matrix():
    result = evaluate(pd.Series([0, 0, 1, 2]), np.array([0, 1, 1, 0]))

    assert result["accuracy"] == 0.5
    assert set(result["per_class"]) == set(CLASS_NAMES)
    assert result["per_class"]["severe_delay"]["recall"] == 0.0
    assert result["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [1, 0, 0]]
    assert "roc_auc" not in result  # needs probabilities


def test_evaluate_with_probabilities_adds_ranking_and_calibration_metrics():
    proba = np.array([[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]])
    result = evaluate(pd.Series([0, 1, 2]), proba.argmax(axis=1), proba)

    assert result["roc_auc"] == 1.0
    assert result["quadratic_kappa"] == 1.0
    assert 0 < result["log_loss"] < 1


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
    assert report["feature_set"]["stateful_blocks"] == ["route"]

    run = mlflow.get_run(report["run_id"])
    assert "validation_recall_severe_delay" in run.data.metrics
    assert "test_macro_f1" in run.data.metrics
    assert {"test_roc_auc", "test_quadratic_kappa", "test_predict_seconds"} <= set(run.data.metrics)
    assert run.data.params["feature_set"] == "calendar_route"
    assert report["training_seconds"] > 0

    model = mlflow.pyfunc.load_model(f"runs:/{report['run_id']}/model")
    raw = synthetic_split(3, "2026-12-01", 3).loc[:, list(FEATURE_COLUMNS)]
    raw.loc[0, "Origin"] = "QQQ"  # an airport never seen in training
    raw[["CRSDepTime", "CRSArrTime"]] = raw[["CRSDepTime", "CRSArrTime"]].astype("int64")
    predictions = model.predict(raw)

    assert len(predictions) == 3
    assert set(predictions) <= set(CLASS_NAMES)


def test_tuned_parameters_feed_the_training_command(cv_dir, tmp_path, monkeypatch):
    """The tuner optimises the time-split CV, so it needs data covering the CV folds (cv_dir)."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-tuning")
    params_file = tmp_path / "lightgbm_best_params.json"

    tune_main([
        "--data-dir", str(cv_dir), "--output", str(params_file),
        "--trials", "3", "--sample", "0", "--val-sample", "0", "--n-estimators", "30",
    ])

    best = json.loads(params_file.read_text())
    assert {"num_leaves", "learning_rate", "min_child_samples", "reg_lambda"} <= set(best)
    trials = pd.read_csv(tmp_path / "lightgbm_trials.csv")
    assert len(trials) == 3
    assert {"user_attrs_recall_severe_delay", "user_attrs_log_loss"} <= set(trials.columns)

    output_dir = main([
        "--data-dir", str(cv_dir), "--output-dir", str(tmp_path / "outputs"),
        "--sample", "0", "--n-estimators", "30", "--params-file", str(params_file),
    ])
    run = mlflow.get_run(json.loads((output_dir / "report.json").read_text())["run_id"])
    assert run.data.params["num_leaves"] == str(best["num_leaves"])
    
def test_commit_sha_without_model_name_fails_before_training(processed_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("COMMIT_SHA", "abc123")
    monkeypatch.delenv("MLFLOW_MODEL_NAME", raising=False)

    with pytest.raises(SystemExit):
        main(["--data-dir", str(processed_dir), "--output-dir", str(tmp_path / "out")]) 
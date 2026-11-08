"""Tests for random forest training, tuning and the saved serving model."""

import json

import mlflow

from conftest import synthetic_split
from data.schema import CLASS_NAMES, FEATURE_COLUMNS
from train_random_forest import main
from tune_random_forest import main as tune_main


def test_one_command_trains_reports_and_saves_a_raw_input_model(processed_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-training")

    output_dir = main([
        "--data-dir", str(processed_dir), "--output-dir", str(tmp_path / "outputs"),
        "--sample", "0", "--n-estimators", "20", "--evaluate-test",
    ])

    report = json.loads((output_dir / "report.json").read_text())
    assert set(report["evaluation"]) == {"validation", "test"}
    assert sum(map(sum, report["evaluation"]["test"]["confusion_matrix"])) == 150
    assert (output_dir / "report.md").exists()

    run = mlflow.get_run(report["run_id"])
    assert run.data.tags["model_type"] == "random_forest"
    assert "test_macro_f1" in run.data.metrics
    assert {"test_roc_auc", "test_quadratic_kappa", "test_predict_seconds"} <= set(run.data.metrics)
    assert report["training_seconds"] > 0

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
    params_file = tmp_path / "random_forest_best_params.json"

    tune_main([
        "--data-dir", str(processed_dir), "--output", str(params_file),
        "--trials", "3", "--sample", "0", "--val-sample", "0", "--n-estimators", "20",
    ])

    best = json.loads(params_file.read_text())
    assert {"min_samples_leaf", "max_features", "max_samples", "criterion"} <= set(best)
    assert (tmp_path / "random_forest_trials.csv").exists()

    output_dir = main([
        "--data-dir", str(processed_dir), "--output-dir", str(tmp_path / "outputs"),
        "--sample", "0", "--n-estimators", "20", "--params-file", str(params_file),
    ])
    run = mlflow.get_run(json.loads((output_dir / "report.json").read_text())["run_id"])
    assert run.data.params["min_samples_leaf"] == str(best["min_samples_leaf"])

"""Tests for the expanding-window time-split cross-validation."""

import pandas as pd
import pytest

from conftest import synthetic_split
from cv import FOLDS, TEST_START, TRAIN_START, load_frame, main


def test_folds_are_chronological_and_never_touch_the_test_period():
    assert FOLDS[0].val_start > TRAIN_START
    for earlier, later in zip(FOLDS, FOLDS[1:]):
        assert earlier.val_end <= later.val_start
    assert FOLDS[-1].val_end <= TEST_START


def test_load_frame_rejects_flights_from_the_test_period(cv_dir):
    late = synthetic_split(10, "2023-10-05", 5)
    pd.concat([pd.read_parquet(cv_dir / "validation.parquet"), late]).to_parquet(cv_dir / "validation.parquet")

    with pytest.raises(ValueError, match="test period"):
        load_frame(cv_dir)

def test_cv_runs_all_folds_without_looking_at_the_future(cv_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-cv")

    report = main([
        "--data-dir", str(cv_dir),
        "--sample", "0",
        "--val-sample", "0",
        "--n-estimators", "30",
        "--output-dir", str(tmp_path / "cv_out"),
    ])

    assert [f["fold"] for f in report["folds"]] == [f.name for f in FOLDS]
    for fold in report["folds"]:
        assert fold["train_max_date"] < fold["val_min_date"]  # ISO strings sort chronologically
        assert fold["train_rows"] > 0 and fold["val_rows"] > 0
    assert len(report["folds"][0]["evaluation"]["per_class"]) == 3
    assert report["folds"][0]["train_rows"] < report["folds"][2]["train_rows"]  # expanding window
    for metric in ("macro_f1", "recall_severe_delay", "log_loss"):
        assert len(report["summary"][metric]["folds"]) == len(FOLDS)
        assert report["summary"][metric]["std"] >= 0


def test_ablation_compares_every_set_against_the_baseline(cv_dir, tmp_path, monkeypatch, capsys):
    from ablation import main as ablation_main

    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-ablation")

    reports = ablation_main([
        "--data-dir", str(cv_dir),
        "--sets", "calendar", "geometry",
        "--sample", "0",
        "--val-sample", "0",
        "--n-estimators", "30",
        "--output-dir", str(tmp_path / "ablation_out"),
    ])

    assert list(reports) == ["baseline", "calendar", "geometry"]
    # Same rows in every fold for every set: the comparison is paired.
    rows = {name: [f["val_rows"] for f in report["folds"]] for name, report in reports.items()}
    assert rows["baseline"] == rows["calendar"] == rows["geometry"]
    assert "reference" in capsys.readouterr().out
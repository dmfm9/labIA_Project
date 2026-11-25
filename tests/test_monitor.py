import pandas as pd
import pytest

from data.schema import FEATURE_COLUMNS
from monitor import monitor_round, read_frame


def flights():
    return pd.DataFrame({
        "FlightDate": [
            "2023-01-01", "2023-02-01", "2023-03-01", "2023-04-01",
            "2023-05-01", "2023-06-01",
        ],
        "Reporting_Airline": ["AA", "AA", "BB", "BB", "AA", "BB"],
        "Origin": ["JFK", "JFK", "SFO", "SFO", "JFK", "SFO"],
        "Dest": ["LAX", "LAX", "JFK", "JFK", "LAX", "JFK"],
        "CRSDepTime": [800, 900, 1000, 1100, 1200, 1300],
        "CRSArrTime": [1000, 1100, 1200, 1300, 1400, 1500],
        "CRSElapsedTime": [120.0, 130.0, 140.0, 150.0, 160.0, 170.0],
        "Distance": [500.0, 600.0, 700.0, 800.0, 900.0, 1000.0],
    })[list(FEATURE_COLUMNS)]


def predictions_for(frame):
    predictions = frame.copy()
    predictions.insert(0, "record_id", [f"flight-{i}" for i in range(len(frame))])
    predictions["prediction"] = [
        "on_time", "moderate_delay", "severe_delay",
        "on_time", "moderate_delay", "severe_delay",
    ]
    return predictions


def test_unlabeled_round_reports_drift_without_performance():
    baseline = flights()
    current = flights()
    current["Origin"] = "QQQ"
    current["Distance"] += 5000

    report = monitor_round(
        baseline,
        predictions_for(current),
        psi_threshold=0.2,
        category_shift_threshold=0.1,
    )

    assert report["performance"] is None
    assert report["labeled_rows"] == 0
    assert report["input_drift"]["Origin"]["unseen_rate"] == 1
    assert report["input_drift"]["Distance"]["psi"] > 0.2
    assert report["status"] == "alert"


def test_delayed_labels_report_overall_subgroup_metrics_and_recall_alert():
    baseline = flights()
    predictions = predictions_for(baseline)
    predictions.loc[2, "prediction"] = "on_time"
    labels = pd.DataFrame({
        "record_id": [f"flight-{i}" for i in range(6)],
        "ArrDelay": [-5, 15, 60, 10, 59, 120],
    })

    report = monitor_round(
        baseline,
        predictions,
        labels,
        min_group_size=1,
        min_severe_recall=0.75,
    )

    assert report["labeled_rows"] == 6
    assert report["performance"]["overall"]["per_class"]["severe_delay"]["recall"] == 0.5
    assert "AA" in report["performance"]["subgroups"]["Reporting_Airline"]
    assert any("Overall severe-delay recall" in alert for alert in report["alerts"])


def test_labels_can_be_released_for_only_a_subset_of_predictions():
    baseline = flights()
    predictions = predictions_for(baseline)
    labels = pd.DataFrame({
        "record_id": ["flight-0", "flight-1", "not-scored"],
        "delay_class": ["on_time", "moderate_delay", "severe_delay"],
    })

    report = monitor_round(baseline, predictions, labels, min_group_size=1)

    assert report["labeled_rows"] == 2
    assert report["performance"]["unlabeled_prediction_rows"] == 4
    assert report["performance"]["unmatched_label_rows"] == 1


def test_duplicate_prediction_ids_are_rejected():
    predictions = predictions_for(flights())
    predictions.loc[1, "record_id"] = predictions.loc[0, "record_id"]

    with pytest.raises(ValueError, match="duplicate record_id"):
        monitor_round(flights(), predictions)


def test_jsonl_prediction_ledger_can_be_monitored(tmp_path):
    baseline = flights()
    predictions = predictions_for(baseline)
    path = tmp_path / "predictions.jsonl"
    predictions.assign(timestamp="2025-01-01T00:00:00Z").to_json(
        path, orient="records", lines=True,
    )

    report = monitor_round(baseline, read_frame(path))

    assert report["prediction_rows"] == len(baseline)
    assert report["performance"] is None

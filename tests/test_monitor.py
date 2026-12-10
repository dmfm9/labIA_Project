import pandas as pd
import pytest

from data.schema import FEATURE_COLUMNS
from monitor import monitor_round, read_frame, write_report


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
        min_severe_cases=1,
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
    assert report["labels"]["status"] == "partial"
    assert report["labels"]["label_coverage"] == pytest.approx(1 / 3)
    assert not report["performance"]["overall"]["macro_f1_alert_eligible"]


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


def test_reference_matches_observed_calendar_month_and_keeps_month_diagnostic():
    baseline = flights()
    current = pd.concat([baseline.iloc[[0]]] * 6, ignore_index=True)
    current["FlightDate"] = "2024-01-01"

    report = monitor_round(baseline, predictions_for(current))

    assert report["input_reference"]["current_months"] == [1]
    assert report["input_reference"]["reference_rows"] == 1
    assert report["input_drift"]["month"]["total_variation"] > 0.1
    assert report["input_drift"]["month"]["diagnostic"]
    assert report["alerts"] == []


def test_missing_numeric_feature_keeps_the_round_reportable(tmp_path):
    baseline = flights()
    current = baseline.assign(Distance=pd.NA)

    report = monitor_round(baseline, predictions_for(current))
    write_report(tmp_path, report)

    distance = report["input_drift"]["Distance"]
    assert distance["psi"] is None
    assert distance["missing_rate"] == 1.0
    assert distance["reference_missing_rate"] == 0.0
    assert any("Distance missing rate increased" in alert for alert in report["alerts"])
    assert (tmp_path / "report.md").is_file()
    assert (tmp_path / "report.json").is_file()


def test_absent_actual_severe_delays_suppress_recall_floor():
    baseline = flights()
    predictions = predictions_for(baseline)
    truth = ["on_time", "on_time", "moderate_delay", "on_time", "moderate_delay", "on_time"]
    predictions["prediction"] = truth
    labels = predictions.loc[:, ["record_id"]].assign(delay_class=truth)

    report = monitor_round(
        baseline, predictions, labels, min_group_size=1, min_severe_cases=1, min_severe_recall=0.5,
    )

    assert report["performance"]["overall"]["severe_delay_recall"] is None
    assert report["performance"]["subgroups"]["Reporting_Airline"]["AA"]["severe_cases"] == 0
    assert report["alerts"] == []


def test_relative_drop_alerts_one_airline_when_overall_performance_stays_stable():
    n_flights = 800
    baseline = pd.concat([flights().iloc[[0]]] * n_flights, ignore_index=True)
    baseline["Reporting_Airline"] = ["AA"] * 40 + ["BB"] * 760
    truth = ["on_time", "moderate_delay", "severe_delay", "on_time"] * 200
    reference = baseline.assign(
        record_id=[f"ref-{i}" for i in range(n_flights)], prediction=truth, model_version="version-1",
    )
    predictions = reference.assign(record_id=[f"current-{i}" for i in range(n_flights)])
    predictions.loc[
        predictions["Reporting_Airline"].eq("AA") & predictions["prediction"].eq("severe_delay"), "prediction"
    ] = "on_time"

    report = monitor_round(
        baseline, predictions, predictions[["record_id"]].assign(delay_class=truth),
        reference_predictions=reference, reference_labels=reference[["record_id"]].assign(delay_class=truth),
        min_group_size=30, min_severe_cases=5,
    )

    assert report["performance"]["overall"]["severe_delay_recall"] == pytest.approx(0.95)
    airline = report["performance"]["subgroups"]["Reporting_Airline"]["AA"]
    assert airline["drop_from_reference"]["severe_delay_recall"] == 1.0
    assert any("Reporting_Airline=AA severe-delay recall dropped" in alert for alert in report["alerts"])
    assert all(alert.startswith("Reporting_Airline=AA ") for alert in report["alerts"])


def test_rejects_comparison_across_known_model_versions():
    baseline = flights()
    predictions = predictions_for(baseline).assign(model_version="v2")
    with pytest.raises(ValueError, match="same model version"):
        monitor_round(
            baseline, predictions, reference_predictions=predictions.assign(model_version="v1"),
            reference_labels=predictions[["record_id"]].assign(delay_class="on_time"),
        )

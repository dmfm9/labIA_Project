import json
import sqlite3

import pandas as pd
import pytest

from monitor_ledger import main
from serving.prediction_ledger import PredictionLedger


def test_ledger_monitor_joins_labels_in_order_and_compares_same_model(tmp_path):
    ledger_path = tmp_path / "predictions.sqlite3"
    ledger = PredictionLedger(ledger_path)
    features = {
        "FlightDate": "2025-10-01", "Reporting_Airline": "AA", "Origin": "JFK",
        "Dest": "LAX", "CRSDepTime": 800, "CRSArrTime": 1100,
        "CRSElapsedTime": 360, "Distance": 2475,
    }
    flights = [features] * 4
    labels = ["moderate_delay", "severe_delay", "on_time", "severe_delay"]
    degraded = ["moderate_delay", "on_time", "on_time", "on_time"]
    baseline = tmp_path / "train.parquet"
    pd.DataFrame(flights).to_parquet(baseline, index=False)

    ledger.record_predictions("reference", "live", flights, labels,
                              monitoring_features=flights, model_version="model-v1")
    ledger.record_labels("reference", "live", labels, [{}] * 4)
    ledger.record_predictions("round-1", "live", flights, degraded,
                              monitoring_features=flights, model_version="model-v1")
    ledger.record_predictions("round-2", "live", flights, labels,
                              monitoring_features=flights, model_version="model-v2")
    ledger.record_predictions("round-legacy", "live", flights, labels)
    ledger.record_predictions("round-sandbox", "sandbox", flights, degraded,
                              monitoring_features=flights, model_version="model-v1")
    with sqlite3.connect(ledger_path) as connection:
        connection.execute("UPDATE prediction_requests SET created_at = '2025-10-02T00:00:00.000+00:00'")
        connection.execute(
            "UPDATE prediction_requests SET created_at = '2025-10-01T00:00:00.000+00:00' WHERE request_id = 'reference'"
        )

    arguments = [
        "--ledger", str(ledger_path), "--baseline", str(baseline),
        "--start", "2025-10-02", "--end", "2025-10-03", "--request-prefix", "round-",
        "--reference-start", "2025-10-01", "--reference-end", "2025-10-02",
        "--min-group-size", "1", "--min-severe-cases", "2", "--fail-on-alert",
    ]
    before = main([*arguments, "--output-dir", str(tmp_path / "before")])
    assert before["status"] == "ok"
    assert before["window"]["requests"] == 3
    assert before["window"]["legacy_rows"] == 4
    assert [(item["model_version"], item["labeled_rows"]) for item in before["models"]] == [
        ("model-v1", 0), ("model-v2", 0),
    ]

    ledger.record_labels("round-1", "live", labels, [{}] * 4)
    ledger.record_labels("round-2", "live", labels, [{}] * 4)
    after_dir = tmp_path / "after"
    with pytest.raises(SystemExit) as result:
        main([*arguments, "--output-dir", str(after_dir)])
    assert result.value.code == 1
    after = json.loads((after_dir / "summary.json").read_text(encoding="utf-8"))
    assert after["status"] == "alert"
    assert all(alert.startswith("model-v1:") for alert in after["alerts"])
    assert any("Reporting_Airline=AA" in alert for alert in after["alerts"])
    first, second = [
        json.loads((after_dir / item["report"]).read_text(encoding="utf-8")) for item in after["models"]
    ]
    assert first["performance"]["overall"]["per_class"]["moderate_delay"]["recall"] == 1
    assert first["performance"]["overall"]["per_class"]["severe_delay"]["recall"] == 0
    assert first["ledger"]["reference_labeled_rows_for_model"] == 4
    assert second["ledger"]["reference_labeled_rows_for_model"] == 0


def test_first_scheduled_run_can_report_no_traffic(tmp_path):
    ledger = tmp_path / "pending.sqlite3"
    summary = main([
        "--ledger", str(ledger), "--baseline", str(tmp_path / "unused.parquet"),
        "--output-dir", str(tmp_path / "report"), "--allow-missing-ledger",
    ])
    assert summary["status"] == "no_data"
    assert not ledger.exists()

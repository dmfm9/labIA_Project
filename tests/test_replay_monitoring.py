import json

import pandas as pd
import pytest

import replay_monitoring
from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN
from serving.app import create_app


class DemoModel:
    def predict(self, frame):
        return [CLASS_NAMES[0]] * len(frame)


def test_replay_delivers_original_batches_after_classification(tmp_path, monkeypatch):
    records = [
        {
            "record_id": f"flight-{index}",
            "FlightDate": f"2023-{month}-01",
            "Reporting_Airline": "AA",
            "Origin": "JFK",
            "Dest": "LAX",
            "CRSDepTime": 900,
            "CRSArrTime": 1200,
            "CRSElapsedTime": 180,
            "Distance": 1000 + index,
            TARGET_COLUMN: CLASS_NAMES[index % len(CLASS_NAMES)],
        }
        for index, month in enumerate((10, 10, 10, 11))
    ]
    dataset = tmp_path / "test.parquet"
    pd.DataFrame(records).to_parquet(dataset, index=False)
    output_dir = tmp_path / "replay"
    client = create_app(model=DemoModel(), prediction_ledger_path=tmp_path / "ledger.sqlite3").test_client()
    calls = []
    interrupt = True

    def post(endpoint, route, payload, timeout):
        assert endpoint == "http://127.0.0.1:8080"
        assert payload["mode"] == "sandbox"
        calls.append((route, payload))
        if interrupt and payload["request_id"].endswith("0001"):
            raise RuntimeError("interrupted before second batch")
        response = client.post(f"/{route}", json=payload)
        assert response.status_code == 200, response.get_json()
        return response.get_json()

    monkeypatch.setattr(replay_monitoring, "post_json", post)
    common = ["--endpoint", "http://127.0.0.1:8080", "--dataset", str(dataset), "--output-dir", str(output_dir)]
    classify = [*common, "classify", "--round-id", "october", "--month", "2023-10", "--batch-size", "2"]

    with pytest.raises(SystemExit):
        replay_monitoring.main(classify)
    assert not (output_dir / "predictions.parquet").exists()
    interrupt = False
    assert replay_monitoring.main(classify) == 3
    assert not (output_dir / "labels.parquet").exists()
    assert len(calls) == 4
    assert calls[:2] == calls[2:]
    assert all(route == "classify" for route, _ in calls)
    assert all(set(row) == set(FEATURE_COLUMNS) for _, payload in calls for row in payload["instances"])
    assert replay_monitoring.main(classify) == 3
    assert len(calls) == 4

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    predictions = pd.read_parquet(output_dir / "predictions.parquet")
    truth = {row["record_id"]: row[TARGET_COLUMN] for row in records}
    assert replay_monitoring.main([*common, "labels"]) == 3
    for batch, (route, payload) in zip(manifest["batches"], calls[4:], strict=True):
        assert route == "labels"
        assert payload["request_id"] == batch["request_id"]
        assert payload["labels"] == [truth[record_id] for record_id in batch["record_ids"]]

    delivered = pd.read_parquet(output_dir / "labels.parquet")
    assert delivered["record_id"].tolist() == predictions["record_id"].tolist()
    assert delivered[TARGET_COLUMN].tolist() == [truth[record_id] for record_id in predictions["record_id"]]
    first_delivery = calls[4:]
    assert replay_monitoring.main([*common, "labels"]) == 3
    assert calls[4 + len(first_delivery):] == first_delivery

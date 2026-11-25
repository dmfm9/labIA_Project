import json

import pandas as pd
import pytest

import score_endpoint
from data.schema import FEATURE_COLUMNS


def input_frame(rows=3):
    frame = pd.DataFrame({
        "record_id": [f"flight-{i}" for i in range(rows)],
        "FlightDate": ["2025-01-15"] * rows,
        "Reporting_Airline": ["AA"] * rows,
        "Origin": ["JFK"] * rows,
        "Dest": ["LAX"] * rows,
        "CRSDepTime": [900] * rows,
        "CRSArrTime": [1200] * rows,
        "CRSElapsedTime": [180.0] * rows,
        "Distance": [1000.0] * rows,
    })
    return frame[["record_id", *FEATURE_COLUMNS]]


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.body).encode()


def test_score_endpoint_preserves_ids_and_input_order_in_batches(monkeypatch):
    requests = []
    sent_ids = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        instances = json.loads(request.data)["instances"]
        sent_ids.extend(row["record_id"] for row in instances)
        return FakeResponse({"classifications": ["on_time"] * len(instances)})

    monkeypatch.setattr(score_endpoint, "urlopen", fake_urlopen)

    result = score_endpoint.score_endpoint(
        "http://localhost:5000",
        input_frame(),
        batch_size=2,
    )

    assert result["record_id"].tolist() == ["flight-0", "flight-1", "flight-2"]
    assert result["prediction"].tolist() == ["on_time"] * 3
    assert len(requests) == 2
    assert sent_ids == ["flight-0", "flight-1", "flight-2"]
    assert requests[0][0].full_url == "http://localhost:5000/classify"
    assert requests[0][1] == 30.0


def test_score_endpoint_rejects_misaligned_endpoint_predictions(monkeypatch):
    monkeypatch.setattr(
        score_endpoint,
        "urlopen",
        lambda request, timeout: FakeResponse({"classifications": []}),
    )

    with pytest.raises(RuntimeError, match="misaligned predictions"):
        score_endpoint.score_endpoint("http://localhost:5000", input_frame())


def test_score_endpoint_requires_unique_record_ids():
    frame = input_frame()
    frame.loc[1, "record_id"] = frame.loc[0, "record_id"]

    with pytest.raises(ValueError, match="present and unique"):
        score_endpoint.score_endpoint("http://localhost:5000", frame)

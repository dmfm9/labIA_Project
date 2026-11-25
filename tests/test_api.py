"""HTTP contract tests for the prediction API."""

import json

import pytest

from serving.app import create_app


def flight(**changes):
    result = {
        "FlightDate": "2027-01-15",
        "Reporting_Airline": "AA",
        "Origin": "JFK",
        "Dest": "LAX",
        "CRSDepTime": 900,
        "CRSArrTime": 1200,
        "CRSElapsedTime": 360,
        "Distance": 2475,
    }
    result.update(changes)
    return result


class FakeModel:
    def __init__(self, predictions=None):
        self.calls = []
        self.predictions = predictions or ["on_time"]

    def predict(self, instances):
        self.calls.append(instances)
        return self.predictions[: len(instances)]


@pytest.fixture
def fake_model():
    return FakeModel(["on_time", "severe_delay"])


@pytest.fixture
def client(fake_model):
    return create_app(model=fake_model).test_client()


def test_classify_returns_one_classification_per_flight_in_order(client, fake_model):
    response = client.post("/classify", json={"instances": [flight(), flight(Origin="QQQ")]})

    assert response.status_code == 200
    assert response.get_json() == {"classifications": ["on_time", "severe_delay"]}
    assert len(fake_model.calls) == 1
    assert list(fake_model.calls[0]["Origin"]) == ["JFK", "QQQ"]


def test_classify_accepts_future_dates_and_unseen_codes(client):
    response = client.post("/classify", json={"instances": [
        flight(FlightDate="2030-05-01", Reporting_Airline="ZZ", Origin="QQQ")]})

    assert response.status_code == 200


def test_bts_original_column_names_are_accepted(client):
    response = client.post("/classify", json={"instances": [{
        "FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX",
        "CRS_DEP_TIME": 805, "CRS_ARR_TIME": 1200, "CRS_ELAPSED_TIME": 360, "DISTANCE": 2475,
    }]})

    assert response.status_code == 200


@pytest.mark.parametrize("payload", [
    {"instances": []},
    {"instances": "bad"},
    {"instances": [42]},
    {"instances": [flight(CRSDepTime=1260)]},
    {"foo": []},
])
def test_invalid_instances_return_422(client, payload):
    response = client.post("/classify", json=payload)

    assert response.status_code == 422
    assert response.get_json()["error"] == "invalid_instances"


def test_invalid_json_returns_400(client):
    response = client.post("/classify", data="{not-json}", content_type="application/json")

    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_json"


def test_wrong_content_type_returns_415(client):
    response = client.post("/classify", data="{}", content_type="text/plain")

    assert response.status_code == 415
    assert response.get_json()["error"] == "unsupported_media_type"


def test_health_ok_with_model(client):
    assert client.get("/health").status_code == 200


def test_health_503_without_model():
    app = create_app(model_loader=lambda: (_ for _ in ()).throw(RuntimeError("x")),
                     load_on_startup=False)

    assert app.test_client().get("/health").status_code == 503


def test_model_loading_failure_returns_503():
    app = create_app(
        model_loader=lambda: (_ for _ in ()).throw(RuntimeError("missing")),
        load_on_startup=False,
    )
    response = app.test_client().post("/classify", json={"instances": [flight()]})

    assert response.status_code == 503
    assert response.get_json()["error"] == "model_unavailable"
    
def test_null_distance_is_accepted(client):
    assert client.post("/classify", json={"instances": [flight(Distance=None)]}).status_code == 200


def test_classify_rejects_batches_above_configured_limit(fake_model):
    client = create_app(model=fake_model, max_batch_size=1).test_client()

    response = client.post("/classify", json={"instances": [flight(), flight()]})

    assert response.status_code == 413
    assert response.get_json()["error"] == "batch_too_large"


def test_classify_rejects_request_bodies_above_configured_limit(fake_model):
    client = create_app(model=fake_model, max_content_length=100).test_client()

    response = client.post("/classify", json={"instances": [flight()]})

    assert response.status_code == 413
    assert response.get_json()["error"] == "request_too_large"


def test_configured_prediction_log_saves_ids_inputs_and_predictions(tmp_path, fake_model):
    log_path = tmp_path / "logs" / "predictions.jsonl"
    client = create_app(model=fake_model, prediction_log_path=log_path).test_client()

    response = client.post("/classify", json={
        "instances": [flight(record_id="round-1-0"), flight(record_id="round-1-1")],
    })

    assert response.status_code == 200
    assert response.get_json() == {"classifications": ["on_time", "severe_delay"]}
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [record["record_id"] for record in records] == ["round-1-0", "round-1-1"]
    assert [record["prediction"] for record in records] == ["on_time", "severe_delay"]
    assert records[0]["Origin"] == "JFK"


def test_prediction_log_does_not_break_requests_without_ids(fake_model, tmp_path):
    log_path = tmp_path / "predictions.jsonl"
    client = create_app(model=fake_model, prediction_log_path=log_path).test_client()

    response = client.post("/classify", json={"instances": [flight()]})

    assert response.status_code == 200
    assert response.get_json() == {"classifications": ["on_time"]}
    assert not log_path.exists()
    metrics = client.get("/metrics").get_data(as_text=True)
    assert 'flight_api_prediction_log_skipped_total{reason="missing_record_id"} 1' in metrics


def test_configured_prediction_log_requires_unique_record_ids(fake_model, tmp_path):
    client = create_app(
        model=fake_model,
        prediction_log_path=tmp_path / "predictions.jsonl",
    ).test_client()

    response = client.post("/classify", json={
        "instances": [flight(record_id="same"), flight(record_id="same")],
    })

    assert response.status_code == 422
    assert response.get_json()["error"] == "duplicate_record_id"


def test_metrics_endpoint_reports_requests_predictions_and_latency(fake_model):
    client = create_app(model=fake_model).test_client()
    client.post("/classify", json={"instances": [flight()]})
    client.post("/classify", json={"instances": []})

    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    metrics = response.get_data(as_text=True)
    assert 'flight_api_http_requests_total{route="classify",status="200"} 1' in metrics
    assert 'flight_api_http_requests_total{route="classify",status="422"} 1' in metrics
    assert 'flight_api_predictions_total{class="on_time"} 1' in metrics
    assert "flight_api_request_duration_seconds_count{route=\"classify\"} 2" in metrics

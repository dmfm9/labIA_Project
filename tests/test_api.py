"""HTTP contract tests for the prediction API."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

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


def test_delayed_labels_are_joined_by_request_id_and_survive_restart(fake_model, tmp_path):
    database = tmp_path / "prediction_ledger.sqlite3"
    client = create_app(
        model=fake_model,
        prediction_ledger_path=database,
    ).test_client()
    request_payload = {
        "request_id": "round-1",
        "mode": "sandbox",
        "instances": [flight(), flight(Origin="QQQ")],
    }

    classified = client.post("/classify", json=request_payload)

    assert classified.status_code == 200
    assert classified.get_json() == {"classifications": ["on_time", "severe_delay"]}

    labels_payload = {
        "request_id": "round-1",
        "mode": "sandbox",
        "labels": ["on_time", "moderate_delay"],
        "outcomes": [{"ARR_DELAY": -5.0}, {"ARR_DELAY": 20.0}],
    }
    labels_response = client.post("/labels", json=labels_payload)

    assert labels_response.status_code == 200
    assert labels_response.get_json() == {"status": "received"}

    restarted_client = create_app(
        model=fake_model,
        prediction_ledger_path=database,
    ).test_client()
    retry = restarted_client.post("/labels", json=labels_payload)

    assert retry.status_code == 200
    assert retry.get_json() == {"status": "received"}


def test_prediction_ledger_captures_normalized_features_and_original_model(fake_model, tmp_path):
    database = tmp_path / "prediction_ledger.sqlite3"
    fake_model.metadata = SimpleNamespace(model_id="m-original")
    client = create_app(model=fake_model, prediction_ledger_path=database).test_client()
    payload = {
        "request_id": "monitoring-round",
        "mode": "live",
        "instances": [{
            "FL_DATE": "2027-01-15", "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX",
            "CRS_DEP_TIME": "0900", "CRS_ARR_TIME": 1200, "CRS_ELAPSED_TIME": 360,
            "DISTANCE": None, "ArrDelay": 90, "extra": "ignored",
        }, flight(Origin="SFO")],
    }
    assert client.post("/classify", json=payload).status_code == 200

    restarted = create_app(
        model=fake_model, prediction_ledger_path=database, model_version="new-model",
    ).test_client()
    assert restarted.post("/classify", json=payload).status_code == 200

    with closing(sqlite3.connect(database)) as connection:
        rows = connection.execute(
            "SELECT instances_json, classifications_json, monitoring_features_json, model_version "
            "FROM prediction_requests"
        ).fetchall()
    assert len(rows) == 1
    fingerprint, predictions, features, model_version = rows[0]
    assert json.loads(fingerprint)["_prediction_ledger"]["count"] == 2
    assert json.loads(predictions) == ["on_time", "severe_delay"]
    assert json.loads(features) == [flight(Distance=None), flight(Origin="SFO")]
    assert model_version == "m-original"


@pytest.mark.parametrize("stored_instances", [
    json.dumps([flight()]),
    json.dumps({"_prediction_ledger": {"count": 1, "sha256": "placeholder"}}),
])
def test_existing_ledgers_migrate_and_preserve_delayed_labels(fake_model, tmp_path, stored_instances):
    database = tmp_path / "prediction_ledger.sqlite3"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("""
            CREATE TABLE prediction_requests (
                request_id TEXT PRIMARY KEY, mode TEXT NOT NULL, instances_json TEXT NOT NULL,
                classifications_json TEXT NOT NULL, labels_json TEXT, outcomes_json TEXT,
                created_at TEXT NOT NULL, labels_received_at TEXT
            )
        """)
        connection.execute(
            "INSERT INTO prediction_requests VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("legacy", "live", stored_instances, '["on_time"]', None, None,
             "2026-11-28T12:00:00.000+00:00", None),
        )
    client = create_app(model=fake_model, prediction_ledger_path=database).test_client()
    assert client.post("/labels", json={
        "request_id": "legacy", "mode": "live", "labels": ["on_time"], "outcomes": [{}],
    }).status_code == 200
    assert client.post("/classify", json={
        "request_id": "current", "mode": "live", "instances": [flight()],
    }).status_code == 200

    with closing(sqlite3.connect(database)) as connection:
        legacy_labels, features, model_version = connection.execute(
            "SELECT labels_json, monitoring_features_json, model_version "
            "FROM prediction_requests WHERE request_id = 'legacy'"
        ).fetchone()
    assert json.loads(legacy_labels) == ["on_time"]
    assert features is None
    assert model_version is None


def test_reused_request_id_accepts_retries_but_rejects_different_instances(
    fake_model, tmp_path,
):
    client = create_app(
        model=fake_model,
        prediction_ledger_path=tmp_path / "prediction_ledger.sqlite3",
    ).test_client()
    request_payload = {
        "request_id": "retry-round",
        "mode": "live",
        "instances": [flight()],
    }

    assert client.post("/classify", json=request_payload).status_code == 200
    assert client.post("/classify", json=request_payload).status_code == 200
    changed_payload = {
        **request_payload,
        "instances": [flight(Dest="SFO")],
    }
    conflict = client.post("/classify", json=changed_payload)

    assert conflict.status_code == 409
    assert conflict.get_json()["error"] == "request_id_conflict"


def test_prediction_ledger_uses_configured_path(fake_model, tmp_path, monkeypatch):
    database = tmp_path / "persistent" / "prediction_ledger.sqlite3"
    monkeypatch.setenv("PREDICTION_LEDGER_DB_PATH", str(database))
    client = create_app(model=fake_model).test_client()

    response = client.post("/classify", json={
        "request_id": "configured-path",
        "mode": "live",
        "instances": [flight()],
    })

    assert response.status_code == 200
    assert database.is_file()


def test_delayed_labels_for_unknown_request_are_retryable(fake_model, tmp_path):
    client = create_app(
        model=fake_model,
        prediction_ledger_path=tmp_path / "prediction_ledger.sqlite3",
    ).test_client()

    response = client.post("/labels", json={
        "request_id": "not-seen",
        "mode": "live",
        "labels": ["on_time"],
        "outcomes": [{"ARR_DELAY": 0.0}],
    })

    assert response.status_code == 503
    assert response.get_json()["error"] == "prediction_not_found"


def test_delayed_labels_must_match_prediction_batch(fake_model, tmp_path):
    client = create_app(
        model=fake_model,
        prediction_ledger_path=tmp_path / "prediction_ledger.sqlite3",
    ).test_client()
    client.post("/classify", json={
        "request_id": "round-2",
        "mode": "live",
        "instances": [flight()],
    })

    response = client.post("/labels", json={
        "request_id": "round-2",
        "mode": "live",
        "labels": ["on_time", "severe_delay"],
        "outcomes": [{"ARR_DELAY": 0.0}, {"ARR_DELAY": 75.0}],
    })

    assert response.status_code == 409
    assert response.get_json()["error"] == "label_request_conflict"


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

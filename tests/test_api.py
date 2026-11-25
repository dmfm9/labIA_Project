"""HTTP contract tests for the prediction API."""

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
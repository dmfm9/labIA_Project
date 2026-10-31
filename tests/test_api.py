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


def test_classify_returns_one_prediction_per_flight_in_order(client, fake_model):
    response = client.post(
        "/classify", json={"instances": [flight(), flight(Origin="QQQ")]}
    )

    assert response.status_code == 200
    assert response.get_json() == {"classifications": ["on_time", "severe_delay"]}
    assert len(fake_model.calls) == 1
    assert list(fake_model.calls[0]["Origin"]) == ["JFK", "QQQ"]


def test_classify_accepts_future_dates_and_unseen_codes(client):
    response = client.post(
        "/classify",
        json={
            "instances": [
                flight(FlightDate="2030-05-01", Reporting_Airline="ZZ", Origin="QQQ")
            ]
        },
    )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "payload",
    [[], {}, {"wrong_key": [flight()]}, {"instances": {}}, {"instances": None}],
)
def test_missing_or_invalid_instances_field_returns_422(client, payload):
    response = client.post("/classify", json=payload)

    assert response.status_code == 422
    assert response.get_json()["error"] == "invalid_instances"


def test_classify_accepts_instances_envelope(client):
    response = client.post("/classify", json={"instances": [flight()]})

    assert response.status_code == 200
    assert response.get_json() == {"classifications": ["on_time"]}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"instances": [flight(CRSDepTime=1260)]}, "invalid_instances"),
        ({"instances": [flight(Distance=None)]}, "invalid_instances"),
        ({"instances": [42]}, "invalid_instances"),
    ],
)
def test_invalid_instances_return_422(client, payload, message):
    response = client.post("/classify", json=payload)

    assert response.status_code == 422
    assert response.get_json()["error"] == message


def test_invalid_json_returns_400(client):
    response = client.post(
        "/classify", data="{not-json}", content_type="application/json"
    )

    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_json"


def test_wrong_content_type_returns_415(client):
    response = client.post("/classify", data="[]", content_type="text/plain")

    assert response.status_code == 415
    assert response.get_json()["error"] == "unsupported_media_type"


def test_model_loading_failure_returns_503():
    app = create_app(
        model_loader=lambda: (_ for _ in ()).throw(RuntimeError("missing")),
        load_on_startup=False,
    )
    response = app.test_client().post("/classify", json={"instances": [flight()]})

    assert response.status_code == 503
    assert response.get_json()["error"] == "model_unavailable"


def test_health_loads_model_lazily():
    app = create_app(model_loader=lambda: FakeModel(), load_on_startup=False)

    response = app.test_client().get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_classify_converts_inputs_for_mlflow_schema():
    class SchemaCheckingModel:
        def predict(self, instances):
            assert instances["FlightDate"].dtype == object
            assert instances["CRSElapsedTime"].dtype == "float64"
            assert instances["Distance"].dtype == "float64"
            return ["on_time"] * len(instances)

    app = create_app(model=SchemaCheckingModel())
    response = app.test_client().post("/classify", json={"instances": [flight()]})

    assert response.status_code == 200
    assert response.get_json() == {"classifications": ["on_time"]}

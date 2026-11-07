"""End-to-end tests against a running serving container (real model loaded from MLflow).

Run by workflow 3 (Continuous Staging) after the container is healthy:
    BASE_URL=http://localhost:8080 pytest tests/test_e2e.py -v

Skipped when BASE_URL is not set, so a plain `pytest` run stays offline.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import pytest

BASE_URL = os.getenv("BASE_URL", "").rstrip("/")
TIMEOUT = float(os.getenv("E2E_TIMEOUT", "30"))
CLASS_NAMES = {"on_time", "moderate_delay", "severe_delay"}

pytestmark = pytest.mark.skipif(not BASE_URL, reason="BASE_URL not set (E2E runs only against a live API)")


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


def call(method: str, path: str, body: bytes | None = None,
         content_type: str = "application/json") -> tuple[int, dict]:
    req = urllib.request.Request(f"{BASE_URL}{path}", data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as err:
        status, raw = err.code, err.read()
    return status, json.loads(raw) if raw else {}


def classify(payload) -> tuple[int, dict]:
    return call("POST", "/classify", json.dumps(payload).encode())


def test_health_reports_model_loaded():
    status, body = call("GET", "/health")

    assert status == 200
    assert body == {"status": "ok"}


def test_classify_single_flight_returns_valid_class():
    status, body = classify({"instances": [flight()]})

    assert status == 200
    assert len(body["classifications"]) == 1
    assert body["classifications"][0] in CLASS_NAMES


def test_classify_batch_returns_one_class_per_flight():
    instances = [
        flight(),
        flight(Reporting_Airline="DL", Origin="ATL", Dest="ORD", CRSDepTime=1830, CRSArrTime=2015,
               CRSElapsedTime=105, Distance=606),
        flight(FlightDate="2027-07-04", Reporting_Airline="UA", Origin="SFO", Dest="SEA",
               CRSDepTime=600, CRSArrTime=815, CRSElapsedTime=135, Distance=679),
    ]
    status, body = classify({"instances": instances})

    assert status == 200
    assert len(body["classifications"]) == len(instances)
    assert set(body["classifications"]) <= CLASS_NAMES


def test_unseen_categories_are_handled_by_real_model():
    status, body = classify({"instances": [flight(Reporting_Airline="ZZ", Origin="QQQ", Dest="XXX")]})

    assert status == 200
    assert body["classifications"][0] in CLASS_NAMES


def test_bts_original_column_names_are_accepted():
    status, body = classify({"instances": [{
        "FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX",
        "CRS_DEP_TIME": 805, "CRS_ARR_TIME": 1200, "CRS_ELAPSED_TIME": 360, "DISTANCE": 2475,
    }]})

    assert status == 200
    assert body["classifications"][0] in CLASS_NAMES


def test_invalid_instance_returns_422():
    status, body = classify({"instances": [flight(CRSDepTime=1260)]})

    assert status == 422
    assert body["error"] == "invalid_instances"


def test_invalid_json_returns_400():
    status, body = call("POST", "/classify", b"{not-json}")

    assert status == 400
    assert body["error"] == "invalid_json"


def test_wrong_content_type_returns_415():
    status, body = call("POST", "/classify", b"{}", content_type="text/plain")

    assert status == 415
    assert body["error"] == "unsupported_media_type"

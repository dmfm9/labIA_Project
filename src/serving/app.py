"""Flask API for flight delay classification."""

from __future__ import annotations

import os
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, Response, g, jsonify, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from data.schema import CLASS_NAMES, InvalidInstances, prepare_inference_features

RETRY_SECONDS = 15  # minimum interval between model loading attempts
STRING_COLUMNS = ["FlightDate", "Reporting_Airline", "Origin", "Dest"]
DEFAULT_MAX_CONTENT_LENGTH = 1024 * 1024
DEFAULT_MAX_BATCH_SIZE = 1000
METRIC_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
EVALUATION_MODES = ("live", "sandbox")


class EvaluationRequestNotFound(Exception):
    """Delayed labels arrived for an unknown request ID."""


class EvaluationConflict(Exception):
    """A request ID was reused with inconsistent evaluation data."""


class PredictionLedger:
    """Persist predictions and delayed labels for later evaluation."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_requests (
                    request_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    instances_json TEXT NOT NULL,
                    classifications_json TEXT NOT NULL,
                    labels_json TEXT,
                    outcomes_json TEXT,
                    created_at TEXT NOT NULL,
                    labels_received_at TEXT
                )
                """
            )
            legacy_table = connection.execute(
                """
                SELECT 1 FROM sqlite_master
                WHERE type = 'table' AND name = 'leaderboard_requests'
                """
            ).fetchone()
            if legacy_table is not None:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO prediction_requests (
                        request_id, mode, instances_json, classifications_json,
                        labels_json, outcomes_json, created_at, labels_received_at
                    )
                    SELECT request_id, mode, instances_json, classifications_json,
                           labels_json, outcomes_json, created_at, labels_received_at
                    FROM leaderboard_requests
                    """
                )
            return connection
        except sqlite3.Error:
            connection.close()
            raise

    @staticmethod
    def _serialize(value: Any) -> str:
        return json.dumps(value, separators=(",", ":"), allow_nan=False)

    def record_predictions(
        self,
        request_id: str,
        mode: str,
        instances: list[dict[str, Any]],
        classifications: list[str],
    ) -> None:
        serialized_instances = self._serialize(instances)
        serialized_classifications = self._serialize(classifications)
        with self._lock:
            connection = self._connect()
            try:
                with connection:
                    existing = connection.execute(
                        """
                        SELECT mode, instances_json, classifications_json
                        FROM prediction_requests
                        WHERE request_id = ?
                        """,
                        (request_id,),
                    ).fetchone()
                    if existing is not None:
                        if existing != (
                            mode, serialized_instances, serialized_classifications,
                        ):
                            raise EvaluationConflict(
                                "request_id was already used for different predictions."
                            )
                        return
                    connection.execute(
                        """
                        INSERT INTO prediction_requests (
                            request_id, mode, instances_json, classifications_json, created_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            request_id,
                            mode,
                            serialized_instances,
                            serialized_classifications,
                            datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        ),
                    )
            finally:
                connection.close()

    def record_labels(
        self,
        request_id: str,
        mode: str,
        labels: list[str],
        outcomes: list[dict[str, Any]],
    ) -> list[str]:
        serialized_labels = self._serialize(labels)
        serialized_outcomes = self._serialize(outcomes)
        with self._lock:
            connection = self._connect()
            try:
                with connection:
                    row = connection.execute(
                        """
                        SELECT mode, instances_json, classifications_json,
                               labels_json, outcomes_json
                        FROM prediction_requests
                        WHERE request_id = ?
                        """,
                        (request_id,),
                    ).fetchone()
                    if row is None:
                        raise EvaluationRequestNotFound(request_id)

                    stored_mode, instances_json, classifications_json, old_labels, old_outcomes = row
                    classifications = json.loads(classifications_json)
                    instance_count = len(json.loads(instances_json))
                    if stored_mode != mode:
                        raise EvaluationConflict("mode does not match the original request.")
                    if len(labels) != instance_count or len(classifications) != instance_count:
                        raise EvaluationConflict(
                            "labels and outcomes must match the original request size."
                        )
                    if old_labels is not None:
                        if old_labels != serialized_labels or old_outcomes != serialized_outcomes:
                            raise EvaluationConflict(
                                "request_id already has different labels or outcomes."
                            )
                        return classifications
                    connection.execute(
                        """
                        UPDATE prediction_requests
                        SET labels_json = ?, outcomes_json = ?, labels_received_at = ?
                        WHERE request_id = ?
                        """,
                        (
                            serialized_labels,
                            serialized_outcomes,
                            datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                            request_id,
                        ),
                    )
                    return classifications
            finally:
                connection.close()


def _positive_int_setting(name: str, override: int | None, default: int) -> int:
    raw = str(override) if override is not None else os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


class ApiMetrics:
    """Small in-process Prometheus exposition for the single-worker serving container."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Counter[tuple[str, int]] = Counter()
        self._duration_buckets: Counter[tuple[str, float]] = Counter()
        self._duration_count: Counter[str] = Counter()
        self._duration_sum: Counter[str] = Counter()
        self._predictions: Counter[str] = Counter()
        self._prediction_log_skipped: Counter[str] = Counter()
        self._model_load_failures = 0

    def observe_request(self, route: str, status: int, duration: float) -> None:
        with self._lock:
            self._requests[(route, status)] += 1
            self._duration_count[route] += 1
            self._duration_sum[route] += duration
            for boundary in METRIC_BUCKETS:
                if duration <= boundary:
                    self._duration_buckets[(route, boundary)] += 1

    def observe_predictions(self, predictions: list[str]) -> None:
        with self._lock:
            self._predictions.update(predictions)

    def observe_model_load_failure(self) -> None:
        with self._lock:
            self._model_load_failures += 1

    def observe_prediction_log_skipped(self, reason: str) -> None:
        with self._lock:
            self._prediction_log_skipped[reason] += 1

    def render(self) -> str:
        with self._lock:
            requests = self._requests.copy()
            duration_buckets = self._duration_buckets.copy()
            duration_count = self._duration_count.copy()
            duration_sum = self._duration_sum.copy()
            predictions = self._predictions.copy()
            prediction_log_skipped = self._prediction_log_skipped.copy()
            load_failures = self._model_load_failures

        lines = [
            "# HELP flight_api_http_requests_total Total HTTP requests handled.",
            "# TYPE flight_api_http_requests_total counter",
        ]
        for (route, status), count in sorted(requests.items()):
            lines.append(
                f'flight_api_http_requests_total{{route="{route}",status="{status}"}} {count}'
            )
        lines += [
            "# HELP flight_api_request_duration_seconds HTTP request duration in seconds.",
            "# TYPE flight_api_request_duration_seconds histogram",
        ]
        for route in sorted(duration_count):
            for boundary in METRIC_BUCKETS:
                count = duration_buckets[(route, boundary)]
                lines.append(
                    f'flight_api_request_duration_seconds_bucket{{route="{route}",le="{boundary:g}"}} {count}'
                )
            lines.append(
                f'flight_api_request_duration_seconds_bucket{{route="{route}",le="+Inf"}} '
                f'{duration_count[route]}'
            )
            lines.append(
                f'flight_api_request_duration_seconds_sum{{route="{route}"}} {duration_sum[route]:.9f}'
            )
            lines.append(
                f'flight_api_request_duration_seconds_count{{route="{route}"}} {duration_count[route]}'
            )
        lines += [
            "# HELP flight_api_predictions_total Predictions returned by class.",
            "# TYPE flight_api_predictions_total counter",
        ]
        for name in CLASS_NAMES:
            lines.append(
                f'flight_api_predictions_total{{class="{name}"}} {predictions[name]}'
            )
        lines += [
            "# HELP flight_api_prediction_log_skipped_total Requests omitted from the prediction ledger.",
            "# TYPE flight_api_prediction_log_skipped_total counter",
        ]
        for reason, count in sorted(prediction_log_skipped.items()):
            lines.append(
                f'flight_api_prediction_log_skipped_total{{reason="{reason}"}} {count}'
            )
        lines += [
            "# HELP flight_api_model_load_failures_total Failed model load attempts.",
            "# TYPE flight_api_model_load_failures_total counter",
            f"flight_api_model_load_failures_total {load_failures}",
        ]
        return "\n".join(lines) + "\n"


def model_uri_from_env() -> str | None:
    """MODEL_URI has priority; otherwise uses the registry alias."""
    if uri := os.getenv("MODEL_URI"):
        return uri
    if name := os.getenv("MLFLOW_MODEL_NAME"):
        alias = os.getenv("MODEL_ALIAS", "production")
        return f"models:/{name}@{alias}"
    return None


def load_model(model_uri: str | None = None) -> Any:
    uri = model_uri or model_uri_from_env()
    if not uri:
        raise RuntimeError("Define MODEL_URI or MLFLOW_MODEL_NAME (+ MODEL_ALIAS).")
    import mlflow
    return mlflow.pyfunc.load_model(uri)


def _error(status: int, error: str, message: str, details: list[dict[str, Any]] | None = None):
    body: dict[str, Any] = {"error": error, "message": message}
    if details is not None:
        body["details"] = details
    return jsonify(body), status


def create_app(
    model: Any | None = None,
    model_loader: Callable[[], Any] = load_model,
    load_on_startup: bool = True,
    max_content_length: int | None = None,
    max_batch_size: int | None = None,
    prediction_log_path: str | Path | None = None,
    prediction_ledger_path: str | Path | None = None,
) -> Flask:
    app = Flask(__name__)
    max_content_length = _positive_int_setting(
        "API_MAX_CONTENT_LENGTH", max_content_length, DEFAULT_MAX_CONTENT_LENGTH,
    )
    max_batch_size = _positive_int_setting(
        "API_MAX_BATCH_SIZE", max_batch_size, DEFAULT_MAX_BATCH_SIZE,
    )
    app.config["MAX_CONTENT_LENGTH"] = max_content_length
    log_path = prediction_log_path or os.getenv("PREDICTION_LOG_PATH")
    log_path = Path(log_path) if log_path else None
    ledger_path = (
        prediction_ledger_path
        or os.getenv("PREDICTION_LEDGER_DB_PATH")
        or os.getenv("LEADERBOARD_DB_PATH")
        or "prediction_ledger.sqlite3"
    )
    prediction_ledger = PredictionLedger(ledger_path)
    metrics = ApiMetrics()
    prediction_log_lock = threading.Lock()
    state: dict[str, Any] = {"model": model, "last_attempt": float("-inf")}
    lock = threading.Lock()

    @app.before_request
    def start_request_timer():
        g.request_started_at = time.perf_counter()

    @app.after_request
    def record_request_metrics(response):
        if request.endpoint != "metrics" and hasattr(g, "request_started_at"):
            route = request.endpoint or "not_found"
            metrics.observe_request(
                route, response.status_code, time.perf_counter() - g.request_started_at,
            )
        return response

    def get_model() -> Any | None:
        """Returns the model; if it failed, it retries at most every RETRY_SECONDS in RETRY_SECONDS."""
        if state["model"] is not None:
            return state["model"]
        with lock:
            if state["model"] is None and time.monotonic() - state["last_attempt"] >= RETRY_SECONDS:
                state["last_attempt"] = time.monotonic()
                try:
                    state["model"] = model_loader()
                    app.logger.info("Model loaded.")
                except Exception:
                    metrics.observe_model_load_failure()
                    app.logger.exception("Model load failed.")
        return state["model"]

    def write_predictions(instances, record_ids: list[str], predictions: list[str]) -> None:
        if log_path is None:
            return
        rows = json.loads(instances.to_json(orient="records"))
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with prediction_log_lock:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                for record_id, row, prediction in zip(record_ids, rows, predictions):
                    handle.write(json.dumps({
                        "timestamp": timestamp,
                        "record_id": record_id,
                        **row,
                        "prediction": prediction,
                    }, separators=(",", ":"), allow_nan=False) + "\n")
                handle.flush()

    if load_on_startup:
        get_model()

    @app.errorhandler(BadRequest)
    def handle_bad_request(error: BadRequest):
        return _error(400, "invalid_json", "Request body must contain valid JSON.")

    @app.errorhandler(RequestEntityTooLarge)
    def handle_request_too_large(error: RequestEntityTooLarge):
        return _error(
            413,
            "request_too_large",
            f"Request body exceeds the {max_content_length}-byte limit.",
        )

    @app.get("/health")
    def health():
        if get_model() is None:
            return _error(503, "model_unavailable", "Prediction model is unavailable.")
        return jsonify({"status": "ok"})

    @app.get("/metrics")
    def metrics_endpoint():
        return Response(metrics.render(), mimetype="text/plain; version=0.0.4")

    @app.post("/classify")
    def classify():
        if not request.is_json:
            return _error(415, "unsupported_media_type", "Content-Type must be application/json.")

        payload = request.get_json()
        if not isinstance(payload, dict) or "instances" not in payload:
            return _error(
                422, "invalid_instances",
                'Body must be a JSON object with an "instances" array.',
                [{"index": None, "fields": ["instances"], "message": "missing or malformed"}],
            )
        raw_instances = payload["instances"]
        request_id = payload.get("request_id")
        mode = payload.get("mode")
        if request_id is not None and (
            not isinstance(request_id, str) or not request_id.strip()
        ):
            return _error(422, "invalid_request_id", "request_id must be a non-empty string.")
        if mode is not None and (
            not isinstance(mode, str) or mode not in EVALUATION_MODES
        ):
            return _error(422, "invalid_mode", 'mode must be "live" or "sandbox".')
        if request_id is not None and mode is None:
            return _error(
                422, "invalid_mode",
                'mode is required when request_id is supplied; use "live" or "sandbox".',
            )
        if isinstance(raw_instances, list) and len(raw_instances) > max_batch_size:
            return _error(
                413,
                "batch_too_large",
                f"Batch contains {len(raw_instances)} instances; maximum is {max_batch_size}.",
                [{"index": None, "fields": ["instances"], "max_instances": max_batch_size}],
            )
        try:
            instances = prepare_inference_features(payload["instances"], lenient=True)
        except InvalidInstances as error:
            return _error(422, "invalid_instances",
                          "The request contains invalid flight instances.", error.errors)

        record_ids = None
        if log_path is not None:
            if not isinstance(raw_instances, list):
                return _error(422, "invalid_instances", "Prediction logging requires an instances array.")
            if any(not isinstance(row, dict) for row in raw_instances):
                return _error(422, "invalid_instances", "Prediction logging requires object instances.")
            raw_ids = [row.get("record_id") for row in raw_instances]
            if all(value is None for value in raw_ids):
                metrics.observe_prediction_log_skipped("missing_record_id")
                app.logger.warning("Prediction log skipped: request has no record_id values.")
            elif any(not isinstance(value, (str, int)) or not str(value).strip() for value in raw_ids):
                return _error(
                    422,
                    "record_id_required",
                    "If record_id is supplied, every instance must include a non-empty record_id.",
                )
            else:
                record_ids = [str(value).strip() for value in raw_ids]
                if len(set(record_ids)) != len(record_ids):
                    return _error(422, "duplicate_record_id", "record_id values must be unique within a batch.")

        current = get_model()
        if current is None:
            return _error(503, "model_unavailable", "Prediction model is unavailable.")

        try:
            predictions = current.predict(instances.astype({c: object for c in STRING_COLUMNS}))
        except Exception:
            app.logger.exception("Prediction failed.")
            return _error(500, "prediction_failed", "The model could not classify the flights.")

        predictions = [str(p) for p in predictions]
        if len(predictions) != len(instances) or any(p not in CLASS_NAMES for p in predictions):
            app.logger.error("Model returned an invalid prediction response.")
            return _error(500, "invalid_model_response", "The model returned invalid predictions.")

        if request_id is not None:
            try:
                prediction_ledger.record_predictions(
                    request_id.strip(), mode, raw_instances, predictions,
                )
            except EvaluationConflict as error:
                return _error(409, "request_id_conflict", str(error))
            except (OSError, sqlite3.Error):
                app.logger.exception("Prediction ledger write failed.")
                return _error(
                    500, "prediction_ledger_failed",
                    "Predictions could not be saved for delayed-label matching.",
                )
            except (TypeError, ValueError):
                app.logger.exception("Prediction ledger serialization failed.")
                return _error(
                    500, "prediction_ledger_failed",
                    "Predictions could not be serialized for delayed-label matching.",
                )

        if record_ids is not None:
            try:
                write_predictions(instances, record_ids, predictions)
            except OSError:
                app.logger.exception("Prediction log write failed.")
                return _error(500, "prediction_logging_failed", "Predictions could not be saved.")
        metrics.observe_predictions(predictions)
        return jsonify({"classifications": predictions})

    @app.post("/labels")
    def labels():
        if not request.is_json:
            return _error(415, "unsupported_media_type", "Content-Type must be application/json.")

        payload = request.get_json()
        if not isinstance(payload, dict):
            return _error(422, "invalid_labels", "Body must be a JSON object.")

        request_id = payload.get("request_id")
        mode = payload.get("mode")
        raw_labels = payload.get("labels")
        outcomes = payload.get("outcomes")
        if not isinstance(request_id, str) or not request_id.strip():
            return _error(422, "invalid_request_id", "request_id must be a non-empty string.")
        if         not isinstance(mode, str) or mode not in EVALUATION_MODES:
            return _error(422, "invalid_mode", 'mode must be "live" or "sandbox".')
        if not isinstance(raw_labels, list) or not isinstance(outcomes, list):
            return _error(
                422, "invalid_labels",
                "Body must contain labels and outcomes arrays.",
            )
        if len(raw_labels) > max_batch_size:
            return _error(
                413, "batch_too_large",
                f"Batch contains {len(raw_labels)} labels; maximum is {max_batch_size}.",
            )
        if (
            not raw_labels
            or any(label not in CLASS_NAMES for label in raw_labels)
            or len(outcomes) != len(raw_labels)
            or any(not isinstance(outcome, dict) for outcome in outcomes)
        ):
            return _error(
                422, "invalid_labels",
                "Each label must be a known class and have one corresponding outcome object.",
            )

        try:
            classifications = prediction_ledger.record_labels(
                request_id.strip(), mode, raw_labels, outcomes,
            )
        except EvaluationRequestNotFound:
            return _error(
                503, "prediction_not_found",
                "No stored classification exists for this request_id; retry the delivery later.",
            )
        except EvaluationConflict as error:
            return _error(409, "label_request_conflict", str(error))
        except (OSError, sqlite3.Error):
            app.logger.exception("Delayed-label ledger write failed.")
            return _error(500, "label_ledger_failed", "Labels could not be saved.")
        except (TypeError, ValueError):
            app.logger.exception("Delayed-label serialization failed.")
            return _error(422, "invalid_labels", "Labels and outcomes must contain valid JSON values.")

        accuracy = sum(
            predicted == actual for predicted, actual in zip(classifications, raw_labels)
        ) / len(raw_labels)
        app.logger.info(
            "Delayed labels received: request_id=%s mode=%s flights=%d accuracy=%.4f",
            request_id.strip(), mode, len(raw_labels), accuracy,
        )
        return jsonify({"status": "received"})

    return app


# Only attempt to load on startup if configured (avoids noise in tests).
app = create_app(load_on_startup=model_uri_from_env() is not None)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
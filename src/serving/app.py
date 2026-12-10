"""Flask API for flight delay classification."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, Response, g, jsonify, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from data.schema import CLASS_NAMES, InvalidInstances, prepare_inference_features
from serving.metrics import ApiMetrics
from serving.prediction_ledger import LedgerConflict, PredictionLedger, RequestNotFound

RETRY_SECONDS = 15  # minimum interval between model loading attempts
STRING_COLUMNS = ["FlightDate", "Reporting_Airline", "Origin", "Dest"]
DEFAULT_MAX_CONTENT_LENGTH = 1024 * 1024
DEFAULT_MAX_BATCH_SIZE = 1000
EVALUATION_MODES = ("live", "sandbox")


def _positive_int_setting(name: str, override: int | None, default: int) -> int:
    raw = str(override) if override is not None else os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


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


def _model_identifier(model: Any, uri: str | None = None) -> str:
    metadata = getattr(model, "metadata", None)
    model_id = getattr(metadata, "model_id", None) or getattr(metadata, "model_uuid", None)
    if isinstance(model_id, str) and model_id:
        return model_id
    model_type = type(model)
    return uri or f"injected:{model_type.__module__}.{model_type.__qualname__}"


def make_predictor(model: Any) -> Callable[[Any], Any]:
    """ Usa predict_prepared se o modelo o tiver; senão o predict normal """
    try:
        return model.unwrap_python_model().predict_prepared
    except Exception:
        return lambda frame: model.predict(frame.astype({c: object for c in STRING_COLUMNS}))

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
    model_version: str | None = None,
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
        or "prediction_ledger.sqlite3"
    )
    prediction_ledger = PredictionLedger(ledger_path)
    metrics = ApiMetrics()
    prediction_log_lock = threading.Lock()
    model_uri = model_uri_from_env() if model_loader is load_model else None
    state: dict[str, Any] = {
        "model": model,
        "predict": make_predictor(model) if model is not None else None,
        "model_version": model_version or (_model_identifier(model) if model is not None else None),
        "last_attempt": float("-inf"),
    }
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
                    loaded = load_model(model_uri) if model_loader is load_model else model_loader()
                    state["predict"] = make_predictor(loaded)
                    state["model_version"] = model_version or _model_identifier(loaded, model_uri)
                    state["model"] = loaded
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
            predictions = state["predict"](instances)
        except Exception:
            app.logger.exception("Prediction failed.")
            return _error(500, "prediction_failed", "The model could not classify the flights.")
        
        predictions = [str(p) for p in predictions]
        if len(predictions) != len(instances) or any(p not in CLASS_NAMES for p in predictions):
            app.logger.error("Model returned an invalid prediction response.")
            return _error(500, "invalid_model_response", "The model returned invalid predictions.")

        if request_id is not None:
            try:
                monitoring_features = instances.astype(object).where(instances.notna(), None)
                prediction_ledger.record_predictions(
                    request_id.strip(), mode, raw_instances, predictions,
                    monitoring_features=monitoring_features.to_dict(orient="records"),
                    model_version=state["model_version"],
                )
            except LedgerConflict as error:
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
        if not isinstance(mode, str) or mode not in EVALUATION_MODES:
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
        except RequestNotFound:
            return _error(
                503, "prediction_not_found",
                "No stored classification exists for this request_id; retry the delivery later.",
            )
        except LedgerConflict as error:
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

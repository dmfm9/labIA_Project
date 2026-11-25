"""Flask API for flight delay classification."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from typing import Any

from flask import Flask, jsonify, request
from werkzeug.exceptions import BadRequest

from data.schema import CLASS_NAMES, InvalidInstances, prepare_inference_features

RETRY_SECONDS = 15  # minimum interval between model loading attempts
STRING_COLUMNS = ["FlightDate", "Reporting_Airline", "Origin", "Dest"]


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
) -> Flask:
    app = Flask(__name__)
    state: dict[str, Any] = {"model": model, "last_attempt": float("-inf")}
    lock = threading.Lock()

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
                    app.logger.exception("Model load failed.")
        return state["model"]

    if load_on_startup:
        get_model()

    @app.errorhandler(BadRequest)
    def handle_bad_request(error: BadRequest):
        return _error(400, "invalid_json", "Request body must contain valid JSON.")

    @app.get("/health")
    def health():
        if get_model() is None:
            return _error(503, "model_unavailable", "Prediction model is unavailable.")
        return jsonify({"status": "ok"})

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
        try:
            instances = prepare_inference_features(payload["instances"], lenient=True)
        except InvalidInstances as error:
            return _error(422, "invalid_instances",
                          "The request contains invalid flight instances.", error.errors)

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

        return jsonify({"classifications": predictions})
        
    return app


# Only attempt to load on startup if configured (avoids noise in tests).
app = create_app(load_on_startup=model_uri_from_env() is not None)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
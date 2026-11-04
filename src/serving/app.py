"""Flask API for flight delay classification."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import pandas as pd
from flask import Flask, jsonify, request
from werkzeug.exceptions import BadRequest

from data.schema import CLASS_NAMES, InvalidInstances, prepare_inference_features


def load_model(model_uri: str | None = None) -> Any:
    """Load the MLflow model that includes training-time preprocessing."""
    uri = model_uri or os.getenv("MODEL_URI")
    if not uri:
        raise RuntimeError("MODEL_URI is not configured.")

    try:
        import mlflow
    except ImportError as error:
        raise RuntimeError("MLflow is required to load the serving model.") from error

    return mlflow.pyfunc.load_model(uri)


def _error(
    status: int, error: str, message: str, details: list[dict[str, Any]] | None = None
):
    body: dict[str, Any] = {"error": error, "message": message}
    if details is not None:
        body["details"] = details
    return jsonify(body), status


def create_app(
    model: Any | None = None,
    model_loader: Callable[[], Any] = load_model,
    load_on_startup: bool = True,
) -> Flask:
    """Create the API application.

    ``model`` is injectable so the HTTP contract can be tested without a
    registry or a locally trained model.
    """
    app = Flask(__name__)
    state: dict[str, Any] = {"model": model, "load_error": None}

    def ensure_model() -> Any:
        if state["model"] is None and state["load_error"] is None:
            try:
                state["model"] = model_loader()
            except Exception as error:
                state["load_error"] = error
        if state["model"] is None:
            raise RuntimeError(str(state["load_error"]))
        return state["model"]

    if load_on_startup:
        ensure_model()

    @app.errorhandler(BadRequest)
    def handle_bad_request(error: BadRequest):
        return _error(400, "invalid_json", "Request body must contain valid JSON.")

    @app.get("/health")
    def health():
        if state["model"] is None:
            return _error(503, "model_unavailable", "Prediction model is unavailable.")
        return jsonify({"status": "ok"})

    @app.post("/classify")
    def classify():
        if not request.is_json:
            return _error(415, "unsupported_media_type", "Content-Type must be application/json.")

        payload = request.get_json()
        try:
            instances = prepare_inference_features(payload)
        except InvalidInstances as error:
            return _error(
                422,
                "invalid_instances",
                "The request contains invalid flight instances.",
                error.errors,
            )

        try:
            model = ensure_model()
        except RuntimeError:
            return _error(503, "model_unavailable", "Prediction model is unavailable.")

        try:
            predictions = model.predict(instances)
        except Exception:
            app.logger.exception("Prediction failed.")
            return _error(500, "prediction_failed", "The model could not classify the flights.")

        predictions = list(predictions)
        if len(predictions) != len(instances) or any(
            prediction not in CLASS_NAMES for prediction in predictions
        ):
            app.logger.error("Model returned an invalid prediction response.")
            return _error(500, "invalid_model_response", "The model returned invalid predictions.")

        return jsonify({"predictions": predictions})

    return app


app = create_app(load_on_startup=False)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))

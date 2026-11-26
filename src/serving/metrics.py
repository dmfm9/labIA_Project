"""Prometheus metrics for the serving API."""

from __future__ import annotations

import threading
from collections import Counter

from data.schema import CLASS_NAMES

METRIC_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


class ApiMetrics:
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

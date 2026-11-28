"""Persistence for predictions and their delayed outcomes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class RequestNotFound(Exception):
    """A delayed outcome arrived for an unknown request."""


class LedgerConflict(Exception):
    """A request ID was reused with inconsistent data."""


class PredictionLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._schema_ready = False

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            if not self._schema_ready:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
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
                            labels_received_at TEXT,
                            monitoring_features_json TEXT,
                            model_version TEXT
                        )
                        """
                    )
                    columns = {row[1] for row in connection.execute("PRAGMA table_info(prediction_requests)")}
                    for name in ("monitoring_features_json", "model_version"):
                        if name not in columns:
                            connection.execute(f"ALTER TABLE prediction_requests ADD COLUMN {name} TEXT")
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS prediction_requests_mode_created_at "
                        "ON prediction_requests(mode, created_at)"
                    )
                self._schema_ready = True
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
        *,
        monitoring_features: list[dict[str, Any]] | None = None,
        model_version: str | None = None,
    ) -> None:
        serialized_instances = self._serialize(instances)
        instance_fingerprint = self._serialize({
            "_prediction_ledger": {
                "count": len(instances),
                "sha256": hashlib.sha256(
                    serialized_instances.encode("utf-8")
                ).hexdigest(),
            },
        })
        serialized_classifications = self._serialize(classifications)
        serialized_features = None
        if monitoring_features is not None:
            if len(monitoring_features) != len(classifications):
                raise ValueError("Monitoring features must match the number of classifications.")
            serialized_features = self._serialize(monitoring_features)
        with self._lock:
            connection = self._connect()
            try:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    existing = connection.execute(
                        """
                        SELECT mode, instances_json, classifications_json
                        FROM prediction_requests
                        WHERE request_id = ?
                        """,
                        (request_id,),
                    ).fetchone()
                    if existing is not None:
                        stored_mode, stored_instances, stored_classifications = existing
                        if (
                            stored_mode != mode
                            or stored_instances not in (
                                serialized_instances, instance_fingerprint,
                            )
                            or stored_classifications != serialized_classifications
                        ):
                            raise LedgerConflict(
                                "request_id was already used for different predictions."
                            )
                        return
                    connection.execute(
                        """
                        INSERT INTO prediction_requests (
                            request_id, mode, instances_json, classifications_json, created_at,
                            monitoring_features_json, model_version
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            request_id,
                            mode,
                            instance_fingerprint,
                            serialized_classifications,
                            datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                            serialized_features,
                            model_version,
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
                    connection.execute("BEGIN IMMEDIATE")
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
                        raise RequestNotFound(request_id)

                    stored_mode, instances_json, classifications_json, old_labels, old_outcomes = row
                    classifications = json.loads(classifications_json)
                    stored_instances = json.loads(instances_json)
                    if isinstance(stored_instances, list):
                        instance_count = len(stored_instances)
                    else:
                        metadata = (
                            stored_instances.get("_prediction_ledger")
                            if isinstance(stored_instances, dict)
                            else None
                        )
                        if (
                            not isinstance(metadata, dict)
                            or not isinstance(metadata.get("count"), int)
                            or metadata["count"] < 0
                        ):
                            raise sqlite3.DatabaseError(
                                "Stored prediction metadata is invalid."
                            )
                        instance_count = metadata["count"]
                    if stored_mode != mode:
                        raise LedgerConflict("mode does not match the original request.")
                    if len(labels) != instance_count or len(classifications) != instance_count:
                        raise LedgerConflict(
                            "labels and outcomes must match the original request size."
                        )
                    if old_labels is not None:
                        if old_labels != serialized_labels or old_outcomes != serialized_outcomes:
                            raise LedgerConflict(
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

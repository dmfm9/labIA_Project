"""Report drift from original prediction and delayed-label batches in SQLite."""

import argparse
import hashlib
import json
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from monitor import add_monitoring_options, monitor_round, monitoring_options, read_baseline, write_report


@dataclass
class Window:
    predictions: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    labels: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    requests: int = 0
    legacy_requests: int = 0
    legacy_rows: int = 0


def _utc_timestamp(value: str) -> str:
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use an ISO 8601 date or timestamp.") from error
    timestamp = timestamp.replace(tzinfo=timestamp.tzinfo or timezone.utc)
    return timestamp.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def _read_batches(connection, mode, start, end, request_prefix) -> list[tuple]:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(prediction_requests)")}
    if not columns:
        return []

    filters = ["mode = ?"]
    parameters = [mode]
    if start is not None:
        filters.append("created_at >= ?")
        parameters.append(start)
    if end is not None:
        filters.append("created_at < ?")
        parameters.append(end)
    if request_prefix is not None:
        filters.append("substr(request_id, 1, length(?)) = ?")
        parameters.extend((request_prefix, request_prefix))

    features_column = "monitoring_features_json" if "monitoring_features_json" in columns else "NULL"
    version_column = "model_version" if "model_version" in columns else "NULL"
    return connection.execute(
        f"""
        SELECT request_id, classifications_json, labels_json, {features_column}, {version_column}
        FROM prediction_requests
        WHERE {' AND '.join(filters)}
        ORDER BY created_at, request_id
        """,
        parameters,
    ).fetchall()


def _window(batches: list[tuple]) -> Window:
    window = Window()
    for request_id, classifications, labels, features, version in batches:
        window.requests += 1
        predictions = json.loads(classifications)
        if features is None or version is None:
            window.legacy_requests += 1
            window.legacy_rows += len(predictions)
            continue

        inputs = json.loads(features)
        outcomes = json.loads(labels) if labels is not None else None
        if len(inputs) != len(predictions) or (outcomes is not None and len(outcomes) != len(inputs)):
            raise ValueError(f"Stored arrays have different lengths for request {request_id!r}.")
        for position, (flight, prediction) in enumerate(zip(inputs, predictions)):
            record_id = f"{request_id}:{position}"
            window.predictions[version].append({
                "record_id": record_id,
                **{feature: flight[feature] for feature in FEATURE_COLUMNS},
                "prediction": prediction,
            })
            if outcomes is not None:
                window.labels[version].append({"record_id": record_id, TARGET_COLUMN: outcomes[position]})
    return window


def _counts(window: Window) -> dict:
    return {
        "requests": window.requests,
        "captured_rows": sum(map(len, window.predictions.values())),
        "legacy_requests": window.legacy_requests,
        "legacy_rows": window.legacy_rows,
    }


def _label_frame(window: Window, version: str) -> pd.DataFrame:
    return pd.DataFrame(window.labels.get(version, []), columns=["record_id", TARGET_COLUMN])


def run_monitor(args: argparse.Namespace) -> dict:
    current_batches = []
    reference_batches = []
    if args.ledger.is_file():
        uri = args.ledger.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as connection, connection:
            connection.execute("BEGIN")
            current_batches = _read_batches(connection, args.mode, args.start, args.end, args.request_prefix)
            if args.reference_start:
                reference_batches = _read_batches(connection, args.mode, args.reference_start, args.reference_end, None)
    elif not args.allow_missing_ledger:
        raise FileNotFoundError(args.ledger)

    current = _window(current_batches)
    reference = _window(reference_batches)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": args.mode,
        "request_prefix": args.request_prefix,
        "window": {"start": args.start, "end": args.end, **_counts(current)},
        "reference_window": None,
        "status": "no_data",
        "models": [],
        "alerts": [],
    }
    if args.reference_start:
        summary["reference_window"] = {
            "start": args.reference_start, "end": args.reference_end, **_counts(reference),
        }

    if current.predictions:
        baseline = read_baseline(args.baseline)
        summary["status"] = "ok"
    for version, rows in sorted(current.predictions.items()):
        predictions = pd.DataFrame(rows).assign(model_version=version)
        labels = _label_frame(current, version)
        reference_labels = _label_frame(reference, version)
        comparison = {}
        if not reference_labels.empty:
            comparison = {
                "reference_predictions": pd.DataFrame(reference.predictions[version]).assign(model_version=version),
                "reference_labels": reference_labels,
            }
        report = monitor_round(
            baseline, predictions, labels if not labels.empty else None,
            **comparison,
            **monitoring_options(args),
        )
        model_dir = "model-" + hashlib.sha256(version.encode()).hexdigest()[:16]
        report["ledger"] = {
            "model_version": version,
            "mode": args.mode,
            "request_prefix": args.request_prefix,
            "window": summary["window"],
            "reference_window": summary["reference_window"],
            "reference_labeled_rows_for_model": len(reference_labels),
            "input_baseline": str(args.baseline),
        }
        write_report(args.output_dir / model_dir, report)
        summary["models"].append({
            "model_version": version,
            "prediction_rows": len(predictions),
            "labeled_rows": len(labels),
            "report": f"{model_dir}/report.json",
            "status": report["status"],
        })
        summary["alerts"].extend(f"{version}: {alert}" for alert in report["alerts"])

    if summary["alerts"]:
        summary["status"] = "alert"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "summary.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return summary


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="Training features in Parquet or CSV.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("live", "sandbox"), default="live")
    parser.add_argument("--request-prefix", help="Select current batches by a literal request ID prefix.")
    parser.add_argument("--start", type=_utc_timestamp, help="Inclusive UTC prediction timestamp.")
    parser.add_argument("--end", type=_utc_timestamp, help="Exclusive UTC prediction timestamp.")
    parser.add_argument("--reference-start", type=_utc_timestamp, help="Start of a healthy labeled window.")
    parser.add_argument("--reference-end", type=_utc_timestamp, help="End of a healthy labeled window.")
    add_monitoring_options(parser)
    parser.add_argument("--allow-missing-ledger", action="store_true", help="Report no data before the first request.")
    parser.add_argument("--fail-on-alert", action="store_true", help="Exit with status 1 after writing alert reports.")
    args = parser.parse_args(argv)
    if args.start and args.end and args.start >= args.end:
        parser.error("--start must be earlier than --end.")
    if args.reference_start or args.reference_end:
        if not (args.reference_start and args.reference_end and args.start):
            parser.error("Supply --reference-start, --reference-end, and --start together.")
        if not args.reference_start < args.reference_end <= args.start:
            parser.error("The reference window must end at or before the start of the current window.")

    summary = run_monitor(args)
    print(json.dumps(summary, indent=2))
    if args.fail_on_alert and summary["alerts"]:
        raise SystemExit(1)
    return summary


if __name__ == "__main__":
    main()

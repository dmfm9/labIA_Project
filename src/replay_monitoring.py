"""Replay a historical split through /classify and /labels in two sandbox phases."""

import argparse
import json
import math
import re
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pandas as pd

from data.schema import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN
from prepare_data import sha256_file, write_json

MODE = "sandbox"
DATASET = Path("data/processed_v2/test.parquet")


def post_json(endpoint: str, route: str, payload: dict, timeout: float) -> dict:
    request = Request(
        f"{endpoint}/{route}",
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"/{route} returned HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"Could not reach /{route}: {error.reason}") from error
    if not isinstance(body, dict):
        raise RuntimeError(f"/{route} returned an invalid response.")
    return body


def sample_inputs(dataset: Path, month: str | None, limit: int, seed: int) -> pd.DataFrame:
    filters = None
    if month:
        start = date.fromisoformat(f"{month}-01")
        end = date(start.year + start.month // 12, start.month % 12 + 1, 1)
        filters = [("FlightDate", ">=", start.isoformat()), ("FlightDate", "<", end.isoformat())]
    frame = pd.read_parquet(dataset, columns=["record_id", *FEATURE_COLUMNS], filters=filters)
    if frame.empty or frame["record_id"].isna().any() or not frame["record_id"].is_unique:
        raise ValueError("Replay data must contain flights with unique, non-missing record IDs.")
    return frame.sample(n=min(limit, len(frame)), random_state=seed).reset_index(drop=True)


def read_manifest(path: Path) -> dict:
    if not path.exists():
        raise ValueError("Run the classify phase to create a replay manifest first.")
    return json.loads(path.read_text(encoding="utf-8"))


def classify(args: argparse.Namespace, dataset_hash: str) -> int:
    flights = sample_inputs(args.dataset, args.month, args.limit, args.seed)
    batches = []
    for index, start in enumerate(range(0, len(flights), args.batch_size)):
        batch = flights.iloc[start : start + args.batch_size]
        batches.append({
            "request_id": f"replay-{args.round_id}-{index:04d}",
            "record_ids": batch["record_id"].tolist(),
        })
    manifest = {"endpoint": args.endpoint, "dataset_sha256": dataset_hash, "batches": batches}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    prediction_path = args.output_dir / "predictions.parquet"
    if manifest_path.exists() and read_manifest(manifest_path) != manifest:
        raise ValueError("This output directory contains a different replay. Choose a new round ID and directory.")
    if manifest_path.is_file() and prediction_path.is_file():
        return len(flights)

    predictions = []
    with TemporaryDirectory(dir=args.output_dir) as temp_dir:
        temp_path = Path(temp_dir)
        write_json(temp_path / "manifest.json", manifest)
        try:
            # Publish a complete manifest once, then treat it as immutable across retries.
            manifest_path.hardlink_to(temp_path / "manifest.json")
        except FileExistsError:
            if read_manifest(manifest_path) != manifest:
                raise ValueError("This output directory contains a different replay.") from None
        flights = flights.set_index("record_id", drop=False)
        for batch in batches:
            inputs = flights.loc[batch["record_ids"]].copy()
            instances = json.loads(inputs[list(FEATURE_COLUMNS)].to_json(orient="records"))
            result = post_json(args.endpoint, "classify", {
                "mode": MODE, "request_id": batch["request_id"], "instances": instances,
            }, args.timeout).get("classifications")
            if not isinstance(result, list) or len(result) != len(inputs) or any(
                item not in CLASS_NAMES for item in result
            ):
                raise RuntimeError("/classify returned invalid or misaligned predictions.")
            inputs["request_id"] = batch["request_id"]
            inputs["position"] = range(len(inputs))
            inputs["prediction"] = result
            predictions.append(inputs)
        pd.concat(predictions).to_parquet(temp_path / prediction_path.name, index=False)
        (temp_path / prediction_path.name).replace(prediction_path)
    return len(flights)


def deliver_labels(args: argparse.Namespace, dataset_hash: str) -> int:
    manifest = read_manifest(args.output_dir / "manifest.json")
    if not (args.output_dir / "predictions.parquet").is_file():
        raise ValueError("Complete the classify phase before delivering labels.")
    if manifest["endpoint"] != args.endpoint or manifest["dataset_sha256"] != dataset_hash:
        raise ValueError("Use the same endpoint and dataset as the classify phase.")

    record_ids = [record_id for batch in manifest["batches"] for record_id in batch["record_ids"]]
    labels = pd.read_parquet(
        args.dataset, columns=["record_id", TARGET_COLUMN], filters=[("record_id", "in", record_ids)],
    ).set_index("record_id")
    if (
        not labels.index.is_unique
        or set(labels.index) != set(record_ids)
        or not labels[TARGET_COLUMN].isin(CLASS_NAMES).all()
    ):
        raise ValueError("The dataset must contain one valid label for every replayed flight.")

    for batch in manifest["batches"]:
        values = labels.loc[batch["record_ids"], TARGET_COLUMN].tolist()
        result = post_json(args.endpoint, "labels", {
            "mode": MODE, "request_id": batch["request_id"], "labels": values,
            "outcomes": [{} for _ in values],
        }, args.timeout)
        if result.get("status") != "received":
            raise RuntimeError("/labels did not confirm label delivery.")

    with TemporaryDirectory(dir=args.output_dir) as temp_dir:
        temp_path = Path(temp_dir) / "labels.parquet"
        labels.loc[record_ids].reset_index().to_parquet(temp_path, index=False)
        temp_path.replace(args.output_dir / temp_path.name)
    return len(labels)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Local or staging serving base URL.")
    parser.add_argument("--dataset", type=Path, default=DATASET, help="Prepared historical Parquet split.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory unique to this replay.")
    parser.add_argument("--timeout", type=float, default=30.0)
    phases = parser.add_subparsers(dest="phase", required=True)
    classify_parser = phases.add_parser("classify", help="Send unlabeled flights and save predictions.")
    classify_parser.add_argument("--round-id", required=True, help="Unique suffix for this sandbox run.")
    classify_parser.add_argument("--month", help="Optional historical month in YYYY-MM format.")
    classify_parser.add_argument("--limit", type=int, default=5000)
    classify_parser.add_argument("--batch-size", type=int, default=500)
    classify_parser.add_argument("--seed", type=int, default=42)
    phases.add_parser("labels", help="Release labels for the saved requests in order.")
    args = parser.parse_args(argv)
    args.endpoint = args.endpoint.rstrip("/")
    endpoint = urlsplit(args.endpoint)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname or endpoint.query or endpoint.fragment:
        parser.error("--endpoint must be a serving base URL using HTTP or HTTPS.")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite.")
    if args.phase == "classify":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.round_id):
            parser.error("--round-id must be 1–64 characters using letters, numbers, underscores, or hyphens.")
        if args.limit < 1 or args.batch_size < 1:
            parser.error("--limit and --batch-size must be positive.")

    try:
        dataset_hash = sha256_file(args.dataset)
        if args.phase == "classify":
            count = classify(args, dataset_hash)
            print(f"Saved {count:,} sandbox predictions to {args.output_dir / 'predictions.parquet'}.")
        else:
            count = deliver_labels(args, dataset_hash)
            print(f"Delivered {count:,} sandbox labels. Saved {args.output_dir / 'labels.parquet'}.")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Replay failed: {error}\n")
    return count


if __name__ == "__main__":
    main()

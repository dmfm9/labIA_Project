"""Prepare monthly BTS flight data and validate its contents and provenance."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import logging
import platform
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.schema import (
    ARROW_SCHEMA,
    CLASS_NAMES,
    COLUMN_ALIASES,
    DATA_END,
    DATA_START,
    DEFAULT_TEST_START,
    DEFAULT_VALIDATION_START,
    FEATURE_COLUMNS,
    LEGACY_ARROW_SCHEMA,
    METADATA_COLUMNS,
    OPTIONAL_COLUMNS,
    PREDEPARTURE_COLUMNS,
    RAW_COLUMNS,
    SCHEMA_VERSION,
    SPLIT_NAMES,
    TARGET_COLUMN,
    normalize_columns,
    normalize_features,
    valid_features,
    valid_hhmm,
)

LOGGER = logging.getLogger(__name__)
COUNT_KEYS = (
    "input_rows",
    "excluded_cancelled_or_diverted",
    "excluded_invalid_arrival_delay",
    "excluded_invalid_features",
    "prepared_rows",
)
DEFAULT_MIN_CLASS_COUNT = 1
DEFAULT_CLASS_SHIFT_THRESHOLD = 0.05  # Five percentage points.


def parse_date(value: str | pd.Timestamp) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp):
        value = value.strftime("%Y-%m-%d")
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Dates must use YYYY-MM-DD.")
    return pd.to_datetime(value, format="%Y-%m-%d", errors="raise")


def data_period(
    data_start=DATA_START, data_end=DATA_END,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start, end = parse_date(data_start), parse_date(data_end)
    if not start < end:
        raise ValueError("data_start must be before data_end (exclusive).")
    return start, end


def split_boundaries(
    validation_start: str, test_start: str,
    data_start=DATA_START, data_end=DATA_END,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start, end = data_period(data_start, data_end)
    validation, test = parse_date(validation_start), parse_date(test_start)
    if not start < validation < test < end:
        raise ValueError("Split dates must satisfy data_start < validation < test < data_end.")
    return validation, test


def clean_chunk(
    frame: pd.DataFrame, data_start=DATA_START, data_end=DATA_END,
) -> tuple[pd.DataFrame, dict]:
    """Clean and label a chunk, keeping the original row indices.

    Set both date bounds to None to clean labelled data from later periods.
    For prediction inputs, use prepare_inference_features instead.
    """
    frame = normalize_columns(frame)
    missing = set(RAW_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    counts = dict.fromkeys(COUNT_KEYS, 0)
    counts["input_rows"] = len(frame)
    data = frame.loc[
        :, [*RAW_COLUMNS, *(name for name in OPTIONAL_COLUMNS if name in frame)]
    ].copy()
    for column in ("Cancelled", "Diverted", "ArrDelay"):
        data[column] = pd.to_numeric(data[column], errors="coerce").astype("float64")

    # Count exclusions in order so each removed row is counted once.
    eligible = data["Cancelled"].eq(0) & data["Diverted"].eq(0)
    counts["excluded_cancelled_or_diverted"] = int((~eligible).sum())
    data = data.loc[eligible].copy()
    has_delay = np.isfinite(data["ArrDelay"])
    counts["excluded_invalid_arrival_delay"] = int((~has_delay).sum())
    data = normalize_features(data.loc[has_delay].copy())

    dates = pd.to_datetime(data["FlightDate"], format="%Y-%m-%d", errors="coerce")
    if data_start is not None or data_end is not None:
        start, end = data_period(data_start, data_end)
        if (dates.notna() & ((dates < start) | (dates >= end))).any():
            raise ValueError(f"Flight dates must be in [{start:%Y-%m-%d}, {end:%Y-%m-%d}).")
    valid = valid_features(data)
    counts["excluded_invalid_features"] = int((~valid).sum())
    data = data.loc[valid].copy()

    # Keep flights with missing optional fields; store invalid values as null.
    number = pd.to_numeric(
        data.get(OPTIONAL_COLUMNS[0], pd.Series(index=data.index, dtype="float64")),
        errors="coerce",
    )
    number_valid = (
        np.isfinite(number) & number.ge(1) & number.le(np.iinfo(np.int32).max)
        & number.eq(number.round())
    )
    data[OPTIONAL_COLUMNS[0]] = number.where(number_valid).astype("Int32")
    for column in ("OriginState", "DestState"):
        values = (
            data.get(column, pd.Series(index=data.index, dtype="string"))
            .astype("string").str.strip()
        )
        data[column] = values.where(values.str.fullmatch(r"[A-Z]{2}", na=False))
    delay = data["ArrDelay"]
    data[TARGET_COLUMN] = np.select(
        [delay.lt(15), delay.lt(60)], CLASS_NAMES[:2], default=CLASS_NAMES[2],
    )
    for column in ("CRSDepTime", "CRSArrTime"):
        data[column] = data[column].astype("int32")
    counts["prepared_rows"] = len(data)
    return data.loc[:, [*PREDEPARTURE_COLUMNS, TARGET_COLUMN]], counts


def assign_splits(
    dates: pd.Series,
    validation_start: str = DEFAULT_VALIDATION_START,
    test_start: str = DEFAULT_TEST_START,
    data_start=DATA_START, data_end=DATA_END,
) -> pd.Series:
    start, end = data_period(data_start, data_end)
    validation, test = split_boundaries(validation_start, test_start, start, end)
    parsed = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    if (parsed.isna() | (parsed < start) | (parsed >= end)).any():
        raise ValueError("Splitting requires valid flight dates inside the configured data period.")
    return pd.Series(
        np.select([parsed < validation, parsed < test], SPLIT_NAMES[:2], default="test"),
        index=dates.index,
    )


def discover_files(
    input_dir: Path, data_start=DATA_START, data_end=DATA_END,
) -> list[tuple[Path, int, int]]:
    """Find one CSV for each month, raising an error for missing or repeated months."""
    start, end = data_period(data_start, data_end)
    if start.day != 1 or end.day != 1:
        raise ValueError("Monthly preparation requires data_start and data_end on the first day of a month.")
    months = pd.date_range(start.replace(day=1), end - pd.Timedelta(days=1), freq="MS")
    expected = {(date.year, date.month) for date in months}
    files = {}
    for year in sorted({year for year, _ in expected}):
        for path in sorted((Path(input_dir) / str(year)).rglob("*.csv")):
            match = re.search(r"_(\d{4})_(\d{1,2})\.csv$", path.name)
            if not match or int(match[1]) != year or not 1 <= int(match[2]) <= 12:
                raise ValueError(f"Expected a filename ending in _{year}_MONTH.csv: {path}")
            key = (year, int(match[2]))
            if key not in expected:
                continue
            if key in files:
                raise ValueError(f"More than one CSV for {key[0]}-{key[1]:02d}.")
            files[key] = path
    missing = sorted(expected - files.keys())
    if missing:
        months_text = ", ".join(f"{year}-{month:02d}" for year, month in missing)
        raise ValueError(f"Missing monthly CSV files: {months_text}")
    return [(files[key], *key) for key in sorted(files)]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def quality_policy(min_class_count: int, class_shift_threshold: float) -> dict:
    if (
        isinstance(min_class_count, bool)
        or not isinstance(min_class_count, int)
        or min_class_count < 0
    ):
        raise ValueError("min_class_count must be a non-negative integer.")
    if not 0 < class_shift_threshold <= 1:
        raise ValueError("class_shift_threshold must be greater than zero and at most one.")
    return {"min_class_count": min_class_count, "class_shift_threshold": class_shift_threshold}


def class_shift_warnings(splits: dict, threshold: float) -> list[str]:
    warnings = []
    for name in ("validation", "test"):
        for label in CLASS_NAMES:
            difference = (
                splits[name]["class_proportions"][label]
                - splits["train"]["class_proportions"][label]
            )
            if abs(difference) >= threshold:
                warnings.append(
                    f"{name}: {label} proportion differs from train by "
                    f"{difference * 100:+.2f} percentage points."
                )
    return warnings


def _inspect_dataset(
    output_dir: Path, validation: pd.Timestamp, test: pd.Timestamp,
    start: pd.Timestamp, end: pd.Timestamp, min_class_count: int,
    schema: pa.Schema, sources: list[dict] | None = None,
) -> dict:
    """Check each split's schema, values, dates and class counts."""
    periods = {"train": (start, validation), "validation": (validation, test), "test": (test, end)}
    source_hashes = {item["path"]: item["sha256"] for item in sources or []}
    result = {}
    for name in SPLIT_NAMES:
        path = output_dir / f"{name}.parquet"
        if not path.is_file():
            raise ValueError(f"Missing prepared file: {path}")
        rows, minimum, maximum = 0, None, None
        counts = dict.fromkeys(CLASS_NAMES, 0)
        first_day, last_day = periods[name]
        with pq.ParquetFile(path) as parquet:
            if not parquet.schema_arrow.equals(schema, check_metadata=False):
                raise ValueError(f"Unexpected columns or types in {name}; check the data contract.")
            for batch in parquet.iter_batches(batch_size=100_000):
                frame = batch.to_pandas()
                required = [field.name for field in schema if not field.nullable]
                if frame[required].isna().any().any() or not valid_features(frame).all():
                    raise ValueError(f"Missing or invalid feature values in {name}.")
                if not frame[TARGET_COLUMN].isin(CLASS_NAMES).all():
                    raise ValueError(f"Unknown delay class in {name}.")
                dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce")
                if not (dates.ge(first_day) & dates.lt(last_day)).all():
                    raise ValueError(f"Flight dates outside the chronological {name} split.")
                if "record_id" in frame:
                    hashes = frame["source_file"].map(source_hashes)
                    expected_ids = hashes + ":" + frame["source_row"].astype(str)
                    if (
                        hashes.isna().any() or frame["source_row"].lt(0).any()
                        or not frame["record_id"].eq(expected_ids).all()
                    ):
                        raise ValueError(f"Invalid source identity metadata in {name}.")
                    number = frame[OPTIONAL_COLUMNS[0]]
                    if (number.notna() & number.lt(1)).any():
                        raise ValueError(f"Invalid optional flight number in {name}.")
                    for column in ("OriginState", "DestState"):
                        if not (
                            frame[column].isna()
                            | frame[column].astype("string").str.fullmatch(r"[A-Z]{2}", na=False)
                        ).all():
                            raise ValueError(f"Invalid optional {column} in {name}.")
                if frame.empty:
                    continue
                first, last = frame["FlightDate"].min(), frame["FlightDate"].max()
                minimum = min(minimum, first) if minimum else first
                maximum = max(maximum, last) if maximum else last
                rows += len(frame)
                for label, count in frame[TARGET_COLUMN].value_counts().items():
                    counts[label] += int(count)
        if rows == 0:
            raise ValueError(f"The {name} split is empty.")
        for label, count in counts.items():
            if count < min_class_count:
                raise ValueError(
                    f"The {name} split has {count} {label} examples; "
                    f"at least {min_class_count} required."
                )
        result[name] = {
            "rows": rows, "min_date": minimum, "max_date": maximum,
            "class_counts": counts,
            "class_proportions": {label: count / rows for label, count in counts.items()},
        }
    return result


def prepare_dataset(
    input_dir: Path, output_dir: Path, chunk_size: int = 100_000,
    validation_start: str = DEFAULT_VALIDATION_START, test_start: str = DEFAULT_TEST_START,
    *, data_start=DATA_START, data_end=DATA_END,
    min_class_count: int = DEFAULT_MIN_CLASS_COUNT,
    class_shift_threshold: float = DEFAULT_CLASS_SHIFT_THRESHOLD,
) -> dict:
    """Prepare the monthly files and save the splits after all checks pass."""
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    start, end = data_period(data_start, data_end)
    validation, test = split_boundaries(validation_start, test_start, start, end)
    policy = quality_policy(min_class_count, class_shift_threshold)
    if output_dir.exists():
        raise FileExistsError(f"Output already exists. Choose a new output directory: {output_dir}")
    files = discover_files(input_dir, start, end)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    totals = dict.fromkeys(COUNT_KEYS, 0)
    file_reports, sources = [], []
    # Build in a temporary folder so failures leave no partial output dataset.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "processed"
        staging.mkdir()
        with ExitStack() as stack:
            writers = {
                name: stack.enter_context(
                    pq.ParquetWriter(
                        staging / f"{name}.parquet", ARROW_SCHEMA, compression="snappy"
                    )
                )
                for name in SPLIT_NAMES
            }
            for path, year, month in files:
                relative_path = path.relative_to(input_dir).as_posix()
                LOGGER.info("Preparing %d-%02d", year, month)
                source_hash = sha256_file(path)
                sources.append({
                    "path": relative_path,
                    "bytes": path.stat().st_size,
                    "sha256": source_hash,
                })
                file_counts = dict.fromkeys(COUNT_KEYS, 0)
                selected = set(RAW_COLUMNS) | set(OPTIONAL_COLUMNS) | set(COLUMN_ALIASES)
                with pd.read_csv(
                    path, usecols=lambda column: column in selected,
                    dtype="string", chunksize=chunk_size,
                ) as chunks:
                    for chunk in chunks:
                        cleaned, counts = clean_chunk(chunk, start, end)
                        for key in COUNT_KEYS:
                            file_counts[key] += counts[key]
                        if not cleaned["FlightDate"].str.startswith(f"{year}-{month:02d}-").all():
                            raise ValueError(f"Flight dates do not match the month in {path.name}.")
                        cleaned["source_file"] = relative_path
                        cleaned["source_row"] = cleaned.index.to_numpy(dtype="int64")
                        cleaned["record_id"] = source_hash + ":" + cleaned["source_row"].astype(str)
                        membership = assign_splits(
                            cleaned["FlightDate"], validation_start, test_start, start, end,
                        )
                        for name in SPLIT_NAMES:
                            part = cleaned.loc[membership.eq(name)]
                            if not part.empty:
                                writers[name].write_table(
                                    pa.Table.from_pandas(
                                        part, schema=ARROW_SCHEMA, preserve_index=False,
                                    )
                                )
                if file_counts["input_rows"] == 0:
                    raise ValueError(f"Monthly CSV contains no flight records: {path}")
                file_reports.append({"path": relative_path, **file_counts})
                for key in COUNT_KEYS:
                    totals[key] += file_counts[key]

        boundaries = {
            "validation_start": validation.strftime("%Y-%m-%d"),
            "test_start": test.strftime("%Y-%m-%d"),
        }
        period = {
            "data_start": start.strftime("%Y-%m-%d"),
            "data_end": end.strftime("%Y-%m-%d"),
        }
        checks = _inspect_dataset(
            staging, validation, test, start, end, min_class_count, ARROW_SCHEMA, sources,
        )
        warnings = class_shift_warnings(checks, class_shift_threshold)
        report = {
            "schema_version": SCHEMA_VERSION,
            **totals,
            "split_boundaries": boundaries,
            "data_period": period,
            "quality_policy": policy,
            "splits": checks,
            "warnings": warnings,
            "files": file_reports,
        }
        write_json(staging / "quality_report.json", report)
        source_code = Path(__file__).parent
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "sources": sources,
            "config": {"chunk_size": chunk_size, **boundaries, **period, **policy},
            "feature_columns": list(FEATURE_COLUMNS),
            "predeparture_columns": list(PREDEPARTURE_COLUMNS),
            "metadata_columns": list(METADATA_COLUMNS),
            "target_column": TARGET_COLUMN,
            "classes": list(CLASS_NAMES),
            "versions": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "pyarrow": pa.__version__,
            },
            "code_sha256": {
                name: sha256_file(source_code / name)
                for name in (
                    "prepare_data.py", "data/schema.py", "data/features.py", "data/quality.py",
                )
            },
            "outputs": {
                name: sha256_file(staging / name)
                for name in (*[f"{split}.parquet" for split in SPLIT_NAMES], "quality_report.json")
            },
        }
        write_json(staging / "manifest.json", manifest)
        _validate_reports(report, manifest)
        _verify_output_hashes(staging, manifest)
        staging.rename(output_dir)
    for warning in warnings:
        LOGGER.warning(warning)
    return report


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"Missing required report: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}.")
    return value


def _validate_reports(report: dict, manifest: dict) -> None:
    """Check that both reports agree on files, row counts and settings."""
    try:
        version = report["schema_version"]
        if version not in ("1.0", SCHEMA_VERSION) or manifest["schema_version"] != version:
            raise ValueError("Unsupported or inconsistent schema_version in the reports.")
        if (
            manifest["feature_columns"] != list(FEATURE_COLUMNS)
            or manifest["target_column"] != TARGET_COLUMN
            or manifest["classes"] != list(CLASS_NAMES)
        ):
            raise ValueError("The manifest does not match the shared feature/target contract.")
        config = manifest["config"]
        if any(config[key] != value for key, value in report["split_boundaries"].items()):
            raise ValueError("Split boundaries disagree between quality_report.json and manifest.json.")
        if (
            set(report["split_boundaries"]) != {"validation_start", "test_start"}
            or set(report["splits"]) != set(SPLIT_NAMES)
        ):
            raise ValueError("Incomplete split information in quality_report.json.")
        files = report["files"]
        paths = [item["path"] for item in files]
        source_paths = [item["path"] for item in manifest["sources"]]
        if (
            len(set(paths)) != len(paths)
            or len(set(source_paths)) != len(source_paths)
            or set(paths) != set(source_paths)
        ):
            raise ValueError("Source files disagree between quality_report.json and manifest.json.")
        for counts in [report, *files]:
            if any(
                isinstance(counts[key], bool)
                or not isinstance(counts[key], int)
                or counts[key] < 0
                for key in COUNT_KEYS
            ):
                raise ValueError("Quality counts must be non-negative integers.")
            if counts["input_rows"] != sum(counts[key] for key in COUNT_KEYS if key != "input_rows"):
                raise ValueError("Quality exclusions do not account for every input row.")
        if any(report[key] != sum(item[key] for item in files) for key in COUNT_KEYS):
            raise ValueError("Monthly counts do not add up to the quality report totals.")
        expected_outputs = {f"{name}.parquet" for name in SPLIT_NAMES}
        if version == SCHEMA_VERSION:
            expected_outputs.add("quality_report.json")
            if (
                manifest["predeparture_columns"] != list(PREDEPARTURE_COLUMNS)
                or manifest["metadata_columns"] != list(METADATA_COLUMNS)
            ):
                raise ValueError("The manifest does not match the prepared-data contract.")
            if any(
                config[key] != value
                for key, value in {**report["data_period"], **report["quality_policy"]}.items()
            ):
                raise ValueError("Data period or quality policy disagrees between the reports.")
        if set(manifest["outputs"]) != expected_outputs:
            raise ValueError("The manifest must contain hashes for every expected output.")
        digests = [
            *manifest["outputs"].values(),
            *(item["sha256"] for item in manifest["sources"]),
        ]
        if any(
            not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
            for value in digests
        ):
            raise ValueError("Invalid SHA-256 digest in manifest.json.")
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Malformed dataset reports: {error}") from error


def _verify_output_hashes(output_dir: Path, manifest: dict) -> None:
    for name, expected in manifest["outputs"].items():
        path = output_dir / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}; the prepared output has changed.")


def validate_dataset(
    output_dir: Path, validation_start: str | None = None, test_start: str | None = None,
    *, data_start: str | None = None, data_end: str | None = None,
    min_class_count: int | None = None, class_shift_threshold: float | None = None,
    source_dir: Path | None = None,
) -> dict:
    """Check the saved reports, records and output hashes.

    Missing options use the saved settings. Explicit dates must match them.
    Supply source_dir to check the raw files as well.
    """
    output_dir = Path(output_dir)
    saved = _read_json(output_dir / "quality_report.json")
    manifest = _read_json(output_dir / "manifest.json")
    _validate_reports(saved, manifest)
    config = {
        "data_start": "2022-01-01", "data_end": "2024-01-01",
        **saved.get("data_period", {}), **saved["split_boundaries"],
    }
    overrides = {
        "validation_start": validation_start,
        "test_start": test_start,
        "data_start": data_start,
        "data_end": data_end,
    }
    for key, value in overrides.items():
        if value is not None and parse_date(value) != parse_date(config[key]):
            raise ValueError(
                f"Requested {key} does not match the saved split boundaries or data period."
            )
    start, end = data_period(config["data_start"], config["data_end"])
    validation, test = split_boundaries(config["validation_start"], config["test_start"], start, end)
    saved_policy = saved.get("quality_policy", {})
    minimum = (
        min_class_count if min_class_count is not None
        else saved_policy.get("min_class_count", DEFAULT_MIN_CLASS_COUNT)
    )
    threshold = (
        class_shift_threshold if class_shift_threshold is not None
        else saved_policy.get("class_shift_threshold", DEFAULT_CLASS_SHIFT_THRESHOLD)
    )
    quality_policy(minimum, threshold)
    schema = ARROW_SCHEMA if saved["schema_version"] == SCHEMA_VERSION else LEGACY_ARROW_SCHEMA
    result = _inspect_dataset(
        output_dir, validation, test, start, end, minimum, schema, manifest["sources"],
    )
    for name in SPLIT_NAMES:
        expected = saved["splits"][name]
        fields = ("rows", "min_date", "max_date", "class_counts")
        if saved["schema_version"] == SCHEMA_VERSION:
            fields += ("class_proportions",)
        if any(expected.get(key) != result[name][key] for key in fields):
            raise ValueError("Prepared data does not match quality_report.json.")
    if saved["prepared_rows"] != sum(stats["rows"] for stats in result.values()):
        raise ValueError("Prepared row count does not match quality_report.json.")
    _verify_output_hashes(output_dir, manifest)
    if source_dir is not None:
        source_dir = Path(source_dir).resolve()
        for item in manifest["sources"]:
            path = (source_dir / item["path"]).resolve()
            if not path.is_relative_to(source_dir):
                raise ValueError("Source path escapes the configured input directory.")
            if (
                not path.is_file() or path.stat().st_size != item["bytes"]
                or sha256_file(path) != item["sha256"]
            ):
                raise ValueError(f"Source file does not match manifest.json: {item['path']}")
    for warning in class_shift_warnings(result, threshold):
        LOGGER.warning(warning)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--chunk-size", type=int, default=100_000)
    # Leave dates unset so --check-only can use the saved dataset settings.
    parser.add_argument("--validation-start")
    parser.add_argument("--test-start")
    parser.add_argument("--data-start")
    parser.add_argument("--data-end", help="Exclusive upper date bound.")
    parser.add_argument("--min-class-count", type=int)
    parser.add_argument(
        "--class-shift-threshold", type=float,
        help="Warn at this absolute class-proportion change; default 0.05.",
    )
    parser.add_argument(
        "--check-only", action="store_true",
        help="Validate a published dataset, including reports and hashes.",
    )
    parser.add_argument(
        "--verify-sources", action="store_true",
        help="Also verify raw source hashes with --check-only.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.verify_sources and not args.check_only:
            raise ValueError("--verify-sources requires --check-only.")
        if args.check_only:
            checks = validate_dataset(
                args.output_dir, args.validation_start, args.test_start,
                data_start=args.data_start, data_end=args.data_end,
                min_class_count=args.min_class_count, class_shift_threshold=args.class_shift_threshold,
                source_dir=args.input_dir if args.verify_sources else None,
            )
            print(json.dumps(checks, indent=2))
            return
        report = prepare_dataset(
            args.input_dir, args.output_dir, args.chunk_size,
            args.validation_start if args.validation_start is not None else DEFAULT_VALIDATION_START,
            args.test_start if args.test_start is not None else DEFAULT_TEST_START,
            data_start=args.data_start if args.data_start is not None else DATA_START,
            data_end=args.data_end if args.data_end is not None else DATA_END,
            min_class_count=(
                args.min_class_count if args.min_class_count is not None
                else DEFAULT_MIN_CLASS_COUNT
            ),
            class_shift_threshold=(
                args.class_shift_threshold if args.class_shift_threshold is not None
                else DEFAULT_CLASS_SHIFT_THRESHOLD
            ),
        )
    except (ValueError, OSError, KeyError, pa.ArrowException) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")
    LOGGER.info(
        "Prepared %s of %s rows in %s",
        f"{report['prepared_rows']:,}", f"{report['input_rows']:,}", args.output_dir,
    )
    for name, stats in report["splits"].items():
        LOGGER.info(
            "%s: %s rows (%s to %s)",
            name, f"{stats['rows']:,}", stats["min_date"], stats["max_date"],
        )


if __name__ == "__main__":
    main()

"""Prepare the downloaded 2022/2023 BTS flight data and check the results."""

import argparse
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

SCHEMA_VERSION = "1.0"
FEATURE_COLUMNS = (
    "FlightDate",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
)
TARGET_COLUMN = "delay_class"
CLASS_NAMES = ("on_time", "moderate_delay", "severe_delay")
RAW_COLUMNS = (*FEATURE_COLUMNS, "Cancelled", "Diverted", "ArrDelay")
SPLIT_NAMES = ("train", "validation", "test")
DATA_START = pd.Timestamp("2022-01-01")
DATA_END = pd.Timestamp("2024-01-01")  # exclusive

ARROW_SCHEMA = pa.schema([
    pa.field("FlightDate", pa.string(), nullable=False),
    pa.field("Reporting_Airline", pa.string(), nullable=False),
    pa.field("Origin", pa.string(), nullable=False),
    pa.field("Dest", pa.string(), nullable=False),
    pa.field("CRSDepTime", pa.int32(), nullable=False),
    pa.field("CRSArrTime", pa.int32(), nullable=False),
    pa.field("CRSElapsedTime", pa.float64(), nullable=False),
    pa.field("Distance", pa.float64(), nullable=False),
    pa.field(TARGET_COLUMN, pa.string(), nullable=False),
])


def valid_hhmm(values: pd.Series) -> pd.Series:
    """BTS times are local HHMM numbers; 2400 is also valid midnight."""
    return (
        np.isfinite(values)
        & values.ge(0)
        & values.eq(values.round())
        & ((values.lt(2400) & (values % 100).lt(60)) | values.eq(2400))
    ).fillna(False)


def valid_features(frame: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce")
    valid = dates.notna()
    for column, pattern in (
        ("Reporting_Airline", r"[A-Z0-9]{2}"),
        ("Origin", r"[A-Z]{3}"),
        ("Dest", r"[A-Z]{3}"),
    ):
        valid &= frame[column].astype("string").str.fullmatch(pattern, na=False)
    for column in ("CRSDepTime", "CRSArrTime"):
        valid &= valid_hhmm(frame[column])
    for column in ("CRSElapsedTime", "Distance"):
        valid &= np.isfinite(frame[column]) & frame[column].gt(0)
    return valid.fillna(False)


def split_boundaries(validation_start: str, test_start: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    validation = pd.to_datetime(validation_start, format="%Y-%m-%d", errors="raise")
    test = pd.to_datetime(test_start, format="%Y-%m-%d", errors="raise")
    if not DATA_START < validation < test < DATA_END:
        raise ValueError("Split dates must satisfy 2022-01-01 < validation < test < 2024-01-01.")
    return validation, test


LOGGER = logging.getLogger(__name__)
COUNT_KEYS = (
    "input_rows", "excluded_cancelled_or_diverted", "excluded_invalid_arrival_delay",
    "excluded_invalid_features", "prepared_rows",
)


def clean_chunk(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply exclusions in order so every removed row is counted only once."""
    missing = set(RAW_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    counts = dict.fromkeys(COUNT_KEYS, 0)
    counts["input_rows"] = len(frame)
    data = frame.loc[:, list(RAW_COLUMNS)].copy()
    numeric = ("Cancelled", "Diverted", "ArrDelay", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance")
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce").astype("float64")

    eligible = data["Cancelled"].eq(0) & data["Diverted"].eq(0)
    counts["excluded_cancelled_or_diverted"] = int((~eligible).sum())
    data = data.loc[eligible].copy()
    has_delay = np.isfinite(data["ArrDelay"])
    counts["excluded_invalid_arrival_delay"] = int((~has_delay).sum())
    data = data.loc[has_delay].copy()

    for column in ("FlightDate", "Reporting_Airline", "Origin", "Dest"):
        data[column] = data[column].astype("string").str.strip()
    dates = pd.to_datetime(data["FlightDate"], format="%Y-%m-%d", errors="coerce")
    if (dates.notna() & ((dates < DATA_START) | (dates >= DATA_END))).any():
        raise ValueError("Only flight dates in 2022 and 2023 are allowed.")
    data["FlightDate"] = dates.dt.strftime("%Y-%m-%d").astype("string")
    valid = valid_features(data)
    counts["excluded_invalid_features"] = int((~valid).sum())
    data = data.loc[valid].copy()

    delay = data["ArrDelay"]
    data[TARGET_COLUMN] = np.select(
        [delay.lt(15), delay.lt(60)], CLASS_NAMES[:2], default=CLASS_NAMES[2],
    )
    for column in ("CRSDepTime", "CRSArrTime"):
        data[column] = data[column].astype("int32")
    counts["prepared_rows"] = len(data)
    return data.loc[:, [*FEATURE_COLUMNS, TARGET_COLUMN]].reset_index(drop=True), counts


def assign_splits(
    dates: pd.Series,
    validation_start: str = "2023-07-01",
    test_start: str = "2023-10-01",
) -> pd.Series:
    validation, test = split_boundaries(validation_start, test_start)
    parsed = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    if (parsed.isna() | (parsed < DATA_START) | (parsed >= DATA_END)).any():
        raise ValueError("Splitting requires valid flight dates from 2022 and 2023.")
    return pd.Series(
        np.select([parsed < validation, parsed < test], SPLIT_NAMES[:2], default="test"),
        index=dates.index,
    )


def discover_files(input_dir: Path) -> list[tuple[Path, int, int]]:
    """Require one downloaded CSV for every month; don't silently omit a month."""
    files = {}
    for year in (2022, 2023):
        for path in sorted((input_dir / str(year)).rglob("*.csv")):
            match = re.search(r"_(2022|2023)_(\d{1,2})\.csv$", path.name)
            if not match or int(match[1]) != year or not 1 <= int(match[2]) <= 12:
                raise ValueError(f"Expected a filename ending in _{year}_MONTH.csv: {path}")
            key = (year, int(match[2]))
            if key in files:
                raise ValueError(f"More than one CSV for {key[0]}-{key[1]:02d}.")
            files[key] = path
    expected = {(year, month) for year in (2022, 2023) for month in range(1, 13)}
    missing = sorted(expected - files.keys())
    if missing:
        months = ", ".join(f"{year}-{month:02d}" for year, month in missing)
        raise ValueError(f"Missing monthly CSV files: {months}")
    return [(files[key], *key) for key in sorted(files)]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare_dataset(
    input_dir: Path,
    output_dir: Path,
    chunk_size: int = 100_000,
    validation_start: str = "2023-07-01",
    test_start: str = "2023-10-01",
) -> dict:
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    validation, test = split_boundaries(validation_start, test_start)
    if output_dir.exists():
        raise FileExistsError(f"Output already exists. Choose a new output directory: {output_dir}")
    files = discover_files(input_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    totals = dict.fromkeys(COUNT_KEYS, 0)
    file_reports, sources = [], []

    # Keep incomplete runs out of the final output directory.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "processed"
        staging.mkdir()
        writers = {name: pq.ParquetWriter(staging / f"{name}.parquet", ARROW_SCHEMA, compression="snappy") for name in SPLIT_NAMES}
        try:
            for path, year, month in files:
                relative_path = path.relative_to(input_dir).as_posix()
                LOGGER.info("Preparing %d-%02d", year, month)
                sources.append({"path": relative_path, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
                file_counts = dict.fromkeys(COUNT_KEYS, 0)
                chunks = pd.read_csv(path, usecols=list(RAW_COLUMNS), dtype="string", chunksize=chunk_size)
                for chunk in chunks:
                    cleaned, counts = clean_chunk(chunk)
                    for key in COUNT_KEYS:
                        file_counts[key] += counts[key]
                    # The filename is also checked against the actual eligible records.
                    if not cleaned["FlightDate"].str.startswith(f"{year}-{month:02d}-").all():
                        raise ValueError(f"Flight dates do not match the month in {path.name}.")
                    membership = assign_splits(cleaned["FlightDate"], validation_start, test_start)
                    for name in SPLIT_NAMES:
                        part = cleaned.loc[membership.eq(name)]
                        if not part.empty:
                            table = pa.Table.from_pandas(part, schema=ARROW_SCHEMA, preserve_index=False)
                            writers[name].write_table(table)
                if file_counts["input_rows"] == 0:
                    raise ValueError(f"Monthly CSV contains no flight records: {path}")
                file_reports.append({"path": relative_path, **file_counts})
                for key in COUNT_KEYS:
                    totals[key] += file_counts[key]
        finally:
            for writer in writers.values():
                writer.close()

        # Validate the actual files before publishing the output directory.
        boundaries = {"validation_start": validation.strftime("%Y-%m-%d"), "test_start": test.strftime("%Y-%m-%d")}
        checks = validate_dataset(staging, validation_start=validation_start, test_start=test_start)
        report = {"schema_version": SCHEMA_VERSION, **totals, "split_boundaries": boundaries, "splits": checks, "files": file_reports}
        write_json(staging / "quality_report.json", report)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "sources": sources,
            "config": {"chunk_size": chunk_size, **boundaries},
            "feature_columns": list(FEATURE_COLUMNS),
            "target_column": TARGET_COLUMN,
            "classes": list(CLASS_NAMES),
            "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pa.__version__},
            "code_sha256": {"prepare_data.py": sha256_file(Path(__file__))},
            "outputs": {f"{name}.parquet": sha256_file(staging / f"{name}.parquet") for name in SPLIT_NAMES},
        }
        write_json(staging / "manifest.json", manifest)
        staging.rename(output_dir)
    return report



def validate_dataset(
    output_dir: Path,
    validation_start: str | None = None,
    test_start: str | None = None,
) -> dict:
    output_dir = Path(output_dir)
    report_path = output_dir / "quality_report.json"
    saved = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
    config = saved["split_boundaries"] if saved else {}
    validation, test = split_boundaries(
        validation_start or config.get("validation_start", "2023-07-01"),
        test_start or config.get("test_start", "2023-10-01"),
    )
    periods = {"train": (DATA_START, validation), "validation": (validation, test), "test": (test, DATA_END)}
    result = {}
    for name in SPLIT_NAMES:
        path = output_dir / f"{name}.parquet"
        if not path.is_file():
            raise ValueError(f"Missing prepared file: {path}")
        rows, minimum, maximum = 0, None, None
        counts = dict.fromkeys(CLASS_NAMES, 0)
        start, end = periods[name]
        with pq.ParquetFile(path) as parquet:
            if not parquet.schema_arrow.equals(ARROW_SCHEMA, check_metadata=False):
                raise ValueError(f"Unexpected columns or types in {name}; check the data contract.")
            for batch in parquet.iter_batches(batch_size=100_000):
                frame = batch.to_pandas()
                if frame.isna().any().any() or not valid_features(frame).all():
                    raise ValueError(f"Missing or invalid feature values in {name}.")
                if not frame[TARGET_COLUMN].isin(CLASS_NAMES).all():
                    raise ValueError(f"Unknown delay class in {name}.")
                dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce")
                if not (dates.ge(start) & dates.lt(end)).all():
                    raise ValueError(f"Flight dates outside the chronological {name} split.")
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
        result[name] = {"rows": rows, "min_date": minimum, "max_date": maximum, "class_counts": counts}
    if saved:
        if saved["splits"] != result or saved["prepared_rows"] != sum(stats["rows"] for stats in result.values()):
            raise ValueError("Prepared data does not match quality_report.json.")
    return result



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--validation-start", default="2023-07-01")
    parser.add_argument("--test-start", default="2023-10-01")
    parser.add_argument("--check-only", action="store_true", help="Validate an existing output directory.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.check_only:
            print(json.dumps(validate_dataset(args.output_dir), indent=2))
            return
        report = prepare_dataset(
            args.input_dir, args.output_dir, args.chunk_size,
            args.validation_start, args.test_start,
        )
    except (ValueError, OSError, KeyError, pa.ArrowException) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")
    LOGGER.info("Prepared %s of %s rows in %s", f"{report['prepared_rows']:,}", f"{report['input_rows']:,}", args.output_dir)
    for name, stats in report["splits"].items():
        LOGGER.info("%s: %s rows (%s to %s)", name, f"{stats['rows']:,}", stats["min_date"], stats["max_date"])


if __name__ == "__main__":
    main()

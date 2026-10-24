"""Tests for data cleaning, chronological splits and the preparation commands."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import prepare_data
from data.schema import LEGACY_ARROW_SCHEMA, METADATA_COLUMNS, PREDEPARTURE_COLUMNS
from prepare_data import (
    ARROW_SCHEMA, CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN,
    assign_splits, clean_chunk, prepare_dataset, validate_dataset,
)

SCRIPT = Path(prepare_data.__file__)


def flight_record(**changes):
    record = {
        "FlightDate": "2022-01-15",
        "Reporting_Airline": "AA",
        "Origin": "JFK",
        "Dest": "LAX",
        "CRSDepTime": 900,
        "CRSArrTime": 1200,
        "CRSElapsedTime": 360,
        "Distance": 2475,
        "Cancelled": 0,
        "Diverted": 0,
        "ArrDelay": 0,
        "Flight_Number_Reporting_Airline": 123,
        "OriginState": "NY",
        "DestState": "CA",
        # These values are known only after departure and must never be features.
        "DepDelay": 12,
        "ActualElapsedTime": 375,
    }
    record.update(changes)
    return record


@pytest.fixture
def raw_flight():
    return flight_record


@pytest.fixture
def monthly_input(tmp_path: Path):
    """All 24 months, with three usable flights and one cancellation per file."""
    input_dir = tmp_path / "raw"
    for year in (2022, 2023):
        for month in range(1, 13):
            month_dir = input_dir / str(year) / f"month_{month:02d}"
            month_dir.mkdir(parents=True)
            flight_date = f"{year}-{month:02d}-15"
            records = [
                flight_record(FlightDate=flight_date, ArrDelay=delay)
                for delay in (-5, 15, 60)
            ]
            records.append(
                flight_record(FlightDate=flight_date, Cancelled=1, ArrDelay=90)
            )
            pd.DataFrame(records).to_csv(
                month_dir / f"flights_{year}_{month}.csv", index=False
            )
    return input_dir


def test_delay_classes_include_the_boundary_values(raw_flight):
    raw = pd.DataFrame(
        [raw_flight(ArrDelay=delay) for delay in (-10, 14, 15, 59, 60)]
    )

    cleaned, counts = clean_chunk(raw)

    assert cleaned[TARGET_COLUMN].tolist() == [
        "on_time",
        "on_time",
        "moderate_delay",
        "moderate_delay",
        "severe_delay",
    ]
    assert isinstance(counts, dict)


def test_cancelled_diverted_and_unknown_status_are_removed(raw_flight):
    raw = pd.DataFrame(
        [
            raw_flight(),
            raw_flight(Cancelled=1),
            raw_flight(Diverted=1),
            raw_flight(Cancelled=None),
            raw_flight(Diverted=None),
        ]
    )

    cleaned, _ = clean_chunk(raw)

    assert len(cleaned) == 1


@pytest.mark.parametrize("delay", [None, "not recorded", float("inf"), float("-inf")])
def test_arrival_delay_must_be_a_finite_number(raw_flight, delay):
    cleaned, _ = clean_chunk(pd.DataFrame([raw_flight(ArrDelay=delay)]))

    assert cleaned.empty


@pytest.mark.parametrize(
    "changes",
    [
        {"CRSDepTime": 1260},
        {"CRSArrTime": 2401},
        {"CRSDepTime": None},
        {"CRSElapsedTime": 0},
        {"Distance": -1},
        {"Origin": None},
        {"Reporting_Airline": ""},
    ],
)
def test_invalid_features_are_removed(raw_flight, changes):
    cleaned, _ = clean_chunk(pd.DataFrame([raw_flight(**changes)]))

    assert cleaned.empty


def test_bts_midnight_time_2400_is_valid(raw_flight):
    cleaned, _ = clean_chunk(
        pd.DataFrame([raw_flight(CRSDepTime=2400, CRSArrTime=600)])
    )

    assert len(cleaned) == 1


def test_only_predeparture_features_and_the_target_are_written(raw_flight):
    raw = pd.DataFrame(
        [raw_flight(ArrTime=1220, CarrierDelay=25, WeatherDelay=10)]
    )

    cleaned, _ = clean_chunk(raw)

    assert list(cleaned.columns) == [*PREDEPARTURE_COLUMNS, TARGET_COLUMN]
    assert "ArrDelay" not in cleaned.columns
    assert "DepDelay" not in cleaned.columns
    assert "ActualElapsedTime" not in cleaned.columns


def test_splits_use_dates_and_respect_boundary_days():
    dates = pd.Series(
        pd.to_datetime(
            [
                "2022-01-01",
                "2023-06-30",
                "2023-07-01",
                "2023-09-30",
                "2023-10-01",
                "2023-12-31",
            ]
        )
    )

    split = assign_splits(dates)

    assert split.tolist() == [
        "train",
        "train",
        "validation",
        "validation",
        "test",
        "test",
    ]


@pytest.mark.parametrize("date", ["2021-12-31", "2024-01-01"])
def test_dates_outside_the_project_years_fail(raw_flight, date):
    with pytest.raises(ValueError):
        clean_chunk(pd.DataFrame([raw_flight(FlightDate=date)]))


def test_quality_counts_account_for_each_input_row_once(raw_flight):
    raw = pd.DataFrame(
        [
            raw_flight(),
            raw_flight(Cancelled=1, ArrDelay=None),
            raw_flight(Diverted=1, Origin=None),
            raw_flight(ArrDelay="missing"),
            raw_flight(Distance=0),
        ]
    )

    cleaned, counts = clean_chunk(raw)

    assert len(cleaned) == 1
    assert counts == {
        "input_rows": 5,
        "excluded_cancelled_or_diverted": 2,
        "excluded_invalid_arrival_delay": 1,
        "excluded_invalid_features": 1,
        "prepared_rows": 1,
    }


def test_preparation_reads_every_month_and_splits_chronologically(monthly_input, tmp_path):
    output_dir = tmp_path / "prepared"

    summary = prepare_dataset(monthly_input, output_dir, chunk_size=2)

    assert isinstance(summary, dict)
    expected_rows = {"train": 54, "validation": 9, "test": 9}
    tables = {}
    for split_name, expected_count in expected_rows.items():
        tables[split_name] = pd.read_parquet(output_dir / f"{split_name}.parquet")
        table = tables[split_name]
        assert len(table) == expected_count
        assert list(table.columns) == ARROW_SCHEMA.names
        assert set(table[TARGET_COLUMN]) == set(CLASS_NAMES)
        assert not table.isna().any().any()
        assert table["record_id"].is_unique
        assert set(table["Flight_Number_Reporting_Airline"]) == {123}

    dates = {
        name: pd.to_datetime(table["FlightDate"]) for name, table in tables.items()
    }
    assert dates["train"].max() < dates["validation"].min()
    assert dates["validation"].max() < dates["test"].min()


def test_preparation_is_reproducible_across_chunk_sizes(monthly_input, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"

    prepare_dataset(monthly_input, first, chunk_size=2)
    prepare_dataset(monthly_input, second, chunk_size=100)

    def ordered(path):
        return (
            pd.read_parquet(path)
            .sort_values(list(FEATURE_COLUMNS) + [TARGET_COLUMN])
            .reset_index(drop=True)
        )

    for split_name in ("train", "validation", "test"):
        pd.testing.assert_frame_equal(
            ordered(first / f"{split_name}.parquet"),
            ordered(second / f"{split_name}.parquet"),
        )


def test_existing_output_is_preserved(monthly_input, tmp_path):
    output_dir = tmp_path / "already_here"
    output_dir.mkdir()
    marker = output_dir / "my_notes.txt"
    marker.write_text("keep this file", encoding="utf-8")

    with pytest.raises(FileExistsError):
        prepare_dataset(monthly_input, output_dir)

    assert marker.read_text(encoding="utf-8") == "keep this file"


def test_all_24_months_are_required(monthly_input, tmp_path):
    december = monthly_input / "2023" / "month_12" / "flights_2023_12.csv"
    december.unlink()

    with pytest.raises(ValueError):
        prepare_dataset(monthly_input, tmp_path / "incomplete_output")


def test_empty_test_split_leaves_no_partial_output(monthly_input, tmp_path):
    for month in (10, 11, 12):
        path = monthly_input / "2023" / f"month_{month}" / f"flights_2023_{month}.csv"
        table = pd.read_csv(path)
        table["Cancelled"] = 1
        table.to_csv(path, index=False)
    output_dir = tmp_path / "empty_test_output"

    with pytest.raises(ValueError, match="test split is empty"):
        prepare_dataset(monthly_input, output_dir, chunk_size=2)

    assert not output_dir.exists()
    assert list(tmp_path.glob(".prepare-*")) == []


@pytest.fixture
def prepared_input(monthly_input, tmp_path):
    output_dir = tmp_path / "prepared"
    prepare_dataset(monthly_input, output_dir, chunk_size=5)
    return output_dir


def test_valid_prepared_data_passes(prepared_input):
    report = validate_dataset(prepared_input)

    assert isinstance(report, dict)


def test_unknown_target_class_fails(prepared_input):
    path = prepared_input / "test.parquet"
    table = pd.read_parquet(path)
    table["delay_class"] = table["delay_class"].astype(str)
    table.loc[0, "delay_class"] = "very_late"
    changed = pa.Table.from_pandas(table, schema=ARROW_SCHEMA, preserve_index=False)
    pq.write_table(changed, path)

    with pytest.raises(ValueError, match="Unknown delay class"):
        validate_dataset(prepared_input)


def test_leaked_arrival_delay_column_fails(prepared_input):
    path = prepared_input / "train.parquet"
    table = pd.read_parquet(path)
    table["ArrDelay"] = 30
    table.to_parquet(path, index=False)

    with pytest.raises(ValueError, match="Unexpected columns or types"):
        validate_dataset(prepared_input)


def test_a_future_flight_in_training_fails(prepared_input):
    path = prepared_input / "train.parquet"
    table = pd.read_parquet(path)
    table.loc[0, "FlightDate"] = "2023-12-31"
    changed = pa.Table.from_pandas(table, schema=ARROW_SCHEMA, preserve_index=False)
    pq.write_table(changed, path)

    with pytest.raises(ValueError, match="chronological train split"):
        validate_dataset(prepared_input)


def test_prepare_and_validate_commands(monthly_input, tmp_path):
    output_dir = tmp_path / "cli_output"
    prepare = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input-dir",
            str(monthly_input),
            "--output-dir",
            str(output_dir),
            "--chunk-size",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert prepare.returncode == 0, prepare.stdout + prepare.stderr

    validate = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--check-only",
            "--output-dir",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert validate.returncode == 0, validate.stdout + validate.stderr
    for filename in ("manifest.json", "quality_report.json"):
        with (output_dir / filename).open(encoding="utf-8") as handle:
            assert isinstance(json.load(handle), dict)


@pytest.mark.parametrize("filename", ["manifest.json", "quality_report.json"])
def test_published_dataset_requires_both_reports(prepared_input, filename):
    (prepared_input / filename).unlink()

    with pytest.raises(ValueError, match="Missing required report"):
        validate_dataset(prepared_input)


@pytest.mark.parametrize("change", ["feature", "labels"])
def test_valid_data_changes_with_unchanged_statistics_fail_hash_check(prepared_input, change):
    path = prepared_input / "train.parquet"
    table = pd.read_parquet(path)
    if change == "feature":
        table.loc[0, "Origin"] = "BOS"
    else:
        table.loc[[0, 1], TARGET_COLUMN] = table.loc[[1, 0], TARGET_COLUMN].to_numpy()
    pq.write_table(pa.Table.from_pandas(table, schema=ARROW_SCHEMA, preserve_index=False), path)

    with pytest.raises(ValueError, match="SHA-256 mismatch for train.parquet"):
        validate_dataset(prepared_input)


def test_report_changes_fail_hash_check(prepared_input):
    path = prepared_input / "quality_report.json"
    report = json.loads(path.read_text())
    report["warnings"].append("This was not in the original report.")
    prepare_data.write_json(path, report)

    with pytest.raises(ValueError, match="SHA-256 mismatch for quality_report.json"):
        validate_dataset(prepared_input)


def test_missing_output_digest_is_rejected(prepared_input):
    path = prepared_input / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["outputs"]["train.parquet"]
    prepare_data.write_json(path, manifest)

    with pytest.raises(ValueError, match="hashes for every expected output"):
        validate_dataset(prepared_input)


def test_source_verification_is_optional_and_detects_changed_raw_data(prepared_input, monthly_input):
    validate_dataset(prepared_input, source_dir=monthly_input)
    path = next((monthly_input / "2022").rglob("*.csv"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")

    validate_dataset(prepared_input)
    with pytest.raises(ValueError, match="Source file does not match"):
        validate_dataset(prepared_input, source_dir=monthly_input)


def test_source_verification_rejects_paths_outside_input_directory(prepared_input, monthly_input):
    report_path = prepared_input / "quality_report.json"
    manifest_path = prepared_input / "manifest.json"
    report = json.loads(report_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    old_path = manifest["sources"][0]["path"]
    # Use a legacy fixture so the source-path check is tested independently of
    # the new metadata and quality-report hash checks.
    downgrade_to_legacy(prepared_input)
    report = json.loads(report_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    manifest["sources"][0]["path"] = "../outside.csv"
    next(item for item in report["files"] if item["path"] == old_path)["path"] = "../outside.csv"
    prepare_data.write_json(report_path, report)
    prepare_data.write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="Source path escapes"):
        validate_dataset(prepared_input, source_dir=monthly_input)


def test_cli_check_only_honors_explicit_split_dates(prepared_input):
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--check-only", "--output-dir", str(prepared_input),
         "--validation-start", "2023-01-01", "--test-start", "2023-07-01"],
        capture_output=True, text=True, check=False,
    )

    assert checked.returncode == 1
    assert "does not match the saved split boundaries" in checked.stderr


@pytest.mark.parametrize("date", ["not-a-date", "", "2023-02-30"])
def test_cli_check_only_rejects_invalid_explicit_dates(prepared_input, date):
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--check-only", "--output-dir", str(prepared_input), "--validation-start", date],
        capture_output=True, text=True, check=False,
    )

    assert checked.returncode == 1
    assert "Data preparation failed" in checked.stderr


def test_cli_omitted_dates_use_saved_custom_boundaries(monthly_input, tmp_path):
    output = tmp_path / "custom_dates"
    prepare_dataset(monthly_input, output, validation_start="2023-01-01", test_start="2023-07-01")

    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--check-only", "--output-dir", str(output)],
        capture_output=True, text=True, check=False,
    )
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)["train"]["max_date"] == "2022-12-15"


def downgrade_to_legacy(output_dir):
    report_path = output_dir / "quality_report.json"
    manifest_path = output_dir / "manifest.json"
    report = json.loads(report_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    report["schema_version"] = manifest["schema_version"] = "1.0"
    for name in ("train", "validation", "test"):
        path = output_dir / f"{name}.parquet"
        table = pd.read_parquet(path)[[*FEATURE_COLUMNS, TARGET_COLUMN]]
        pq.write_table(pa.Table.from_pandas(table, schema=LEGACY_ARROW_SCHEMA, preserve_index=False), path)
        manifest["outputs"][path.name] = prepare_data.sha256_file(path)
        del report["splits"][name]["class_proportions"]
    del manifest["outputs"]["quality_report.json"]
    for key in ("data_period", "quality_policy", "warnings"):
        del report[key]
    prepare_data.write_json(report_path, report)
    prepare_data.write_json(manifest_path, manifest)


def test_existing_legacy_datasets_remain_valid_and_hash_protected(prepared_input):
    downgrade_to_legacy(prepared_input)
    checks = validate_dataset(prepared_input)
    assert checks["train"]["rows"] == 54
    path = prepared_input / "train.parquet"
    table = pd.read_parquet(path)
    table.loc[0, "Origin"] = "BOS"
    pq.write_table(pa.Table.from_pandas(table, schema=LEGACY_ARROW_SCHEMA, preserve_index=False), path)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_dataset(prepared_input)


def test_optional_predeparture_fields_can_be_missing_or_invalid(raw_flight):
    raw = pd.DataFrame([raw_flight(Flight_Number_Reporting_Airline="bad", OriginState="???")])
    raw = raw.drop(columns="DestState")

    cleaned, counts = clean_chunk(raw)

    assert counts["prepared_rows"] == 1
    assert cleaned[list(PREDEPARTURE_COLUMNS[-3:])].isna().all().all()


def test_source_row_identity_survives_filtering_and_chunk_boundaries(monthly_input, tmp_path):
    path = next((monthly_input / "2022").rglob("*.csv"))
    raw = pd.read_csv(path)
    raw.loc[1, "Cancelled"] = 1
    raw.to_csv(path, index=False)
    output = tmp_path / "row_identity"
    prepare_dataset(monthly_input, output, chunk_size=2)
    table = pd.read_parquet(output / "train.parquet")
    source = path.relative_to(monthly_input).as_posix()
    rows = table.loc[table["source_file"].eq(source)]

    assert rows["source_row"].tolist() == [0, 2]
    assert rows["record_id"].tolist() == [f"{prepare_data.sha256_file(path)}:0", f"{prepare_data.sha256_file(path)}:2"]


def test_future_development_period_is_configurable(tmp_path):
    source = tmp_path / "future_raw"
    (source / "2024").mkdir(parents=True)
    for month in (1, 2, 3):
        records = [flight_record(FlightDate=f"2024-{month:02d}-15", ArrDelay=delay) for delay in (0, 15, 60)]
        pd.DataFrame(records).to_csv(source / "2024" / f"flights_2024_{month}.csv", index=False)
    output = tmp_path / "future_prepared"

    prepare_dataset(source, output, data_start="2024-01-01", data_end="2024-04-01",
                    validation_start="2024-02-01", test_start="2024-03-01")
    checks = validate_dataset(output)

    assert checks["test"]["min_date"] == "2024-03-15"


def test_missing_class_fails_unless_minimum_is_explicitly_disabled(monthly_input, tmp_path):
    for path in monthly_input.rglob("*.csv"):
        raw = pd.read_csv(path)
        raw["ArrDelay"] = 0
        raw.to_csv(path, index=False)
    failed = tmp_path / "missing_classes"

    with pytest.raises(ValueError, match="moderate_delay examples"):
        prepare_dataset(monthly_input, failed)
    assert not failed.exists()
    output = tmp_path / "allowed_missing_classes"
    prepare_dataset(monthly_input, output, min_class_count=0)
    assert validate_dataset(output)["test"]["class_counts"]["severe_delay"] == 0


def test_class_proportions_and_shift_warnings_are_saved(monthly_input, tmp_path, caplog):
    for path in (monthly_input / "2023").rglob("*.csv"):
        if "_10.csv" in path.name or "_11.csv" in path.name or "_12.csv" in path.name:
            raw = pd.read_csv(path)
            raw.loc[2, "ArrDelay"] = 0
            raw.to_csv(path, index=False)
    output = tmp_path / "shifted"

    report = prepare_dataset(monthly_input, output, min_class_count=0)

    assert report["splits"]["test"]["class_proportions"]["severe_delay"] == 0
    assert any("test: severe_delay" in warning for warning in report["warnings"])
    assert "percentage points" in caplog.text

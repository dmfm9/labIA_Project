"""BTS column names, data types and input validation."""

import numpy as np
import pandas as pd
import pyarrow as pa

SCHEMA_VERSION = "2.0"
FEATURE_COLUMNS = (
    "FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime",
    "CRSArrTime", "CRSElapsedTime", "Distance",
)
OPTIONAL_COLUMNS = ("Flight_Number_Reporting_Airline", "OriginState", "DestState")
PREDEPARTURE_COLUMNS = (*FEATURE_COLUMNS, *OPTIONAL_COLUMNS)
METADATA_COLUMNS = ("source_file", "source_row", "record_id")
TARGET_COLUMN = "delay_class"
CLASS_NAMES = ("on_time", "moderate_delay", "severe_delay")
RAW_COLUMNS = (*FEATURE_COLUMNS, "Cancelled", "Diverted", "ArrDelay")
SPLIT_NAMES = ("train", "validation", "test")
DATA_START = pd.Timestamp("2022-01-01")
DATA_END = pd.Timestamp("2024-01-01")  # exclusive
DEFAULT_VALIDATION_START = "2023-07-01"
DEFAULT_TEST_START = "2023-10-01"
NUMERIC_FEATURES = ("CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance")

# These aliases refer to the same BTS fields. Marketing-carrier codes do not.
# The assignment shows FL_DATE but does not list every evaluation input field.
COLUMN_ALIASES = {
    "FL_DATE": "FlightDate",
    "OP_UNIQUE_CARRIER": "Reporting_Airline",
    "ORIGIN": "Origin",
    "DEST": "Dest",
    "CRS_DEP_TIME": "CRSDepTime",
    "CRS_ARR_TIME": "CRSArrTime",
    "CRS_ELAPSED_TIME": "CRSElapsedTime",
    "DISTANCE": "Distance",
    "CANCELLED": "Cancelled",
    "DIVERTED": "Diverted",
    "ARR_DELAY": "ArrDelay",
    "OP_CARRIER_FL_NUM": "Flight_Number_Reporting_Airline",
    "ORIGIN_STATE_ABR": "OriginState",
    "DEST_STATE_ABR": "DestState",
}
IMPUTABLE_COLUMNS = ("CRSElapsedTime", "Distance")

_FEATURE_FIELDS = [
    pa.field("FlightDate", pa.string(), nullable=False),
    pa.field("Reporting_Airline", pa.string(), nullable=False),
    pa.field("Origin", pa.string(), nullable=False),
    pa.field("Dest", pa.string(), nullable=False),
    pa.field("CRSDepTime", pa.int32(), nullable=False),
    pa.field("CRSArrTime", pa.int32(), nullable=False),
    pa.field("CRSElapsedTime", pa.float64(), nullable=False),
    pa.field("Distance", pa.float64(), nullable=False),
]
LEGACY_ARROW_SCHEMA = pa.schema([
    *_FEATURE_FIELDS, pa.field(TARGET_COLUMN, pa.string(), nullable=False),
])
ARROW_SCHEMA = pa.schema([
    *_FEATURE_FIELDS,
    pa.field("Flight_Number_Reporting_Airline", pa.int32()),
    pa.field("OriginState", pa.string()),
    pa.field("DestState", pa.string()),
    pa.field("source_file", pa.string(), nullable=False),
    pa.field("source_row", pa.int64(), nullable=False),
    pa.field("record_id", pa.string(), nullable=False),
    pa.field(TARGET_COLUMN, pa.string(), nullable=False),
])


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Merge aliases into BTS columns, rejecting conflicts and duplicate headers."""
    if not frame.columns.is_unique:
        raise ValueError("Duplicate input column names are not allowed.")
    result = frame.copy()
    for alias, canonical in COLUMN_ALIASES.items():
        if alias not in result:
            continue
        if canonical not in result:
            result = result.rename(columns={alias: canonical})
            continue
        left, right = result[canonical], result[alias]
        overlap = left.notna() & right.notna()
        same = left.astype("string").str.strip().eq(right.astype("string").str.strip())
        if (overlap & ~same.fillna(False)).any():
            raise ValueError(f"Conflicting values for {canonical} and its alias {alias}.")
        result[canonical] = left.combine_first(right)
        result = result.drop(columns=alias)
    return result


def normalize_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert dates, codes and numbers, keeping all rows in their original order."""
    result = normalize_columns(frame)
    missing = set(FEATURE_COLUMNS) - set(result.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(sorted(missing))}")
    for column in ("FlightDate", "Reporting_Airline", "Origin", "Dest"):
        result[column] = result[column].astype("string").str.strip()
    for column in NUMERIC_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype("float64")
    dates = pd.to_datetime(result["FlightDate"], format="%Y-%m-%d", errors="coerce")
    result["FlightDate"] = dates.dt.strftime("%Y-%m-%d").astype("string")
    return result


def valid_hhmm(values: pd.Series) -> pd.Series:
    """BTS local HHMM values include 2400, meaning midnight."""
    return (
        np.isfinite(values) & values.ge(0) & values.eq(values.round())
        & ((values.lt(2400) & (values % 100).lt(60)) | values.eq(2400))
    ).fillna(False)

def feature_checks(frame, null_allowed: dict[str, pd.Series] | None = None) -> dict[str, pd.Series]:
    checks = {
        "FlightDate": pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce").notna(),
    }
    for column, pattern in (
        ("Reporting_Airline", r"[A-Z0-9]{2}(?:\(\d+\))?"),
        ("Origin", r"[A-Z]{3}"), ("Dest", r"[A-Z]{3}"),
    ):
        checks[column] = frame[column].astype("string").str.fullmatch(pattern, na=False)
    for column in ("CRSDepTime", "CRSArrTime"):
        checks[column] = valid_hhmm(frame[column])
    for column in ("CRSElapsedTime", "Distance"):
        ok = (np.isfinite(frame[column]) & frame[column].gt(0)).fillna(False)
        if null_allowed and column in null_allowed:
            ok = ok | null_allowed[column]      
        checks[column] = ok
    return checks


def valid_features(frame: pd.DataFrame, null_allowed: dict[str, pd.Series] | None = None) -> pd.Series:
    return pd.DataFrame(feature_checks(frame, null_allowed), index=frame.index).all(axis=1)


class InvalidInstances(ValueError):
    """Invalid prediction inputs; the API should return HTTP 422 for the batch."""

    def __init__(self, errors: list[dict]):
        self.errors = errors
        super().__init__(f"Invalid flight instances: {errors}")


def prepare_inference_features(
    instances: list[dict] | pd.DataFrame,
    lenient: bool = False,
) -> pd.DataFrame:
    """Validate prediction inputs, including future dates and valid unseen codes.

    Keep every row in order, or raise InvalidInstances for the batch. Error
    positions start at zero. The model's encoder must also handle unseen codes.
    """
    if not isinstance(instances, (list, pd.DataFrame)):
        raise InvalidInstances([
            {"index": None, "fields": [], "message": "instances must be an array of objects"}
        ])
    if isinstance(instances, list) and any(not isinstance(row, dict) for row in instances):
        raise InvalidInstances([
            {"index": i, "fields": [], "message": "instance must be an object"}
            for i, row in enumerate(instances) if not isinstance(row, dict)
        ])
    frame = pd.DataFrame(instances)
    if frame.empty:
        raise InvalidInstances([
            {"index": None, "fields": [], "message": "instances must not be empty"}
        ])
    null_allowed = {}
    try:
        frame = normalize_columns(frame)
        if lenient:
            for column, unknown in (("Reporting_Airline", "ZZ"), ("Origin", "UNK"), ("Dest", "UNK")):
                if column in frame:
                    blank = frame[column].isna() | frame[column].astype("string").str.strip().eq("")
                    frame.loc[blank, column] = unknown
            for column in IMPUTABLE_COLUMNS:
                if column not in frame:          # chave ausente em todos os registos = nulo
                    frame[column] = np.nan
                null_allowed[column] = frame[column].isna()   # medido ANTES do to_numeric(coerce)
        frame = normalize_features(frame)
    except ValueError as error:
        raise InvalidInstances([{"index": None, "fields": [], "message": str(error)}]) from error
    checks = feature_checks(frame, null_allowed)
    valid = pd.DataFrame(checks, index=frame.index).all(axis=1)
    errors = []
    for position in np.flatnonzero(~valid.to_numpy()):
        errors.append({
            "index": int(position),
            "fields": [name for name, ok in checks.items() if not ok.iloc[position]],
        })
    if errors:
        raise InvalidInstances(errors)
    frame = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    for column in ("CRSDepTime", "CRSArrTime"):
        frame[column] = frame[column].astype("int32")
    return frame

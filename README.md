# Flight delay classification data

Data preparation for the flight-delay project described in `mlops_project_flight.v1.1.pdf`. This repository cleans the monthly BTS files, creates labels and chronological splits, records provenance, and provides shared input validation and deterministic features for the training and serving teams. A trained model and an HTTP API are not implemented here.

## Setup: Python 3.13

Run these commands in PowerShell from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip check
```

The editable install makes `prepare_data` and `data.schema` importable from training scripts, notebooks, and the future API. Dependencies are read from `requirements.txt`; `pyproject.toml` declares Python 3.13 and configures test discovery. Activation is optional:

```powershell
.\.venv\Scripts\Activate.ps1
```

NumPy was updated from 1.26.4 to 2.2.6 for [Python 3.13 support](https://numpy.org/doc/2.3/release/2.2.6-notes.html). The existing [pandas 2.2.3 pin supports Python 3.13](https://pandas.pydata.org/docs/whatsnew/v2.2.3.html). PyArrow and pytest remain pinned. Each generated manifest records the numerical package versions actually used.

## Project structure

```text
src/prepare_data.py          Preparation, published-dataset validation, CLI
src/data/schema.py          Canonical names, aliases, schemas, input validation
src/data/features.py        Calendar and time features shared by training/serving
src/data/quality.py         Candidate duplicate-flight inspection
tests/                      Synthetic data and training/serving contract tests
dataset/2022/, dataset/2023/ Monthly source CSV files, local only
data/processed/             Earlier generated data, local only
data/processed_v2/          Suggested destination for the expanded schema
requirements.txt            Pinned dependencies
pyproject.toml              Python version, package and pytest configuration
.github/workflows/          Existing model-pipeline scaffolding
```

The existing workflows still reference API/training tests and Dockerfiles that are absent. Workflow changes are deferred; use the local test command below to validate the data implementation.

## Source data and preparation

Download the assignment's [BTS Reporting Carrier On-Time Performance data](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ), or use the [prezipped monthly archives](https://transtats.bts.gov/PREZIP/). Extract one CSV per month under `dataset/YEAR/`. Monthly subdirectories are supported. Filenames must end in `_YEAR_MONTH.csv`.

```powershell
.\.venv\Scripts\python.exe src\prepare_data.py --input-dir dataset --output-dir data/processed_v2
```

The default period is 2022-01-01 through 2023-12-31. Every month is required, and duplicate monthly files fail. The output directory must be new; existing datasets are preserved. Use `--chunk-size 50000` to reduce working memory.

Outputs:

- `train.parquet`, `validation.parquet`, and `test.parquet` with the columns described below.
- `quality_report.json` with exclusions, monthly totals, split counts, class proportions, date ranges, policy, and distribution warnings.
- `manifest.json` with source paths/sizes/hashes, configuration, code hashes, package versions, and hashes of all Parquet outputs and the quality report.

Incomplete runs stay in a temporary directory and are not published. Exclusions are applied in order so each removed row is counted exactly once:

1. Exclude records unless `Cancelled` and `Diverted` are both numeric zero.
2. Exclude missing, nonnumeric, or infinite `ArrDelay`. Negative delays are valid early arrivals.
3. Exclude invalid required pre-departure features.

| Arrival delay | Class |
| --- | --- |
| Below 15 minutes | `on_time` |
| At least 15 and below 60 minutes | `moderate_delay` |
| At least 60 minutes | `severe_delay` |

Optional fields do not cause otherwise eligible flights to be removed: missing/invalid optional values become null. Arrival outcomes, actual departure/arrival times, and delay-cause fields never become features. No rows are automatically balanced or deduplicated.

## Published-dataset validation

```powershell
.\.venv\Scripts\python.exe src\prepare_data.py --check-only --output-dir data/processed_v2
.\.venv\Scripts\python.exe src\prepare_data.py --check-only --output-dir data/processed_v2 --verify-sources --input-dir dataset
```

Both reports are required. Validation checks schemas, required values, chronological membership, class coverage, row-accounting totals, report consistency, and every recorded output SHA-256 hash. It rejects changed airports or swapped valid labels even if aggregate statistics are unchanged. `--verify-sources` additionally checks the raw files' sizes and hashes; otherwise raw files are not needed.

Omitted dates use the saved configuration, including custom boundaries. Explicit `--validation-start`, `--test-start`, `--data-start`, or `--data-end` values must match the saved dataset; invalid or conflicting values fail. These options cannot relabel an existing split.

Schema 1.0 datasets remain readable and their three Parquet hashes are checked. They lack the additional columns and quality-report hash introduced in schema 2.0. Generate a new output directory to obtain the expanded schema. The older local `comparison_audit.json` is not produced by this pipeline; the commands above provide the reproducible integrity checks.

## Shared input contract for P2 and P3

Canonical names match the downloaded Reporting Carrier CSVs. Preparation and inference share the normalizer and validation rules in `data.schema`.

| Required baseline column | Type / accepted values | Supported uppercase alias |
| --- | --- | --- |
| `FlightDate` | Real date, normalized to YYYY-MM-DD | `FL_DATE` |
| `Reporting_Airline` | Two-character code, optionally followed by a BTS numeric suffix such as PA(1) | `OP_UNIQUE_CARRIER` |
| `Origin` | Three uppercase letters | `ORIGIN` |
| `Dest` | Three uppercase letters | `DEST` |
| `CRSDepTime` | Integer local HHMM with valid hours/minutes, or 2400 | `CRS_DEP_TIME` |
| `CRSArrTime` | Same scheduled-time rules | `CRS_ARR_TIME` |
| `CRSElapsedTime` | Finite positive scheduled minutes | `CRS_ELAPSED_TIME` |
| `Distance` | Finite positive miles | `DISTANCE` |

The assignment only illustrates `FL_DATE`; it does not specify the complete evaluation payload. These aliases are supported input contracts, not confirmation of what the professor will send. Confirm field availability and carrier semantics with the professor or a sample payload before finalizing model inputs. Marketing-carrier fields are not silently substituted for reporting/operating-carrier fields. [BTS documents unique carrier codes and their historical suffixes](https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ).

A batch may mix canonical and supported alias names. Conflicting values for the same field are rejected. Unknown extra input columns are ignored by baseline feature selection. Syntactically valid unseen airline/airport values are accepted; P2's learned encoder must also handle unseen categories.

The expanded prepared dataset retains these nullable pre-departure fields:

| Column | Stored type | Alias |
| --- | --- | --- |
| `Flight_Number_Reporting_Airline` | int32, positive when present | `OP_CARRIER_FL_NUM` |
| `OriginState` | Two uppercase letters | `ORIGIN_STATE_ABR` |
| `DestState` | Two uppercase letters | `DEST_STATE_ABR` |

All eight baseline fields are non-null; scheduled times are int32, duration/distance float64, and the date/codes strings. The target `delay_class` is a non-null string. P2 can choose optional fields later, provided their availability at inference is confirmed and missing-value handling is fitted on training data.

Three additional non-null provenance columns are metadata:

- `source_file`: CSV path relative to the input directory.
- `source_row`: zero-based CSV record index before exclusions, stored as int64.
- `record_id`: source-file SHA-256 followed by a colon and the source row. Stable across chunk sizes for identical source bytes.

Do not pass provenance columns or the target to the model. Dataset record IDs trace raw records; the API must retain its own request/instance identifiers to match predictions with delayed labels.

Select baseline inputs explicitly:

```python
from data.schema import FEATURE_COLUMNS, TARGET_COLUMN

X = frame.loc[:, list(FEATURE_COLUMNS)]
y = frame[TARGET_COLUMN]
```

### Inference behavior

```python
from data.schema import InvalidInstances, prepare_inference_features

try:
    X = prepare_inference_features(payload["instances"])
except InvalidInstances as exc:
    # P3's HTTP handler should return status 422 with exc.errors.
    raise
```

Inference validation never drops or reorders records. An invalid batch raises `InvalidInstances`; row-level errors identify zero-based input positions and invalid fields. Empty/malformed batches and missing/conflicting columns also fail. The HTTP adapter still needs to be implemented by P3. For an accepted batch, P3 must return exactly one classification per instance in input order.

The shared inference validator accepts future dates. The 2022–2023 restriction belongs to development-data preparation, not the inference schema.

### Shared feature engineering

```python
from data.features import build_features

X_train = build_features(training_frame)
X_request = build_features(payload["instances"])
```

Both calls use identical deterministic transformations: month, weekday (Monday = 0), scheduled departure/arrival minutes, and sine/cosine time encodings. HHMM 0805 becomes 485 minutes; 2400 becomes 0. Airports use local times, so subtracting departure and arrival clocks does not give flight duration; use `CRSElapsedTime`.

This helper preserves categorical codes and does not fit an encoder or model. Fit learned encoding, imputation, scaling, and aggregate features using training records only, and package the fitted pipeline with the model. Historical route/airline statistics must use only earlier records available at prediction time.

## Splits, later rounds, and quality checks

| Split | Default flight dates |
| --- | --- |
| Training | January 2022–June 2023 |
| Validation | July–September 2023 |
| Test | October–December 2023 |

This holdout evaluates on later periods, matching centralized future-data evaluation. Seasonal differences are intentional but should be discussed in the report. For model selection, P2 can compare several chronological windows using new output directories and different boundaries. Rolling-origin evaluation and the final decision to refit on all development data belong to the training workflow.

For later labelled data, explicitly configure the period and split dates. For example, with January–March 2024 source files:

```powershell
.\.venv\Scripts\python.exe src\prepare_data.py --input-dir dataset --output-dir data/round_2024 --data-start 2024-01-01 --data-end 2024-04-01 --validation-start 2024-02-01 --test-start 2024-03-01
```

The upper date bound is exclusive. Monthly preparation requires month-aligned period bounds. For cleaning labelled round data without assigning splits, call `clean_chunk(frame, data_start=None, data_end=None)`; cancellation/diversion, target, and feature checks still apply.

Each split must be nonempty and contain at least one example of every class by default. Configure `--min-class-count N` for a stronger minimum, or explicitly use 0 for a small round that legitimately lacks a class. Counts and proportions are saved. A class-proportion change of at least 0.05 (five percentage points) from training creates a logged/report warning; configure `--class-shift-threshold` if needed. This diagnostic does not replace production drift/performance monitoring.

Report macro F1, per-class precision/recall, confusion matrices, and airline/origin metrics when training. Accuracy alone is misleading with these imbalanced classes.

Inspect candidate duplicates on a complete period:

```python
from data.quality import candidate_duplicate_flights

candidates = candidate_duplicate_flights(month_frame)
```

The key includes date, reporting airline, flight number, origin, destination, and scheduled departure. All matching records are returned for review. Missing flight numbers are excluded from the comparison. Do not deduplicate on the eight baseline features: different flights can share them. No duplicate is automatically removed, and this helper cannot detect duplicates across separate calls on isolated chunks.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests use synthetic monthly CSVs and require no downloads. They cover class thresholds, exclusions, provenance, chunk-size reproducibility, missing reports, changed data/hashes, custom CLI boundaries, legacy outputs, future periods, class coverage/shift warnings, aliases, invalid inference batches, midnight handling, and training/serving feature parity. CLI tests locate the script through its imported module, independently of the tests directory.

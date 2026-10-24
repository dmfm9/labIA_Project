# Flight delay classification

Data preparation for arrival-delay classification using the 2022 and 2023 BTS flight records. The package produces labelled training, validation, and test datasets and provides shared preprocessing functions.

## Setup

Python 3.13 is required. Run the following PowerShell commands from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip check
```

Dependencies are pinned in `requirements.txt`. The editable installation exposes `prepare_data` and the `data` package.

## Preparation

Source: [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ), also available as [monthly archives](https://transtats.bts.gov/PREZIP/).

Extract one CSV per month into `dataset/YEAR/`. Subdirectories are supported; filenames must end in `_YEAR_MONTH.csv`. The default period requires all 24 months of 2022 and 2023.

```powershell
.\.venv\Scripts\python.exe src\prepare_data.py --input-dir dataset --output-dir data/processed_v2
```

The output directory must be new. Processing uses chunks of 100,000 records; `--chunk-size` controls this value. Raw data and generated outputs are excluded from Git.

| Output | Contents |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | Cleaned records, labels, and provenance |
| `quality_report.json` | Exclusions, monthly totals, split counts, class proportions, and warnings |
| `manifest.json` | Source and output hashes, configuration, code hashes, and package versions |

## Cleaning and splits

Eligible records have `Cancelled = 0`, `Diverted = 0`, a finite numeric `ArrDelay`, and valid required features. Negative arrival delays remain valid. Missing or invalid optional fields become null. Exclusion counts account for each removed record once.

| Arrival delay in minutes | `delay_class` |
| --- | --- |
| Below 15 | `on_time` |
| At least 15 and below 60 | `moderate_delay` |
| At least 60 | `severe_delay` |

The default split uses `FlightDate`:

| Split | Inclusive date range | Prepared records |
| --- | --- | ---: |
| Training | 2022-01-01 to 2023-06-30 | 9,811,966 |
| Validation | 2023-07-01 to 2023-09-30 | 1,738,087 |
| Test | 2023-10-01 to 2023-12-31 | 1,725,357 |

These partitions evaluate later periods without including validation or test dates in training. Validation and test cover different seasons. The pipeline uses one configurable chronological holdout; record order within a split is not guaranteed.

`--validation-start` and `--test-start` set the split boundaries. `--data-start` and `--data-end` set the data period, with an exclusive upper bound. Monthly preparation requires period bounds on the first day of a month. The defaults are 2022-01-01 and 2024-01-01. `clean_chunk(frame, data_start=None, data_end=None)` cleans labelled records without a date restriction or split assignment.

Every split must contain at least one example per class. `--min-class-count` configures this minimum; 0 disables the class minimum. A change of at least five percentage points in any class proportion relative to training produces a warning. `--class-shift-threshold` controls this threshold, expressed as a proportion.

## Data contract

Required model inputs use canonical BTS names. The normalizer also accepts the aliases below and rejects conflicting values.

| Canonical field | Accepted values | Alias |
| --- | --- | --- |
| `FlightDate` | Real date, normalized to YYYY-MM-DD | `FL_DATE` |
| `Reporting_Airline` | Two-character code with optional numeric suffix, e.g. PA(1) | `OP_UNIQUE_CARRIER` |
| `Origin` | Three uppercase letters | `ORIGIN` |
| `Dest` | Three uppercase letters | `DEST` |
| `CRSDepTime` | Integer local HHMM or 2400 | `CRS_DEP_TIME` |
| `CRSArrTime` | Integer local HHMM or 2400 | `CRS_ARR_TIME` |
| `CRSElapsedTime` | Finite positive minutes | `CRS_ELAPSED_TIME` |
| `Distance` | Finite positive miles | `DISTANCE` |

Scheduled times are int32, duration and distance are float64, and dates and codes are strings. All required fields and the target are non-null.

The dataset also retains nullable `Flight_Number_Reporting_Airline` (positive int32), `OriginState`, and `DestState` (two-letter strings). Their aliases are `OP_CARRIER_FL_NUM`, `ORIGIN_STATE_ABR`, and `DEST_STATE_ABR`.

Provenance fields are `source_file` (relative CSV path), `source_row` (zero-based record index before exclusions), and `record_id` (source SHA-256 followed by a colon and the row index). They are separate from model inputs.

The assignment illustrates `FL_DATE` but does not define the complete evaluation payload. Supported aliases do not establish field availability in that payload.

## Shared preprocessing

`src/data/schema.py` defines `FEATURE_COLUMNS`, `CLASS_NAMES`, schemas, aliases, and validation rules.

```python
from data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from data.features import build_features

X_raw = frame.loc[:, list(FEATURE_COLUMNS)]
y = frame[TARGET_COLUMN]
X = build_features(X_raw)
```

`build_features` derives month, weekday, scheduled minutes, and sine/cosine time encodings from the current record. HHMM 0805 becomes 485 minutes; 2400 becomes 0. The function performs no fitting and excludes labels and provenance fields.

`prepare_inference_features(instances)` accepts future dates and valid unseen airline/airport codes. Accepted batches retain every record in input order. Invalid batches raise `InvalidInstances` with validation details and record positions where applicable.

`data.quality.candidate_duplicate_flights(frame)` returns records sharing a complete key of date, airline, flight number, origin, destination, and scheduled departure. It compares all records supplied in the call, excludes missing flight numbers, and does not remove records automatically.

## Validation and tests

```powershell
.\.venv\Scripts\python.exe src\prepare_data.py --check-only --output-dir data/processed_v2
.\.venv\Scripts\python.exe src\prepare_data.py --check-only --output-dir data/processed_v2 --verify-sources --input-dir dataset
.\.venv\Scripts\python.exe -m pytest -q
```

Validation requires both reports and checks schemas, values, split membership, class coverage, row counts, and output SHA-256 hashes. `--verify-sources` also checks raw files. Omitted dates use saved settings; explicit dates must match them. Schema versions 1.0 and 2.0 are supported.

Tests use synthetic data and cover cleaning, split boundaries, reproducibility, integrity checks, aliases, future dates, and training/inference feature consistency.

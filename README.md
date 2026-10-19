# Flight delay classification

Data preparation for flight delay classification using the 2022 and 2023 BTS Airline On-Time Performance records. The pipeline cleans the monthly CSV files, assigns delay classes, and creates chronological training, validation, and test datasets.

The repository currently contains the data preparation script, its tests, and a GitHub Actions test workflow. Model training and serving are outside the current implementation.

## Project structure

```text
.github/workflows/tests.yml   Automated tests
dataset/2022/                Monthly source CSV files for 2022 (local only)
dataset/2023/                Monthly source CSV files for 2023 (local only)
src/prepare_data.py          Data preparation and validation
src/test_prepare_data.py     Preparation tests
data/processed/              Generated datasets and reports (local only)
requirements.txt            Python dependencies
```

## Setup

Python 3.11 is required. Run the following commands in PowerShell from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

These commands use the environment's Python executable directly, so activation is optional. For an activated PowerShell session:

```powershell
.\.venv\Scripts\Activate.ps1
```

After activation, `python` refers to the virtual environment's interpreter. If PowerShell blocks activation, the commands using `.\.venv\Scripts\python.exe` still work.

## Source data

The source is the [BTS Airline On-Time Performance dataset](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ) specified in the assignment. Preparation requires one extracted CSV for each of the 24 months in 2022 and 2023.

It's easier to download from here: https://transtats.bts.gov/PREZIP/

Search for On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2022_ and On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2023_

The script searches recursively inside `dataset/2022/` and `dataset/2023/` for filenames ending in `_YEAR_MONTH.csv`. Extracted monthly subfolders can remain in place. Missing months and duplicate monthly files cause preparation to fail. Dates in retained records must match the month in the filename.

Raw downloads, the virtual environment, and generated datasets are excluded from Git. A fresh clone requires the source CSV files to be downloaded separately.

## Run preparation

From the repository root:

```powershell
.\.venv\Scripts\python.exe src\prepare_data.py --input-dir dataset --output-dir data/processed
```

The script processes 100,000 rows at a time and produces:

- `train.parquet`, `validation.parquet`, and `test.parquet`
- `quality_report.json` with exclusions, row counts, class counts, and date ranges
- `manifest.json` with source paths, SHA-256 hashes, settings, code and output hashes, and package versions

Preparation validates the generated files before completing the run. The output directory must be new; existing results are preserved. A repeat run can use a different destination, such as `--output-dir data/processed_run2`. The `--chunk-size 50000` option reduces the number of rows processed at once.

## Validation and tests

Validate an existing prepared dataset:

```powershell
.\.venv\Scripts\python.exe src\prepare_data.py --check-only --output-dir data/processed
```

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests use small CSV fixtures and do not require the downloaded data. GitHub Actions installs `requirements.txt` and runs `python -m pytest` on pushes and pull requests. The workflow also supports manual runs from the Actions tab once it is on the default branch. Pytest discovers additional tests that follow its naming conventions.

## Preparation rules

Records are retained only when `Cancelled` and `Diverted` are both present and zero, and `ArrDelay` is numeric and finite. Negative delays represent early arrivals and remain valid.

| Arrival delay | Target class |
| --- | --- |
| Below 15 minutes | `on_time` |
| At least 15 and below 60 minutes | `moderate_delay` |
| At least 60 minutes | `severe_delay` |

Records with invalid selected features are removed after the status and arrival-delay checks. Each exclusion is counted once, in that order. The output contains the eight features listed below and the target. Actual arrival delay and other information known only after departure are excluded from the features.

Preparation does not balance classes, remove duplicates, scale or encode features, or clip valid delays.

| Split | Default flight dates |
| --- | --- |
| Training | January 2022 to June 2023 |
| Validation | July to September 2023 |
| Test | October to December 2023 |

Splits use `FlightDate` to keep later flights out of training, matching the assignment's evaluation on future periods. Records are not shuffled, and sorting within a split is not guaranteed. The boundaries can be changed with `--validation-start YYYY-MM-DD --test-start YYYY-MM-DD`. The assignment's API example uses `FL_DATE`; the downloaded CSV files use `FlightDate`.

## Prepared data format

All fields are required and non-null. Feature names match the downloaded CSV headers.

| Column | Stored type | Meaning and accepted values |
| --- | --- | --- |
| `FlightDate` | string | Flight date as `YYYY-MM-DD`; a real date in 2022 or 2023. |
| `Reporting_Airline` | string | Reporting airline code matching `[A-Z0-9]{2}`. |
| `Origin` | string | Origin airport code matching `[A-Z]{3}`. |
| `Dest` | string | Destination airport code matching `[A-Z]{3}`. |
| `CRSDepTime` | int32 | Scheduled local departure as HHMM; valid hours and minutes, or `2400`. |
| `CRSArrTime` | int32 | Scheduled local arrival, with the same time rules. |
| `CRSElapsedTime` | float64 | Scheduled duration in minutes; finite and greater than zero. |
| `Distance` | float64 | Flight distance in miles; finite and greater than zero. |
| `delay_class` | string | Target: `on_time`, `moderate_delay`, or `severe_delay`. |

Times are stored as numbers, so `0805` becomes `805`. Each airport uses its local time; `CRSElapsedTime` provides the scheduled duration. All eight features are available before scheduled departure.

For model training, the feature and target columns can be separated as follows:

```python
X = frame.drop(columns="delay_class")
y = frame["delay_class"]
```

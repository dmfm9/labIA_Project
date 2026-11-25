# Flight delay classification

This project prepares the 2022 and 2023 BTS flight records for arrival-delay classification. It cleans and labels the records, splits them by date, and shares input validation and feature preparation between training and prediction.

## Files

| Path | Purpose |
| --- | --- |
| `src/prepare_data.py` | Read monthly CSVs, clean and label flights, write the splits, and check saved datasets |
| `src/data/schema.py` | Define columns, types, aliases, and input validation |
| `src/data/features.py` | Build calendar and scheduled-time features for training and prediction |
| `src/data/quality.py` | Find possible duplicate flights for review |
| `src/train.py` | Select the LightGBM, XGBoost, or random-forest trainer |
| `src/train_*.py` | Train a model, evaluate it, log it to MLflow, and write a report |
| `src/tune_*.py` | Tune each model family with Optuna |
| `src/monitor.py` | Report round-level input drift and delayed-label performance |
| `src/score_endpoint.py` | Capture deployed endpoint predictions with stable record IDs |
| `src/serving/app.py` | Flask API for health checks and batch classification |
| `model-promotion/promote_model.py` | Apply MLflow aliases and production quality gates |
| `.github/workflows/` | CI, training, staging, and production deployment workflows |
| `tests/` | Check cleaning, splits, saved outputs, and prediction inputs using small synthetic datasets |
| `dataset/` | Local BTS downloads, ignored by Git |
| `data/` | Prepared datasets and reports, ignored by Git |

The BTS archives include a `readme.html` with field descriptions. The code only reads CSV files, so these HTML files are optional references. They are already ignored with the rest of `dataset/`.

Keep `tests/` in Git so everyone can run the same checks. Generated files such as `__pycache__/`, `.pytest_cache/`, and coverage reports are already ignored.

## Setup

Python 3.13 is required. Run the following PowerShell commands from the
repository root. First, create a virtual environment, activate it, and
install the project dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip check
```

After activation, the terminal prompt includes `(.venv)`. Run the project
commands, including the tests and API, in this activated terminal. If
PowerShell blocks activation, allow it for the current terminal with:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

`requirements.txt` pins the dependencies. The editable installation makes
`prepare_data` and the `data` package available for import. To leave the
virtual environment, run `deactivate`.

## Preparation

Source: [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ), also available as [monthly archives](https://transtats.bts.gov/PREZIP/).

Extract one CSV per month into `dataset/YEAR/`. Subdirectories are supported; filenames must end in `_YEAR_MONTH.csv`. The default period requires all 24 months of 2022 and 2023.

```powershell
python src\prepare_data.py --input-dir dataset --output-dir data/processed_v2
```

The output directory must be new. Processing uses chunks of 100,000 records; `--chunk-size` controls this value. Raw data and generated outputs are excluded from Git.

| Output | Contents |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | Cleaned records, labels, and provenance |
| `quality_report.json` | Exclusions, monthly totals, split counts, class proportions, and warnings |
| `manifest.json` | Source and output hashes, configuration, code hashes, and package versions |

## Cleaning and splits

The cleaner keeps flights with `Cancelled = 0`, `Diverted = 0`, a finite numeric `ArrDelay`, and valid required features. Negative delays mean an early arrival and remain valid. Missing or invalid optional fields become null. Each removed record is counted once in the exclusion totals.

| Arrival delay in minutes | `delay_class` |
| --- | --- |
| Below 15 | `on_time` |
| At least 15 and below 60 | `moderate_delay` |
| At least 60 | `severe_delay` |

The default split uses `FlightDate`. The counts below are from the current
2022-2023 prepared-data snapshot;

| Split | Inclusive date range | Prepared records |
| --- | --- | ---: |
| Training | 2022-01-01 to 2023-06-30 | 9,811,966 |
| Validation | 2023-07-01 to 2023-09-30 | 1,738,087 |
| Test | 2023-10-01 to 2023-12-31 | 1,725,357 |

Training uses the earliest dates, followed by validation and then test. Validation and test cover different seasons. This is a single chronological split with configurable boundaries; record order within a split is not guaranteed.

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

Each record can be traced back to its source through `source_file` (relative CSV path), `source_row` (zero-based record index before exclusions), and `record_id` (source SHA-256 followed by a colon and the row index). These fields are separate from model inputs.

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

`build_features` calculates month, weekday, scheduled minutes, and sine/cosine time encodings for each flight. HHMM 0805 becomes 485 minutes; 2400 becomes 0. The function does not fit anything and leaves out labels and source-tracking fields.

`prepare_inference_features(instances)` accepts future dates and valid unseen airline/airport codes. It keeps every record in input order or raises `InvalidInstances` with validation details and record positions where applicable.

`data.quality.candidate_duplicate_flights(frame)` returns records sharing a complete key of date, airline, flight number, origin, destination, and scheduled departure. It compares all records supplied in the call, excludes missing flight numbers, and does not remove records automatically.

## Training

`src/train.py` is the CI/CD entry point and selects one of the three trainers.
The individual trainers train on the prepared splits, log parameters, metrics,
and a raw-input MLflow model, and write a results report. All trainers expose
the same data, sampling, class-weight, and evaluation options.

```powershell
python src\train.py --model lightgbm --class-weight balanced
# Or call a trainer directly:
python src\train_lightgbm.py --class-weight balanced
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--data-dir` | `data/processed_v2` | Prepared parquet splits |
| `--output-dir` | `outputs` | Reports go to `OUTPUT_DIR/<run id>/` |
| `--sample` | `1000000` | Training rows sampled; `0` uses all |
| `--class-weight` | `balanced` | `balanced` or `none` |
| `--n-estimators` | `2000` | Upper bound; early stopping on validation picks the final count |
| `--evaluate-test` | off | Also scores the test split; reserve for the final model |

Each run writes `report.json`, `report.md`, and `confusion_matrix_<split>.csv` (rows are true classes, columns predicted) and logs them under the run's `report/` artifacts. Metrics are logged per split, e.g. `validation_macro_f1` and `validation_recall_severe_delay`.

Besides accuracy, balanced accuracy, macro-F1, and per-class precision/recall/F1, each split reports quadratic weighted kappa (the classes are ordered, so `on_time` predicted as `severe_delay` costs more than as `moderate_delay`), macro one-vs-rest ROC-AUC (ranking quality independent of class weighting), and log-loss (probability calibration). The console summary, report, and MLflow (`training_seconds`, `<split>_predict_seconds`) also record the training time and each split's prediction time. Validation is timed on prepared features; test is timed through the saved model on raw records, so it includes feature building, as in the API.

The logged model is an MLflow pyfunc that takes raw records with canonical field names, applies `build_features` and the training airline/airport categories, and returns `on_time`, `moderate_delay`, or `severe_delay`. Unseen codes are treated as missing. Callers receiving BTS aliases such as `FL_DATE` normalize them first with `prepare_inference_features`.

`MLFLOW_TRACKING_URI` selects the tracking server (default `./mlruns`) and
`MLFLOW_EXPERIMENT_NAME` the experiment (default depends on the trainer:
`flight-delay-lightgbm`, `flight-delay-xgboost`, or
`flight-delay-random-forest`). When `COMMIT_SHA` is set, training also requires
`MLFLOW_MODEL_NAME` and registers the model with the commit SHA as an alias.

### Hyperparameter tuning

`src/tune_lightgbm.py` runs an Optuna study (TPE sampler, seed 42) that maximizes validation macro-F1. Each trial keeps early stopping on validation log-loss, and a median pruner stops trials whose log-loss lags earlier trials. The test split is never read.

```powershell
python src\tune_lightgbm.py --trials 30
python src\train_lightgbm.py --params-file config\lightgbm_best_params.json --sample 0 --evaluate-test
```

To run these commands without activating the virtual environment, invoke its
Python executable directly:

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe src\tune_lightgbm.py --trials 30
.\.venv\Scripts\python.exe src\train_lightgbm.py --params-file config\lightgbm_best_params.json --sample 0 --evaluate-test
```

```bash
# Linux/macOS
.venv/bin/python src/tune_lightgbm.py --trials 30
.venv/bin/python src/train_lightgbm.py --params-file config/lightgbm_best_params.json --sample 0 --evaluate-test
```

| Parameter | Range |
| --- | --- |
| `num_leaves` | 15–255, log scale |
| `learning_rate` | 0.05–0.3, log scale |
| `min_child_samples` | 20–500, log scale |
| `colsample_bytree`, `subsample` | 0.6–1.0 |
| `reg_lambda` | 0.001–10, log scale |

Trials sample 500,000 training and 500,000 validation rows by default (`--sample`, `--val-sample`; `0` uses all) and stop at 800 trees (`--n-estimators`); the learning-rate floor and tree limit bound the duration of a single trial. The final training run keeps its own limit of 2,000 trees with early stopping. MLflow records a parent run `optuna-<n>-trials` with one nested run per trial. The best parameters and trial CSV are written to the path selected by `--output` (under `config/` by default).

### XGBoost and random forest

`src/train_xgboost.py` and `src/train_random_forest.py` take the same options as the LightGBM trainer and write the same report, MLflow metrics, and raw-input pyfunc model, so runs can be compared directly. Each run is tagged `model_type`; the default experiments are `flight-delay-xgboost` and `flight-delay-random-forest`, and `MLFLOW_EXPERIMENT_NAME` overrides both. In Docker, choose a trainer with `docker run --entrypoint python ... flight-train src/train_xgboost.py`.

- **XGBoost** uses native categorical splits (`tree_method="hist"`) and early stopping on validation log-loss, like LightGBM. It has no `class_weight` option, so `--class-weight balanced` passes balanced per-row sample weights instead.
- **Random forest** (scikit-learn) encodes airline and airports as integer codes of the training categories; unseen codes become missing. It has no early stopping, so `--n-estimators` (default `200`) is the final tree count. A minimum leaf of 100 rows and 50% row subsampling per tree keep the saved model to a few hundred MB.

```powershell
python src\tune_xgboost.py --trials 30
python src\train_xgboost.py --params-file config\xgboost_best_params.json --sample 0 --evaluate-test

python src\tune_random_forest.py --trials 20
python src\train_random_forest.py --params-file config\rando_forest_best_params.json --evaluate-test
```

| Model | Tuned parameters |
| --- | --- |
| XGBoost | `max_depth` 4–12, `learning_rate` 0.05–0.3 (log), `min_child_weight` 1–100 (log), `colsample_bytree` and `subsample` 0.6–1.0, `reg_lambda` 0.001–10 (log) |
| Random forest | `min_samples_leaf` 10–500 (log), `max_features` 0.2–0.8, `max_samples` 0.3–1.0, `criterion` gini or entropy |

XGBoost trials use the same median pruner on validation log-loss as LightGBM. Random forest trials have no boosting rounds to report, so they always run to completion with 100 trees each (`--n-estimators`). Each tuning script writes its results to the path selected by `--output` (under `config/` by default).

### Validation and model comparison policy

Use the chronological validation data and expanding-window time-split CV to
select features, model family, and hyperparameters. CV reports the mean,
standard deviation, and worst-fold metrics; feature ablation compares the same
time folds for each candidate. Do not use the test split for tuning or routine
promotion. Run `--evaluate-test` only for the final selected model and retain
that report as a one-time estimate of held-out performance.

Production promotion remains an operational quality gate, not a significance
test: it compares validation macro-F1, severe-delay recall, quadratic kappa,
and log-loss against the accepted reference, and also checks validation-data
comparability, model size, and latency. If the team has agreed on a minimum
acceptable severe-delay recall, set the Actions variable
`GATE_MIN_SEVERE_RECALL` (a value from 0 to 1); it is deliberately unset by
default because the assignment does not prescribe an operational cost
threshold. McNemar's test is not used as a promotion gate.

### Training in Docker

```bash
docker build -f Dockerfile.train -t flight-train .
docker run --rm \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/outputs:/app/outputs" \
  -v "$PWD/mlruns:$PWD/mlruns" -e MLFLOW_TRACKING_URI="file://$PWD/mlruns" \
  flight-train --class-weight balanced
```

Data, reports, and MLflow runs are mounted rather than copied into the image. A local MLflow store is mounted at the same absolute path as on the host so the recorded artifact locations remain valid there; with a tracking server, pass `-e MLFLOW_TRACKING_URI=http://<server>:5000` instead of the last mount.

## Validation and tests

```powershell
python -m pytest -q
```

The API tests use a fake model, so they do not require `MODEL_URI`.

To use a trained MLflow model, set `MODEL_URI` before starting the server:

```powershell
$env:MODEL_URI = "models:/flight-delay-model@production"
# Or: $env:MODEL_URI = "runs:/<RUN_ID>/model"
# Alternatively configure the registry model and alias:
# $env:MLFLOW_MODEL_NAME = "flight-delay-model"
# $env:MODEL_ALIAS = "production"
```

Start the API locally with:

```powershell
python -m flask --app serving.app:app run --host 127.0.0.1 --port 5000
```

The server listens on `http://127.0.0.1:5000`.

Without a valid `MODEL_URI`, the server still starts, but `/health` and
`/classify` return `503` because no prediction model is available.

Run these commands from a second PowerShell terminal:

```powershell
Invoke-RestMethod `
  -Uri http://127.0.0.1:5000/health `
  -Method Get
```

With a valid `MODEL_URI`, the expected response is:

```json
{"status": "ok"}
```

Send two flights to `/classify`:

```powershell
$body = @(
  @{
    FlightDate = "2027-01-15"
    Reporting_Airline = "AA"
    Origin = "JFK"
    Dest = "LAX"
    CRSDepTime = 900
    CRSArrTime = 1200
    CRSElapsedTime = 360
    Distance = 2475
  },
  @{
    FlightDate = "2028-05-20"
    Reporting_Airline = "ZZ"
    Origin = "QQQ"
    Dest = "LAX"
    CRSDepTime = 805
    CRSArrTime = 1200
    CRSElapsedTime = 360
    Distance = 2475
  }
) | ConvertTo-Json

Invoke-RestMethod `
  -Uri http://127.0.0.1:5000/classify `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

The response must contain exactly two predictions. The values are
`on_time`, `moderate_delay`, or `severe_delay`; the exact classes depend on
the trained model.

### Test invalid requests

An empty list must return HTTP `422`:

```powershell
try {
  Invoke-RestMethod `
    -Uri http://127.0.0.1:5000/classify `
    -Method Post `
    -ContentType "application/json" `
    -Body "[]"
} catch {
  $_.ErrorDetails.Message
}
```

Other responses are:

| Status | Meaning |
| ---: | --- |
| `400` | Invalid JSON |
| `415` | Request is not `application/json` |
| `422` | Invalid or incomplete flight batch |
| `503` | Prediction model is unavailable |
| `500` | Prediction failed or the model returned an invalid response |

### Run with Docker

Start Docker Desktop, then build and run the image:

```powershell
docker build -f src\serving\Dockerfile.flask -t flight-delay-serving .

docker run --rm -p 5000:8080 `
  -e MLFLOW_TRACKING_URI="http://<mlflow-host>:5000" `
  -e MLFLOW_MODEL_NAME="flight-delay-model" `
  -e MODEL_ALIAS="production" `
  flight-delay-serving
```

Set the MLflow authentication variables as needed by the tracking server. Use
the same `/health` and `/classify` requests above to test the container.

### API request limits, metrics, and prediction logs

The API defaults to a maximum request body of 1 MiB
(`API_MAX_CONTENT_LENGTH=1048576`) and 1,000 flights per batch
(`API_MAX_BATCH_SIZE=1000`). A typical flight record has eight short values
plus repeated JSON field names, so 1,000 records should use a few hundred
kilobytes. The 1 MiB body limit leaves room for payload variation; the separate
row limit also bounds parsing and model work if records are unusually compact.
These are conservative starting limits, not values prescribed by the evaluator.
Confirm its maximum batch size before deployment and override either setting
if needed. Requests above either limit return HTTP 413.

The Prometheus-compatible `/metrics` endpoint reports request totals by route
and status, request-duration histograms, predictions by class, failed model
loads, and requests omitted from the prediction log. Scrape it from a trusted
monitoring network; it is not an authenticated endpoint.

To persist API predictions, mount a durable directory and set
`PREDICTION_LOG_PATH`, for example through the deployment workflow's
`SERVING_EXTRA_ARGS` variable:

```text
-v /var/lib/flight/logs:/app/logs -e PREDICTION_LOG_PATH=/app/logs/predictions.jsonl
```

The service writes one JSONL record per prediction only when that request
includes a unique `record_id` for every instance. Requests without IDs still
work, but are counted as skipped because their results cannot be reliably
matched to delayed labels. `score_endpoint.py` sends the prepared data's IDs,
and `monitor.py` can read the resulting JSONL file directly. Do not enable
record logging if the evaluator's caller sends no IDs and cannot use the
capture script.

## Data validation

```powershell
python src\prepare_data.py --check-only --output-dir data/processed_v2
python src\prepare_data.py --check-only --output-dir data/processed_v2 --verify-sources --input-dir dataset
```

Validation requires both reports and checks schemas, values, split membership, class coverage, row counts, and output SHA-256 hashes. `--verify-sources` also checks raw files. Omitted dates use saved settings; explicit dates must match them. Schema versions 1.0 and 2.0 are supported.

Tests use synthetic data and cover cleaning, split boundaries, reproducibility, integrity checks, aliases, future dates, and training/inference feature consistency.

## CI/CD and model promotion

The four GitHub Actions workflows run in order:

1. **Continuous Integration** runs tests and builds the training and serving
   images. Pull requests build images without publishing them; pushes to
   `main` publish immutable commit-tagged images.
2. **Continuous Delivery** trains on the configured self-hosted training
   runner and registers the candidate model in MLflow under its commit SHA.
3. **Continuous Staging** runs the serving image and end-to-end tests, then
   promotes the candidate to the `staging` alias and performs a quality-gate
   check against `production`.
4. **Continuous Deployment** deploys the validated image, verifies its health,
   then moves the MLflow `production` alias. If deployment fails, the previous
   serving container is restored.

Delivery, staging, and deployment require repository variables and secrets for
the MLflow server, model name, data directory, registry, and self-hosted
runner labels. They cannot run end to end from a fresh local checkout without
that infrastructure. `model-promotion/promote_model.py` also supports
`CHECK_ONLY=true` and `ROLLBACK=true` for controlled promotion operations.

## Monitoring future evaluation rounds

Capture predictions from the deployed endpoint before labels are released.
The prepared round must retain its stable `record_id`; the capture command
preserves it and the eight canonical model input columns in the output ledger:

```powershell
python src\score_endpoint.py `
  --endpoint http://<serving-host>:9000 `
  --input data\monitoring\round-1-input.parquet `
  --output data\monitoring\round-1-predictions.parquet
```

Keep the prediction ledger until labels for that round are released. The labels
file must contain `record_id` and either `delay_class` or raw `ArrDelay`; the
monitor joins labels by `record_id`, so do not discard or regenerate these IDs
between prediction and label release.

Before labels are available, report feature drift only:

```powershell
python src\monitor.py `
  --baseline data\processed_v2\train.parquet `
  --predictions data\monitoring\round-1-predictions.parquet `
  --output-dir outputs\monitoring\round-1
```

After labels are released, add the labels file to compute overall performance
and performance by airline and origin airport:

```powershell
python src\monitor.py `
  --baseline data\processed_v2\train.parquet `
  --predictions data\monitoring\round-1-predictions.parquet `
  --labels data\monitoring\round-1-labels.parquet `
  --output-dir outputs\monitoring\round-1 `
  --min-group-size 200 `
  --min-severe-recall 0.35 `
  --fail-on-alert
```

The recall floor above is an example, not a project-mandated value; choose it
based on the team's accepted risk. Each run writes JSON and Markdown reports.
Numeric features use baseline-quantile PSI; airline, origin, destination, and
month use distribution shift and unseen-category rates. Drift thresholds,
minimum subgroup size, and the optional severe-recall floor are configurable.
The CLI can exit non-zero on alerts for later automation. The report can be
run without labels and refreshed after delayed labels arrive.

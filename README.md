# Flight delay classification

This project prepares the 2022 and 2023 BTS flight records for arrival-delay classification. It cleans and labels the records, splits them by date, and shares input validation and feature preparation between training and prediction. Models are tracked in MLflow, data is versioned with DVC, and the whole workflow is automated with GitHub Actions.

## Files

| Path | Purpose |
| --- | --- |
| `src/prepare_data.py`, `src/data/` | Clean, validate, and prepare model features |
| `src/train*.py`, `src/tune*.py` | Train and tune models |
| `src/serving/` | Batch inference API |
| `src/monitor.py`, `src/score_endpoint.py` | Capture predictions and monitor evaluation rounds |
| `feature_analysis/` | Feature studies, cross-validation, and ablation |
| `model-promotion/` | MLflow model promotion and quality gates |
| `dvc.yaml`, `params.yaml`, `dvc.lock` | Data pipeline, parameters, and pinned data version |
| `config/` | Model parameters and production feature set |
| `.github/workflows/` | CI, training, staging, and deployment |
| `tests/` | Automated tests |
| `dataset/`, `data/` | Raw and prepared datasets, tracked by DVC |
| `docs/feature_analysis/` | Feature-analysis reports |

## Setup

Requires Python 3.13. From the repository root, create and activate a
virtual environment, then install dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip check
```

Run project commands in the activated environment. If PowerShell blocks
activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Use `deactivate` to leave the environment.

## Preparation

Source: [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ) ([monthly archives](https://transtats.bts.gov/PREZIP/)).

Extract one CSV per month into `dataset/YEAR/`. Subdirectories are supported; filenames must end in `_YEAR_MONTH.csv`. The default period requires all 24 months of 2022 and 2023.

```powershell
python src\prepare_data.py --input-dir dataset --output-dir data/processed_v2
```

For normal use, run preparation through DVC (see [Data versioning](#data-versioning-dvc)).

The output directory must be new. Processing uses chunks of 100,000 records; `--chunk-size` controls this value. Raw data and generated outputs are excluded from Git.

| Output | Contents |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | Cleaned records, labels, and provenance |
| `quality_report.json` | Exclusions, monthly totals, split counts, class proportions, and warnings |
| `manifest.json` | Source and output hashes, configuration, code hashes, and package versions |

## Data versioning (DVC)

DVC tracks raw CSVs and prepared splits; Git stores their version pointers.
The preparation stage is defined in `dvc.yaml`, with parameters in
`params.yaml` and the remote in `.dvc/config`.

```bash
dvc pull data/processed_v2   # fetch the prepared data for the current commit
dvc repro                    # re-run preparation if code, params or raw data changed
dvc push                     # upload the new data to the remote
git add dvc.lock params.yaml && git commit
```

`dvc.lock` pins the data version used by a commit. After changing preparation
code, parameters, or raw data, run `dvc repro`, then commit the updated lock
file. Continuous Delivery uses `dvc pull` to fetch the pinned data;
`dvc status` checks whether it is current.

## Cleaning and splits

The cleaner keeps flights with `Cancelled = 0`, `Diverted = 0`, a finite numeric `ArrDelay`, and valid required features. Negative delays mean an early arrival and remain valid. Missing or invalid optional fields become null. Each removed record is counted once in the exclusion totals.

| Arrival delay in minutes | `delay_class` |
| --- | --- |
| Below 15 | `on_time` |
| At least 15 and below 60 | `moderate_delay` |
| At least 60 | `severe_delay` |

The default split uses `FlightDate`. The counts below are from the current
2022-2023 prepared-data snapshot:

| Split | Inclusive date range | Prepared records |
| --- | --- | ---: |
| Training | 2022-01-01 to 2023-06-30 | 9,811,966 |
| Validation | 2023-07-01 to 2023-09-30 | 1,738,087 |
| Test | 2023-10-01 to 2023-12-31 | 1,725,357 |

Splits are chronological and cover different seasons; row order within each split is not guaranteed.

Use `--validation-start` and `--test-start` to change split boundaries, and
`--data-start` / `--data-end` to change the monthly input period (end is
exclusive; default `2022-01-01` to `2024-01-01`). `--min-class-count` sets the
minimum examples per class in each split; `--class-shift-threshold` sets the
class-proportion change that triggers a warning.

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

The prepared data also retains nullable flight-number and state metadata plus
`source_file`, `source_row`, and `record_id` for traceability. These are not
model inputs. The API accepts extra BTS fields and ignores fields it does not
use.

## Features and inference

Each record can be traced back to its source through `source_file` (relative CSV path), `source_row` (zero-based record index before exclusions), and `record_id` (source SHA-256 followed by a colon and the row index). These fields are separate from model inputs.

The assignment illustrates `FL_DATE` but does not define the complete evaluation payload. Supported aliases do not establish field availability in that payload.

### Fields of the /classify contract

The evaluator's payload has 36 BTS fields. The API ignores extra fields.

| Group | Fields | Use |
| --- | --- | --- |
| Model inputs (8) | `FlightDate`, `Reporting_Airline`, `Origin`, `Dest`, `CRSDepTime`, `CRSArrTime`, `CRSElapsedTime`, `Distance` | Used by all models |
| Stored as metadata (3) | Flight number, `OriginState`, `DestState` | Kept in the prepared data, not used as features |
| Redundant fields | e.g. departure/arrival time blocks, `DISTANCE_GROUP`, airport/city/state IDs and names, WAC codes | Not used |
| Other fields | Remaining payload fields | Not used |

The remaining payload fields were excluded from the prepared dataset (`ARROW_SCHEMA`) because they are deterministic transformations or discretizations of the eight model inputs (`Quarter`, `DepTimeBlk`, `ArrTimeBlk`, `DistanceGroup`), or aggregate geographic codes (`OriginWac`, `DestWac`, `CityMarketID`, `AirportID`) that map functionally from `Origin` and `Dest`—which LightGBM already groups natively by gradient at each split. Post-departure fields are never used.

## Shared preprocessing

`src/data/schema.py` defines `FEATURE_COLUMNS`, `CLASS_NAMES`, schemas, aliases, and validation rules.

```python
from data.schema import FEATURE_COLUMNS, TARGET_COLUMN
from data.features import build_features

X_raw = frame.loc[:, list(FEATURE_COLUMNS)]
y = frame[TARGET_COLUMN]
X = build_features(X_raw)
```

`build_features` derives calendar and scheduled-time features.
`config/feature_set.json` selects stateless blocks and the route block, which
adds route-duration medians and differences. The route medians and categorical
values are fitted on training rows only and stored in the MLflow model, so
serving applies the same transformations as training.

`prepare_inference_features` normalizes aliases, validates inputs, and preserves
row order. Serving uses lenient mode for missing and unseen values; training
and validation use strict mode. `data.quality.candidate_duplicate_flights`
identifies possible duplicate flights for review without removing them.

## Missing and unseen values at serving

| Field | Policy |
| --- | --- |
| Duration and distance | Use route, reverse-route, then global training medians. |
| Airline and airport codes | Missing values become `ZZ` / `UNK`; unseen values are accepted. |
| Date and scheduled times | Required; missing or invalid values are rejected. |

Imputation statistics come from training data; models handle remaining NaNs.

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
| `--feature-set` | `config/feature_set.json` | JSON listing the feature blocks |
| `--sample` | `1000000` (LightGBM), `0` (XGBoost, random forest) | Training rows sampled; `0` uses all |
| `--class-weight` | `balanced` | `balanced` or `none` |
| `--n-estimators` | `2000` (LightGBM, XGBoost), `200` (random forest) | Upper bound for boosting with early stopping; final tree count for the forest |
| `--params-file` | none | JSON of tuned parameters, e.g. from `config/` |
| `--evaluate-test` | off | Also scores the test split; reserve for the final model |

For the final model use `--sample 0` and the tuned `--params-file`; the
LightGBM default of one million rows is meant for quick experiments.

Each run saves reports and confusion matrices and logs metrics and model
artifacts to MLflow. The registered model accepts raw canonical fields and
returns the three delay classes.
`MLFLOW_TRACKING_URI` selects the tracking server (default `./mlruns`);
`MLFLOW_EXPERIMENT_NAME` overrides the experiment. CI also tags runs with the
model type and commit.

### Feature analysis, cross-validation, and ablation

Scripts in `feature_analysis/` write reports to `docs/feature_analysis/`.
Exploratory studies use train/validation; expanding-window CV uses train and
validation only (never test), fitting transformations on each fold's training
data.

| Fold | Validation window |
| --- | --- |
| winter | 2023-01-01 to 2023-03-31 |
| spring | 2023-04-01 to 2023-06-30 |
| summer | 2023-07-01 to 2023-09-30 |

```powershell
python feature_analysis/correlation_matrix.py
python feature_analysis/feature_rate.py
python feature_analysis/baseline_logistic.py
python feature_analysis/feature_ablation.py
python feature_analysis/evaluate_candidates.py
python feature_analysis/cv.py --feature-set final --params-file config\lightgbm_best_params.json
python feature_analysis/ablation.py --reference baseline --sets calendar calendar_route
```

### Hyperparameter tuning

Each model family has an Optuna tuning script. Tuning uses validation data, not
the test split; the final test evaluation should be run once for the selected
model.
```powershell
python src\tune_lightgbm.py --trials 30
python src\train_lightgbm.py --params-file config\lightgbm_best_params.json --sample 0 --evaluate-test
```

### XGBoost and random forest

The other trainers use the same options and log the same reports and MLflow
artifacts. XGBoost uses balanced sample weights; random forest encodes
categorical values and has no early stopping.
```powershell
python src\tune_xgboost.py --trials 30
python src\train_xgboost.py --params-file config\xgboost_best_params.json --sample 0 --evaluate-test
python src\tune_random_forest.py --trials 20
python src\train_random_forest.py --params-file config\rando_forest_best_params.json --evaluate-test
```

### Validation and model comparison policy

Select models with chronological validation and time-split CV; reserve the
test split for the final model. The promotion gate compares validation quality,
data comparability, model size, and latency. Optionally set
`GATE_MIN_SEVERE_RECALL` to enforce a minimum severe-delay recall.

### Training in Docker

```bash
docker build -f Dockerfile.train -t flight-train .
docker run --rm \
  -v "$PWD/data:/app/data:ro" \
  -v "$PWD/outputs:/app/outputs" \
  -v "$PWD/mlruns:$PWD/mlruns" -e MLFLOW_TRACKING_URI="file://$PWD/mlruns" \
  flight-train --class-weight balanced
```

For local MLflow, keep the host and container paths the same. To use a tracking
server, set `MLFLOW_TRACKING_URI` to its URL.

## Validation and tests

```powershell
python -m pytest -q
```

The API tests use a fake model, so they do not require `MODEL_URI`. The
end-to-end tests (`tests/test_e2e.py`) only run when `BASE_URL` points to a
live serving container; the staging workflow sets it.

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
$body = @{
  instances = @(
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
  )
} | ConvertTo-Json -Depth 4

Invoke-RestMethod `
  -Uri http://127.0.0.1:5000/classify `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

The response is `{"classifications": [...]}` with exactly two predictions in
the same order as the input. The values are `on_time`, `moderate_delay`, or
`severe_delay`; the exact classes depend on the trained model.

### Test invalid requests

An empty list must return HTTP `422`:

```powershell
try {
  Invoke-RestMethod `
    -Uri http://127.0.0.1:5000/classify `
    -Method Post `
    -ContentType "application/json" `
    -Body '{"instances": []}'
} catch {
  $_.ErrorDetails.Message
}
```

Other responses are:

| Status | Meaning |
| ---: | --- |
| `400` | Invalid JSON |
| `413` | Request body or batch above the configured limit |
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
the same `/health` and `/classify` requests above to test the container. The
container runs gunicorn with one worker and four threads, and a health check
that allows 120 seconds for the model to load.

### API request limits, metrics, and prediction logs

Defaults are 1 MiB per request (`API_MAX_CONTENT_LENGTH`) and 1,000 flights
per batch (`API_MAX_BATCH_SIZE`). Override these environment variables if the
client needs larger batches; requests over either limit return HTTP 413.

`/metrics` exposes request counts and durations, predictions by class, model
load failures, and skipped prediction logs. It has no authentication; expose
it only to a trusted monitoring network.

To persist API predictions, mount a durable directory and set
`PREDICTION_LOG_PATH`, for example through the deployment workflow's
`SERVING_EXTRA_ARGS` variable:

```text
-v /var/lib/flight/logs:/app/logs -e PREDICTION_LOG_PATH=/app/logs/predictions.jsonl
```

When every instance has a unique `record_id`, the service appends its inputs
and prediction to the JSONL file. `score_endpoint.py` supplies these IDs;
`monitor.py` can read the file. Requests without IDs are still served but
aren't written to this log.

## Data validation

```powershell
python src\prepare_data.py --check-only --output-dir data/processed_v2
python src\prepare_data.py --check-only --output-dir data/processed_v2 --verify-sources --input-dir dataset
```

Validation checks the reports, schemas, values, splits, classes, row counts,
and output hashes. Add `--verify-sources` to check raw files; omitted dates use
the saved settings.

## CI/CD and model promotion

The four GitHub Actions workflows run in order:

1. **Continuous Integration** runs tests and builds the training and serving
   images. Pull requests build images without publishing them; pushes to
   `main` publish immutable commit-tagged images. It can also be started
   manually with a `trigger_reason` (for example, detected drift), which is
   recorded in the run name and propagated to MLflow.
2. **Continuous Delivery** runs on the self-hosted training runner. It fetches
   the prepared data with `dvc pull`, using the `dvc.lock` of the commit being
   built, trains inside the commit's training image, and registers the
   candidate model in MLflow under its commit SHA.
3. **Continuous Staging** runs the serving image and end-to-end tests, then
   promotes the candidate to the `staging` alias and performs a quality-gate
   check against `production`.
4. **Continuous Deployment** deploys the validated image, verifies its health,
   then moves the MLflow `production` alias. If deployment fails, the previous
   serving container is restored.

Training, staging, and deployment need the configured MLflow and DVC services,
container registry, and self-hosted runners. The pipeline workflows run
sequentially.

`model-promotion/promote_model.py` moves MLflow aliases and applies the
production quality gate. It supports `CHECK_ONLY=true` (run the gate without
moving an alias), `ROLLBACK=true` (restore the version saved as `previous`),
and `RESET_REFERENCE=true` (use the candidate as the new reference after an
intentional methodology change). The gate is configured with the `GATE_*`
Actions variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `GATE_TOLERANCE` | `0.005` | Maximum drop in macro-F1, severe-delay recall, and kappa versus the reference |
| `GATE_LOGLOSS_TOLERANCE` | `0.02` | Maximum rise in log-loss versus the reference |
| `GATE_MIN_MACRO_F1` | `0.30` | Minimum macro-F1 when there is no model in production |
| `GATE_MIN_SEVERE_RECALL` | unset | Optional floor for severe-delay recall |
| `GATE_MAX_LATENCY_RATIO` | `3.0` | Maximum prediction time as a multiple of production |
| `GATE_MAX_MODEL_MB` | `300` | Maximum model size; `0` disables the check |
| `GATE_REQUIRE_COMPARABLE` | `true` | Reject if the validation data differs from production's |

Each candidate is compared with the best accepted reference, and the decision
is recorded as tags on its model version.

## Monitoring future rounds

For delayed outcomes, `/classify` stores predictions by `request_id` and
`mode`; `/labels` saves the matching labels and outcomes. Production deployment
keeps this SQLite database on the VM so it survives container restarts. For
manual deployment, set `PREDICTION_LEDGER_DB_PATH` to a file in persistent
storage.

For file-based monitoring, capture predictions before labels arrive. Keep
each flight's stable `record_id` so predictions and labels can be joined:

```powershell
python src\score_endpoint.py `
  --endpoint http://<serving-host>:9000 `
  --input data\monitoring\round-1-input.parquet `
  --output data\monitoring\round-1-predictions.parquet
```

The labels file must contain `record_id` and either `delay_class` or raw
`ArrDelay`.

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

Each run writes JSON and Markdown reports with feature drift and, when labels
are supplied, overall and subgroup performance. The recall floor is an
example; choose thresholds for the team's needs. `--fail-on-alert` returns a
non-zero exit code when configured alerts trigger.
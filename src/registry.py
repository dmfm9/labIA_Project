"""MLflow tracking helpers and Model Registry registration."""

import hashlib
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
import pyarrow.parquet as pq
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from data.feature_engineer import FeatureEngineer
from data.schema import FEATURE_COLUMNS

DEFAULT_EXPERIMENT = "flight-delay-classifier"

SIGNATURE = ModelSignature(
    inputs=Schema([
        ColSpec("string", "FlightDate"), ColSpec("string", "Reporting_Airline"),
        ColSpec("string", "Origin"), ColSpec("string", "Dest"),
        ColSpec("long", "CRSDepTime"), ColSpec("long", "CRSArrTime"),
        ColSpec("double", "CRSElapsedTime"), ColSpec("double", "Distance"),
    ]),
    outputs=Schema([ColSpec("string")]),
)


def experiment_name(default: str = DEFAULT_EXPERIMENT) -> str:
    return os.environ.get("MLFLOW_EXPERIMENT_NAME") or default


def resolve_registry_env() -> tuple[str | None, str | None]:
    """Validate and return ``(model_name, commit_sha)`` from environment variables."""
    commit_sha = (os.environ.get("COMMIT_SHA") or "").strip() or None
    model_name = (os.environ.get("MLFLOW_MODEL_NAME") or "").strip() or None
    if commit_sha and not model_name:
        raise SystemExit("COMMIT_SHA is set but MLFLOW_MODEL_NAME is not.")
    return model_name, commit_sha


def log_feature_set(engineer: FeatureEngineer, columns: Sequence[str]) -> None:
    mlflow.log_params({
        "feature_set": engineer.name,
        "feature_blocks": ",".join(engineer.blocks) or "none",
        "feature_stateful": ",".join(engineer.stateful) or "none",
        "n_features": len(columns),
    })
    mlflow.log_dict({**engineer.to_config(), "columns": list(columns)}, "feature_set.json")


def log_data_manifest(data_dir: Path) -> None:
    manifest = data_dir / "manifest.json"
    if manifest.exists():
        mlflow.log_param("data_manifest_sha256", hashlib.sha256(manifest.read_bytes()).hexdigest())
        mlflow.log_artifact(str(manifest), "data")


def model_size_mb(python_model: Any) -> float:
    """Serialized size in decimal MB, written to disk so it does not duplicate RAM."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.joblib"
        joblib.dump(python_model, path)
        return path.stat().st_size / 1e6


def _sample_input_example(data_dir: Path, n_rows: int = 5) -> pd.DataFrame:
    pf = pq.ParquetFile(data_dir / "validation.parquet")
    first_batch = next(pf.iter_batches(batch_size=n_rows, columns=list(FEATURE_COLUMNS)))
    return first_batch.to_pandas().astype({"CRSDepTime": "int64", "CRSArrTime": "int64"})


def log_and_register(python_model: Any, data_dir: Path, evaluation: dict[str, Any]) -> None:
    model_name, commit_sha = resolve_registry_env()
    val = evaluation["validation"]

    # The promotion gate relies on these values for fair comparisons and the size limit.
    mlflow.log_metric("model_size_mb", model_size_mb(python_model))
    mlflow.log_param("val_rows", val["rows"])

    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=python_model,
        input_example=_sample_input_example(data_dir),
        signature=SIGNATURE,
        code_paths=[str(Path(__file__).parent / "data")],  # registry.py must stay directly in src/
        registered_model_name=model_name,
    )

    if model_name:
        client = mlflow.MlflowClient()
        version = info.registered_model_version
        tags = {
            "git_sha": commit_sha or "local",
            "trigger": os.environ.get("TRIGGER_REASON", "manual"),
            "val_rows": str(val["rows"]),
            "validation_macro_f1": f"{val['macro_f1']:.6f}",
            "validation_recall_severe_delay": f"{val['per_class']['severe_delay']['recall']:.6f}",
        }
        for key, value in tags.items():
            client.set_model_version_tag(model_name, version, key, value)
        if commit_sha:
            client.set_registered_model_alias(model_name, commit_sha, version)
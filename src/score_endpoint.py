"""Call a deployed /classify endpoint and save predictions with stable record IDs."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from data.schema import CLASS_NAMES, FEATURE_COLUMNS


def read_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def classify_batch(endpoint: str, rows: list[dict], timeout: float) -> list[str]:
    url = endpoint.rstrip("/")
    if not url.endswith("/classify"):
        url += "/classify"
    request = Request(
        url,
        data=json.dumps({"instances": rows}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Classification endpoint returned HTTP {error.code}: {details}") from error
    except URLError as error:
        raise RuntimeError(f"Could not reach classification endpoint: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("Classification endpoint returned invalid JSON.") from error

    if not isinstance(body, dict) or not isinstance(body.get("classifications"), list):
        raise RuntimeError("Classification endpoint response has no classifications array.")
    predictions = body["classifications"]
    if len(predictions) != len(rows) or any(value not in CLASS_NAMES for value in predictions):
        raise RuntimeError("Classification endpoint returned invalid or misaligned predictions.")
    return predictions


def score_endpoint(
    endpoint: str,
    frame: pd.DataFrame,
    *,
    batch_size: int = 500,
    timeout: float = 30.0,
) -> pd.DataFrame:
    required = {"record_id", *FEATURE_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Input data is missing required columns: {', '.join(missing)}.")
    if frame.empty:
        raise ValueError("Input data must contain at least one flight.")
    if frame["record_id"].isna().any() or frame["record_id"].duplicated().any():
        raise ValueError("Input record_id values must be present and unique.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if timeout <= 0:
        raise ValueError("timeout must be positive.")

    source = frame.loc[:, ["record_id", *FEATURE_COLUMNS]].copy()
    source["record_id"] = source["record_id"].astype(str)
    predictions = []
    for start in range(0, len(source), batch_size):
        batch = source.iloc[start:start + batch_size]
        # Pandas' JSON conversion normalizes NumPy scalar values for the API payload.
        rows = json.loads(batch.loc[:, ["record_id", *FEATURE_COLUMNS]].to_json(orient="records"))
        predictions.extend(classify_batch(endpoint, rows, timeout))

    source["prediction"] = predictions
    return source


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".parquet", ".pq"}:
        frame.to_parquet(path, index=False)
    elif path.suffix.lower() == ".csv":
        frame.to_csv(path, index=False)
    else:
        raise ValueError("Output path must end in .parquet, .pq, or .csv.")


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Serving base URL or full /classify URL.")
    parser.add_argument("--input", type=Path, required=True, help="Input data with record_id and raw feature columns.")
    parser.add_argument("--output", type=Path, required=True, help="Output .parquet or .csv prediction ledger.")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    scored = score_endpoint(
        args.endpoint,
        read_frame(args.input),
        batch_size=args.batch_size,
        timeout=args.timeout,
    )
    write_frame(scored, args.output)
    print(f"Saved {len(scored):,} endpoint predictions to {args.output.resolve()}")
    return scored


if __name__ == "__main__":
    main()

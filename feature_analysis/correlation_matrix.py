"""Calculate Pearson correlations between the engineered numeric features.

Reads the prepared training split by default and writes the matrix to
docs/feature_analysis/correlation/.

Examples:
    python feature_analysis/correlation_matrix.py
    python feature_analysis/correlation_matrix.py --sample 0
    python feature_analysis/correlation_matrix.py --split validation
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Allows the script to run without installing the project.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.features import build_features  # noqa: E402
from data.schema import FEATURE_COLUMNS  # noqa: E402


def load_features(path: Path, sample: int, seed: int) -> pd.DataFrame:
    """Load a deterministic sample of raw rows and build the calendar feature set."""
    if sample < 0:
        raise ValueError("sample must be zero or a positive integer.")

    parquet = pq.ParquetFile(path)
    total_rows = parquet.metadata.num_rows
    if total_rows == 0:
        raise ValueError(f"No rows found in {path}.")

    selected_rows = None
    if sample and sample < total_rows:
        selected_rows = np.sort(
            np.random.default_rng(seed).choice(total_rows, size=sample, replace=False)
        )

    parts = []
    row_offset = 0
    for group_index in range(parquet.num_row_groups):
        group_rows = parquet.metadata.row_group(group_index).num_rows
        if selected_rows is None:
            local_rows = None
        else:
            first = np.searchsorted(selected_rows, row_offset, side="left")
            last = np.searchsorted(selected_rows, row_offset + group_rows, side="left")
            if first == last:
                row_offset += group_rows
                continue
            local_rows = selected_rows[first:last] - row_offset

        part = parquet.read_row_group(
            group_index, columns=list(FEATURE_COLUMNS)
        ).to_pandas()
        if local_rows is not None:
            part = part.iloc[local_rows]
        parts.append(part)
        row_offset += group_rows

    raw = pd.concat(parts, ignore_index=True)
    return build_features(raw, blocks=("calendar",))


def calculate_correlation_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """Return pairwise Pearson correlations for numeric features only."""
    numeric_features = features.select_dtypes(include="number")
    if numeric_features.empty or numeric_features.shape[1] == 0:
        raise ValueError("No numeric features are available for correlation.")
    return numeric_features.corr(method="pearson")


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_v2"))
    parser.add_argument(
        "--split", choices=["train", "validation"], default="train",
        help="Data split to analyze; the test split is never used.",
    )
    parser.add_argument(
        "--sample", type=int, default=1_000_000,
        help="Number of rows to analyze; 0 uses all rows.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("docs/feature_analysis/correlation"),
    )
    args = parser.parse_args(argv)

    if args.sample < 0:
        parser.error("--sample must be zero or a positive integer.")

    features = load_features(
        args.data_dir / f"{args.split}.parquet", args.sample, args.seed
    )
    matrix = calculate_correlation_matrix(features)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "pearson_correlation.csv"
    matrix.to_csv(output_path)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    
    for row in range(len(matrix.index)):
        for col in range(len(matrix.columns)):
            ax.text(col, row, f"{matrix.iloc[row, col]:.2f}",
                    ha="center", va="center", fontsize=7)
    
    fig.colorbar(image, ax=ax, label="Correlação de Pearson")
    fig.tight_layout()
    fig.savefig(args.output_dir / "pearson_correlation.png", dpi=200)
    plt.close(fig)

    print(
        f"Pearson correlation matrix: {len(features):,} rows, "
        f"{len(matrix.columns)} numeric features."
    )
    print(f"Results saved to {output_path.resolve()}")
    return output_path


if __name__ == "__main__":
    main()
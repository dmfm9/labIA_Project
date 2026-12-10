import numpy as np
import pandas as pd

from feature_analysis.correlation_matrix import calculate_correlation_matrix, main


def test_calculate_correlation_matrix_uses_numeric_features_only():
    features = pd.DataFrame({
        "first": [1, 2, 3],
        "inverse": [3, 2, 1],
        "category": ["a", "b", "c"],
    })

    matrix = calculate_correlation_matrix(features)

    assert list(matrix.columns) == ["first", "inverse"]
    assert matrix.loc["first", "inverse"] == -1
    np.testing.assert_array_equal(np.diag(matrix), [1, 1])


def test_main_writes_matrix_for_requested_training_sample(processed_dir, tmp_path):
    output_dir = tmp_path / "correlation"

    output_path = main([
        "--data-dir", str(processed_dir),
        "--sample", "24",
        "--output-dir", str(output_dir),
    ])

    matrix = pd.read_csv(output_path, index_col=0)
    assert output_path.name == "pearson_correlation.csv"
    assert matrix.shape == (13, 13)
    assert np.allclose(matrix.to_numpy(), matrix.to_numpy().T)

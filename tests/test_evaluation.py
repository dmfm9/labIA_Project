import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation import encode_target, evaluate_raw_test
from utils import load_raw

SRC = Path(__file__).resolve().parents[1] / "src"


class ConstantModel:
    def predict_proba(self, frame):
        return np.tile([0.2, 0.5, 0.3], (len(frame), 1))


def test_batched_test_evaluation_matches_single_batch(processed_dir):
    small = evaluate_raw_test(ConstantModel(), processed_dir, batch_size=40)
    whole = evaluate_raw_test(ConstantModel(), processed_dir, batch_size=1_000_000)
    for result in (small, whole):
        result.pop("predict_seconds")
    assert small == whole


def test_unknown_target_label_fails_fast():
    with pytest.raises(ValueError, match="Unknown target labels"):
        encode_target(pd.Series(["on_time", "very_late"]), "train")


def test_negative_sample_is_rejected(processed_dir):
    with pytest.raises(ValueError, match="non-negative"):
        load_raw("train", processed_dir, sample=-1)


def test_monitoring_modules_do_not_import_mlflow():
    """The point of the split: monitor.py in the production container must stay light."""
    code = "import sys, evaluation, monitor; sys.exit('mlflow' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(SRC)}, capture_output=True,
    )
    assert result.returncode == 0, result.stderr.decode()
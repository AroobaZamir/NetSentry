
"""Tests for threshold choice and the test-set checks."""
import numpy as np
import pandas as pd

from netsentry import final_evaluation as final
from netsentry import preprocess


def test_threshold_respects_target():
    labels = np.array([0] * 100 + [1] * 10)
    probability = np.concatenate([np.linspace(0, 0.99, 100), np.ones(10)])
    threshold = final.choose_threshold(labels, probability, target_fpr=0.05)
    assert (probability[:100] >= threshold).sum() == 5


def test_threshold_with_tied_scores():
    labels = np.zeros(10, dtype=int)
    probability = np.full(10, 0.4)
    threshold = final.choose_threshold(labels, probability, target_fpr=0.2)
    assert (probability >= threshold).mean() <= 0.2


def test_hidden_columns_are_constant_and_original_is_kept():
    frame = pd.DataFrame({"sttl": [1, 2], "dur": [3, 4]})
    hidden = final.hide_columns(frame, ["sttl"])
    assert hidden["sttl"].tolist() == [0, 0]
    assert frame["sttl"].tolist() == [1, 2]


def test_shared_rows_are_marked():
    train = pd.DataFrame({c: [1, 2] for c in preprocess.FEATURE_COLUMNS})
    test = pd.DataFrame({c: [2, 3, 1] for c in preprocess.FEATURE_COLUMNS})
    assert final.shared_mask(train, test).tolist() == [True, False, True]


def test_detection_by_category():
    table = final.detection_by_category(
        ["DoS", "DoS", "Normal"], np.array([0.9, 0.1, 0.2]), {"default": 0.5}
    )
    assert table.loc[0, "attack_cat"] == "DoS"
    assert table.loc[0, "flagged_default"] == 0.5

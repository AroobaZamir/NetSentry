"""Training and metric tests on small made-up rows."""
import numpy as np
import pandas as pd
import pytest

from netsentry import config, train
from netsentry.evaluate import score_model


class FixedModel:
    def predict_proba(self, features):
        attack = np.array([0.9, 0.8, 0.2, 0.1])
        return np.column_stack([1 - attack, attack])


def make_frame(rows=200):
    random = np.random.default_rng(0)
    frame = pd.DataFrame(
        {c: random.integers(0, 100, rows) for c in config.NUMERIC_COLUMNS}
    )
    frame["id"] = range(rows)
    frame["proto"], frame["service"], frame["state"] = "tcp", "-", "FIN"
    frame["label"] = [i % 2 for i in range(rows)]
    frame["sbytes"] = frame["label"] * 1000 + frame["sbytes"]  # easy signal
    return frame


def test_metrics_are_correct():
    scores = score_model(FixedModel(), None, [1, 0, 1, 0])
    assert (scores["tp"], scores["fp"], scores["fn"], scores["tn"]) == (1, 1, 1, 1)
    assert scores["false_positive_rate"] == pytest.approx(0.5)
    assert scores["f1"] == pytest.approx(0.5)


def test_models_train_and_beat_the_dummy():
    frame = make_frame()
    results, fitted = train.train_and_compare(
        frame.iloc[:150], frame.iloc[150:], min_frequency=1
    )
    assert set(results["model"]) == set(train.build_models())
    assert set(fitted) == set(results["model"])
    assert results.loc[0, "model"] != "dummy"

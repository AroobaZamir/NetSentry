"""Attack type and feature importance tests on made-up rows."""
import numpy as np
import pandas as pd

from netsentry import attack_type, config, preprocess


def make_frame(rows=300):
    random = np.random.default_rng(0)
    frame = pd.DataFrame(
        {c: random.integers(0, 100, rows) for c in config.NUMERIC_COLUMNS}
    )
    frame["id"] = range(rows)
    frame["proto"], frame["service"], frame["state"] = "tcp", "-", "FIN"
    kinds = np.array(["Normal", "DoS", "Worms"])[np.arange(rows) % 3]
    frame["attack_cat"] = kinds
    frame["label"] = (kinds != "Normal").astype(int)
    frame["sbytes"] = np.where(kinds == "DoS", 1000, 0) + frame["sbytes"]
    return frame


def test_only_attacks_are_used():
    model = attack_type.fit_type_model(make_frame(), min_frequency=1)
    assert list(model.classes_) == ["DoS", "Worms"]


def test_report_and_confusion_matrix():
    frame = make_frame()
    model = attack_type.fit_type_model(frame, min_frequency=1)
    table, matrix = attack_type.evaluate_types(model, frame)
    assert table["attack_cat"].tolist() == ["DoS", "Worms"]
    assert matrix.to_numpy().sum() == 200


def test_best_model_is_chosen():
    frame = make_frame()
    best, _, scores = attack_type.choose_type_model(
        frame.iloc[:200], frame.iloc[200:], min_frequency=1
    )
    assert scores[best] == max(scores.values())


def test_useful_feature_ranks_first():
    frame = make_frame()
    model = attack_type.fit_type_model(frame, min_frequency=1)
    attacks = attack_type.attack_rows(frame)
    table = attack_type.feature_importance(
        model, attacks[preprocess.FEATURE_COLUMNS], attacks["attack_cat"],
        "f1_macro", repeats=2,
    )
    assert table.loc[0, "feature"] == "sbytes"

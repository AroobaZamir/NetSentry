"""Preprocessing tests on small made-up rows."""
import numpy as np
import pandas as pd

from netsentry import config, preprocess


def make_frame(rows=20):
    frame = pd.DataFrame({c: range(rows) for c in config.NUMERIC_COLUMNS})
    frame["id"] = range(rows)
    frame["proto"] = "tcp"
    frame["service"] = "-"
    frame["state"] = "FIN"
    frame["label"] = [i % 2 for i in range(rows)]
    frame["attack_cat"] = ["DoS" if i % 2 else "Normal" for i in range(rows)]
    return frame


def test_duplicates_are_removed_ignoring_id():
    frame = make_frame(4)
    copy = frame.copy()
    copy["id"] += 100
    assert len(preprocess.remove_duplicates(pd.concat([frame, copy]))) == 4


def test_split_is_stratified_and_disjoint():
    train, validation = preprocess.split_train_validation(make_frame())
    assert (len(train), len(validation)) == (16, 4)
    assert validation["label"].sum() == 2
    assert not set(train["id"]) & set(validation["id"])


def test_answers_are_not_features():
    features, _ = preprocess.split_features(make_frame())
    assert not {"id", "label", "attack_cat"} & set(features.columns)


def test_unknown_category_is_handled():
    features, _ = preprocess.split_features(make_frame())
    preprocessor = preprocess.build_preprocessor(min_frequency=1)
    preprocessor.fit(features)
    new = features.head(2).copy()
    new["proto"] = "never-seen"
    assert np.isfinite(preprocessor.transform(new)).all()


def test_shared_rows_are_counted():
    frame = make_frame(6)
    assert preprocess.count_shared_rows(frame.head(4), frame) == 4


def test_conflicting_labels_are_counted():
    frame = make_frame(2)
    copy = frame.head(1).copy()
    copy["label"] = 1
    assert preprocess.count_conflicting_rows(pd.concat([frame, copy])) == 2

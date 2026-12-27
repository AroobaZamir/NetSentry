"""Prediction tests on made-up rows. No download is needed."""
import pytest

from netsentry import predict
from test_attack_type import make_frame


@pytest.fixture(scope="module")
def models():
    return predict.train_models(make_frame(600), min_frequency=1)


def test_one_result_per_row(models):
    result = predict.predict(make_frame(30), models)
    assert len(result) == 30
    assert set(result["verdict"]) <= {"Attack", "Normal"}


def test_only_alerts_get_a_type(models):
    result = predict.predict(make_frame(30), models)
    normal = result[result["verdict"] == "Normal"]
    assert (normal["suggested_type"] == "").all()
    assert (result[result["verdict"] == "Attack"]["suggested_type"] != "").all()


def test_labels_are_not_needed(models):
    frame = make_frame(9).drop(columns=["id", "label", "attack_cat"])
    assert len(predict.predict(frame, models)) == 9


def test_missing_column_is_reported(models):
    with pytest.raises(ValueError, match="sttl"):
        predict.predict(make_frame(3).drop(columns="sttl"), models)


def test_text_in_number_column_is_reported(models):
    frame = make_frame(3).astype({"dur": object})
    frame.loc[0, "dur"] = "abc"
    with pytest.raises(ValueError, match="dur"):
        predict.predict(frame, models)


def test_empty_file_is_reported(models):
    with pytest.raises(ValueError, match="no rows"):
        predict.predict(make_frame(3).head(0), models)

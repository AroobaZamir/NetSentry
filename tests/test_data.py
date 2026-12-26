"""Tests use tiny made-up rows, so the real dataset is not needed."""
import pandas as pd
import pytest

from netsentry import config, data


def make_frame(rows=4):
    frame = pd.DataFrame({c: [0] * rows for c in config.REQUIRED_COLUMNS})
    frame["id"] = range(rows)
    frame["label"] = [i % 2 for i in range(rows)]
    return frame


def write_files(folder, first_rows, second_rows):
    for name, rows in zip(config.FILE_NAMES, (first_rows, second_rows)):
        make_frame(rows).to_csv(folder / name, index=False)


def test_valid_file_loads(tmp_path):
    path = tmp_path / "sample.csv"
    make_frame().to_csv(path, index=False, encoding="utf-8-sig")
    assert len(data.load_csv(path)) == 4


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_csv(tmp_path / "nothing.csv")


def test_missing_column():
    with pytest.raises(ValueError, match="missing columns"):
        data.validate(make_frame().drop(columns="sttl"))


def test_bad_label():
    frame = make_frame()
    frame.loc[0, "label"] = 5
    with pytest.raises(ValueError, match="label"):
        data.validate(frame)


def test_swapped_names_are_corrected(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRAIN_ROWS", 6)
    monkeypatch.setattr(config, "TEST_ROWS", 3)
    write_files(tmp_path, 3, 6)
    train, test = data.load_dataset(tmp_path)
    assert (len(train), len(test)) == (6, 3)


def test_incomplete_download(tmp_path):
    write_files(tmp_path, 3, 6)
    with pytest.raises(ValueError, match="row counts"):
        data.load_dataset(tmp_path)

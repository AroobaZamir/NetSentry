"""Load and validate the UNSW-NB15 training and testing files."""
from pathlib import Path

import pandas as pd

from netsentry import config


def load_csv(path):
    """Read one CSV file and check that it has the expected structure."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    # utf-8-sig removes the hidden marker some copies have before "id"
    frame = pd.read_csv(path, encoding="utf-8-sig")
    validate(frame, path.name)
    return frame


def validate(frame, name="data"):
    """Raise ValueError if the table cannot be used."""
    missing = [c for c in config.REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    if frame.empty:
        raise ValueError(f"{name}: file has no rows")
    if not frame[config.LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{name}: label must contain only 0 and 1")


def load_dataset(folder=config.RAW_DATA_DIR):
    """Return (train, test), identified by row count, not by file name.

    Some copies of the dataset have the two file names swapped.
    """
    frames = [load_csv(Path(folder) / n) for n in config.FILE_NAMES]
    by_rows = {len(f): f for f in frames}
    expected = {config.TRAIN_ROWS, config.TEST_ROWS}
    if set(by_rows) != expected:
        found = [len(f) for f in frames]
        raise ValueError(
            f"Unexpected row counts {found}; expected {sorted(expected)}. "
            "The download may be incomplete."
        )
    return by_rows[config.TRAIN_ROWS], by_rows[config.TEST_ROWS]


def summarize(frame):
    """Return basic facts about one split."""
    return {
        "rows": len(frame),
        "columns": frame.shape[1],
        "missing_values": int(frame.isna().sum().sum()),
        "duplicate_rows_ignoring_id": int(
            frame.drop(columns=config.ID_COLUMN).duplicated().sum()
        ),
        "labels": frame[config.LABEL_COLUMN].value_counts().to_dict(),
        "categories": frame[config.CATEGORY_COLUMN].value_counts().to_dict(),
    }


def main():
    train, test = load_dataset()
    for title, frame in (("TRAIN", train), ("TEST", test)):
        print(f"\n=== {title} ===")
        for key, value in summarize(frame).items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()

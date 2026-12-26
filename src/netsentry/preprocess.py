"""Clean, split and encode the data for model training."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from netsentry import config
from netsentry.data import load_dataset

FEATURE_COLUMNS = config.CATEGORICAL_COLUMNS + config.NUMERIC_COLUMNS
SEED = 42


def remove_duplicates(frame):
    """Drop rows that repeat another row in everything except id."""
    columns = [c for c in frame.columns if c != config.ID_COLUMN]
    return frame.drop_duplicates(subset=columns).reset_index(drop=True)


def split_train_validation(frame, validation_size=0.2):
    """Split so both parts keep a similar mix of attack categories."""
    return train_test_split(
        frame,
        test_size=validation_size,
        stratify=frame[config.CATEGORY_COLUMN],
        random_state=SEED,
    )


def split_features(frame):
    """Return (features, labels). id and attack_cat are never features."""
    return frame[FEATURE_COLUMNS], frame[config.LABEL_COLUMN]


def log_scale(values):
    """Shrink very large values. All these columns should be 0 or more."""
    return np.log1p(np.clip(values, 0, None))


def build_preprocessor(min_frequency=100):
    """Create an unfitted preprocessor. Fit it on training data only."""
    categorical = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=min_frequency,
        sparse_output=False,
    )
    numeric = Pipeline([
        ("log", FunctionTransformer(log_scale, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("categorical", categorical, config.CATEGORICAL_COLUMNS),
        ("numeric", numeric, config.NUMERIC_COLUMNS),
    ])


def count_shared_rows(train, test):
    """Count test rows whose features also appear in the training file."""
    seen = train[FEATURE_COLUMNS].drop_duplicates()
    merged = test[FEATURE_COLUMNS].merge(seen, how="left", indicator=True)
    return int((merged["_merge"] == "both").sum())


def count_conflicting_rows(frame):
    """Count rows with identical features but different labels."""
    groups = frame.groupby(FEATURE_COLUMNS, dropna=False)[config.LABEL_COLUMN]
    return int((groups.transform("nunique") > 1).sum())


def main():
    train_full, test = load_dataset()
    unique = remove_duplicates(train_full)
    train, validation = split_train_validation(unique)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(split_features(train)[0])

    print(f"Training rows before removing repeats: {len(train_full)}")
    print(f"Training rows after removing repeats:  {len(unique)}")
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        attack_share = part[config.LABEL_COLUMN].mean()
        print(f"{name}: {len(part)} rows, attack share {attack_share:.1%}")
    print(f"Encoded features: {X_train.shape[1]}")
    for name, part in (("validation", validation), ("test", test)):
        matrix = preprocessor.transform(split_features(part)[0])
        print(f"{name} matrix: {matrix.shape}, all finite: {np.isfinite(matrix).all()}")
    print(f"Test rows also seen in training file: {count_shared_rows(train_full, test)}")
    print(f"Conflicting-label rows in training file: {count_conflicting_rows(train_full)}")


if __name__ == "__main__":
    main()

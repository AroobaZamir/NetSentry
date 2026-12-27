"""Prepare the models and make predictions on new flow records."""
import urllib.request

import numpy as np
import pandas as pd

from netsentry import config, preprocess
from netsentry.attack_type import fit_type_model
from netsentry.data import load_dataset
from netsentry.final_evaluation import choose_threshold, fit_model

DATA_URL = (
    "https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15/resolve/"
    "b2a278098c4582034c20d9591cab38ac16886597/"
)
# The two names are swapped in this copy. load_dataset sorts that out.
DOWNLOADS = dict(zip(config.FILE_NAMES, ("train.csv", "test.csv")))

# From the Phase 6 test results
RELIABILITY = {
    "Generic": "Good", "Reconnaissance": "Good",
    "Fuzzers": "Moderate", "Exploits": "Moderate", "Worms": "Moderate",
    "Shellcode": "Poor", "DoS": "Poor", "Analysis": "Poor", "Backdoor": "Poor",
}


def download_data(folder=config.RAW_DATA_DIR):
    """Download any dataset file that is not already there."""
    folder.mkdir(parents=True, exist_ok=True)
    for local_name, remote_name in DOWNLOADS.items():
        target = folder / local_name
        if not target.is_file():
            partial = target.with_suffix(".part")
            urllib.request.urlretrieve(DATA_URL + remote_name, partial)
            partial.replace(target)


def train_models(train_full, min_frequency=100):
    """Train both models and pick the threshold on validation data."""
    unique = preprocess.remove_duplicates(train_full)
    train, validation = preprocess.split_train_validation(unique)
    detector = fit_model(train)
    features, labels = preprocess.split_features(validation)
    threshold = choose_threshold(labels, detector.predict_proba(features)[:, 1])
    type_model = fit_type_model(train, "balanced", min_frequency)
    return {"detector": detector, "type_model": type_model,
            "threshold": threshold}


def prepare_input(frame):
    """Return clean feature columns, or raise ValueError with the reason."""
    if frame.empty:
        raise ValueError("The file has no rows.")
    missing = [c for c in preprocess.FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    features = frame[preprocess.FEATURE_COLUMNS].copy()
    numbers = features[config.NUMERIC_COLUMNS].apply(
        pd.to_numeric, errors="coerce")
    bad = numbers.columns[~np.isfinite(numbers).all()].tolist()
    if bad:
        raise ValueError(f"Empty or non-numeric values in: {', '.join(bad)}")
    features[config.NUMERIC_COLUMNS] = numbers
    text = features[config.CATEGORICAL_COLUMNS]
    if text.isna().any().any():
        raise ValueError("Empty values in proto, service or state.")
    features[config.CATEGORICAL_COLUMNS] = text.astype(str)
    return features


def predict(frame, models):
    """Return one result row for each input row."""
    features = prepare_input(frame)
    probability = models["detector"].predict_proba(features)[:, 1]
    alert = probability >= models["threshold"]
    result = pd.DataFrame({
        "row": np.arange(1, len(features) + 1),
        "verdict": np.where(alert, "Attack", "Normal"),
        "attack_score": probability.round(4),
        "suggested_type": "",
        "type_reliability": "",
    })
    if alert.any():
        kinds = models["type_model"].predict(features[alert])
        result.loc[alert, "suggested_type"] = kinds
        result.loc[alert, "type_reliability"] = [
            RELIABILITY.get(k, "Unknown") for k in kinds]
    return result


def load_models():
    """Download data if needed, then train. Returns (models, sample rows)."""
    download_data()
    train_full, test = load_dataset()
    sample = test.sample(200, random_state=preprocess.SEED)
    return train_models(train_full), sample[preprocess.FEATURE_COLUMNS]

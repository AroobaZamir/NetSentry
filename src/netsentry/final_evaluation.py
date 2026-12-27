"""Evaluate the selected model on the official test set."""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from netsentry import config, preprocess
from netsentry.data import load_dataset
from netsentry.evaluate import score_model
from netsentry.train import build_models

MODEL_NAME = "hist_gradient_boosting"  # chosen on validation data in Phase 4
TARGET_FPR = 0.05
TTL_COLUMNS = ["sttl", "dttl", "ct_state_ttl"]
REPORTS_DIR = config.PROJECT_ROOT / "reports"


def choose_threshold(labels, probability, target_fpr=TARGET_FPR):
    """Lowest threshold whose false positive rate is within the target."""
    normal = np.sort(probability[np.asarray(labels) == 0])[::-1]
    allowed = int(np.floor(target_fpr * len(normal)))
    if allowed >= len(normal):
        return 0.0
    # just above the first score that must not be flagged
    return float(np.nextafter(normal[allowed], np.inf))


def hide_columns(frame, columns):
    """Set columns to a constant so the model cannot learn from them."""
    hidden = frame.copy()
    hidden[columns] = 0
    return hidden


def shared_mask(train, test):
    """True for test rows whose features also appear in the training file."""
    seen = train[preprocess.FEATURE_COLUMNS].drop_duplicates()
    merged = test[preprocess.FEATURE_COLUMNS].merge(seen, how="left", indicator=True)
    return (merged["_merge"] == "both").to_numpy()


def fit_model(train):
    pipeline = Pipeline([
        ("preprocess", preprocess.build_preprocessor()),
        ("model", build_models()[MODEL_NAME]),
    ])
    return pipeline.fit(*preprocess.split_features(train))


def detection_by_category(categories, probability, thresholds):
    """Share of rows flagged as attack in each category."""
    table = pd.DataFrame({"attack_cat": np.asarray(categories)})
    for name, value in thresholds.items():
        table[f"flagged_{name}"] = probability >= value
    grouped = table.groupby("attack_cat")
    result = grouped.mean()
    result.insert(0, "rows", grouped.size())
    return result.sort_values("rows", ascending=False).reset_index()


def main():
    train_full, test = load_dataset()
    unique = preprocess.remove_duplicates(train_full)
    train, validation = preprocess.split_train_validation(unique)
    shared = shared_mask(train_full, test)

    rows, per_attack = [], None
    for variant, hidden in (("all_features", []), ("without_ttl", TTL_COLUMNS)):
        print(f"Training {variant}...")
        model = fit_model(hide_columns(train, hidden))
        val_features, val_labels = preprocess.split_features(
            hide_columns(validation, hidden)
        )
        tuned = choose_threshold(val_labels, model.predict_proba(val_features)[:, 1])
        thresholds = {"default": 0.5, "tuned": tuned}

        hidden_test = hide_columns(test, hidden)
        for subset, part in (("all_test", hidden_test),
                             ("without_shared", hidden_test[~shared])):
            features, labels = preprocess.split_features(part)
            for name, value in thresholds.items():
                scores = score_model(model, features, labels, threshold=value)
                rows.append({"variant": variant, "test_rows": subset,
                             "threshold": name, "value": value,
                             "rows": len(part), **scores})

        if variant == "all_features":
            probability = model.predict_proba(
                preprocess.split_features(hidden_test)[0])[:, 1]
            per_attack = detection_by_category(
                test[config.CATEGORY_COLUMN], probability, thresholds)

    results = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(exist_ok=True)
    results.to_csv(REPORTS_DIR / "test_results.csv", index=False)
    per_attack.to_csv(REPORTS_DIR / "test_per_attack.csv", index=False)

    print("\nTEST RESULTS")
    print(results.to_csv(index=False, float_format="%.4f"))
    print("DETECTION BY CATEGORY (all features, all test rows)")
    print(per_attack.to_csv(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()

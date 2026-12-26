"""Train the models, compare them on validation data and save the best one."""
import time

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from netsentry import config, preprocess
from netsentry.data import load_dataset
from netsentry.evaluate import score_model

MODEL_PATH = config.PROJECT_ROOT / "models" / "netsentry_model.joblib"
RESULTS_PATH = config.PROJECT_ROOT / "reports" / "validation_results.csv"


def build_models():
    """Return the unfitted models to compare."""
    seed = preprocess.SEED
    return {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=seed
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200, random_state=seed
        ),
    }


def train_and_compare(train, validation, min_frequency=100):
    """Fit every model. Return (results table, fitted pipelines)."""
    X_train, y_train = preprocess.split_features(train)
    X_val, y_val = preprocess.split_features(validation)
    rows, fitted = [], {}
    for name, model in build_models().items():
        print(f"Training {name}...")
        pipeline = Pipeline([
            ("preprocess", preprocess.build_preprocessor(min_frequency)),
            ("model", model),
        ])
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        scores = score_model(pipeline, X_val, y_val)
        rows.append({"model": name, **scores, "train_seconds": seconds})
        fitted[name] = pipeline
    results = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    return results.reset_index(drop=True), fitted


def main():
    train_full, _ = load_dataset()  # the test set is not used here
    unique = preprocess.remove_duplicates(train_full)
    train, validation = preprocess.split_train_validation(unique)

    results, fitted = train_and_compare(train, validation)
    best = results.loc[0, "model"]

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"name": best, "pipeline": fitted[best]}, MODEL_PATH)

    print("\nValidation results (best PR-AUC first):")
    print(results.to_string(index=False, float_format="{:.4f}".format))
    print(f"\nSelected model: {best}")
    print(f"Saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()

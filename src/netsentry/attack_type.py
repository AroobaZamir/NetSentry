"""Name the attack type and show which features matter most."""
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from netsentry import config, preprocess
from netsentry.data import load_dataset
from netsentry.final_evaluation import fit_model

MODEL_PATH = config.PROJECT_ROOT / "models" / "attack_type_model.joblib"
REPORTS_DIR = config.PROJECT_ROOT / "reports"
SAMPLE_ROWS = 5000


def attack_rows(frame):
    """Keep only the rows that are attacks."""
    return frame[frame[config.LABEL_COLUMN] == 1]


def fit_type_model(train, class_weight=None, min_frequency=100):
    """Fit a model that predicts the attack category."""
    attacks = attack_rows(train)
    pipeline = Pipeline([
        ("preprocess", preprocess.build_preprocessor(min_frequency)),
        ("model", HistGradientBoostingClassifier(
            max_iter=200, class_weight=class_weight,
            random_state=preprocess.SEED)),
    ])
    return pipeline.fit(
        attacks[preprocess.FEATURE_COLUMNS], attacks[config.CATEGORY_COLUMN])


def evaluate_types(model, frame):
    """Return (per-type report, confusion matrix) for the attack rows."""
    attacks = attack_rows(frame)
    actual = attacks[config.CATEGORY_COLUMN]
    predicted = model.predict(attacks[preprocess.FEATURE_COLUMNS])
    names = sorted(model.classes_)
    report = classification_report(
        actual, predicted, labels=names, output_dict=True, zero_division=0)
    table = pd.DataFrame([{"attack_cat": n, **report[n]} for n in names])
    matrix = pd.DataFrame(
        confusion_matrix(actual, predicted, labels=names),
        index=pd.Index(names, name="actual"), columns=names)
    return table, matrix


def choose_type_model(train, validation, min_frequency=100):
    """Try with and without class weights; keep the better macro F1."""
    attacks = attack_rows(validation)
    scores, models = {}, {}
    for name, weight in (("unweighted", None), ("balanced", "balanced")):
        print(f"Training attack type model ({name})...")
        models[name] = fit_type_model(train, weight, min_frequency)
        predicted = models[name].predict(attacks[preprocess.FEATURE_COLUMNS])
        scores[name] = f1_score(
            attacks[config.CATEGORY_COLUMN], predicted, average="macro")
    best = max(scores, key=scores.get)
    return best, models[best], scores


def feature_importance(model, features, labels, scoring, repeats=5):
    """How much the score drops when one feature is shuffled."""
    result = permutation_importance(
        model, features, labels, scoring=scoring,
        n_repeats=repeats, random_state=preprocess.SEED)
    table = pd.DataFrame({
        "feature": features.columns,
        "importance": result.importances_mean,
        "std": result.importances_std,
    })
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def sample(frame, rows=SAMPLE_ROWS):
    """A fixed random sample, to keep importance quick."""
    return frame.sample(min(rows, len(frame)), random_state=preprocess.SEED)


def show(title, table, index=False):
    print(f"\n{title}")
    print(table.to_csv(index=index, float_format="%.4f"))


def main():
    train_full, test = load_dataset()
    unique = preprocess.remove_duplicates(train_full)
    train, validation = preprocess.split_train_validation(unique)

    best, type_model, scores = choose_type_model(train, validation)
    print(f"Validation macro F1: {scores}")
    print(f"Selected: {best}")

    REPORTS_DIR.mkdir(exist_ok=True)
    for name, part in (("validation", validation), ("test", test)):
        table, matrix = evaluate_types(type_model, part)
        table.to_csv(REPORTS_DIR / f"attack_type_{name}.csv", index=False)
        matrix.to_csv(REPORTS_DIR / f"attack_type_confusion_{name}.csv")
        show(f"ATTACK TYPES ({name})", table)
        print(f"macro F1: {table['f1-score'].mean():.4f}")
    show("CONFUSION MATRIX (test)", matrix, index=True)

    print("Measuring feature importance...")
    detector_rows = sample(validation)
    type_rows = sample(attack_rows(validation))
    for name, model, features, labels, scoring in (
        ("detector", fit_model(train),
         detector_rows[preprocess.FEATURE_COLUMNS],
         detector_rows[config.LABEL_COLUMN], "average_precision"),
        ("attack_type", type_model,
         type_rows[preprocess.FEATURE_COLUMNS],
         type_rows[config.CATEGORY_COLUMN], "f1_macro"),
    ):
        table = feature_importance(model, features, labels, scoring)
        table.to_csv(REPORTS_DIR / f"importance_{name}.csv", index=False)
        show(f"TOP 10 FEATURES ({name})", table.head(10))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"name": best, "pipeline": type_model}, MODEL_PATH)


if __name__ == "__main__":
    main()

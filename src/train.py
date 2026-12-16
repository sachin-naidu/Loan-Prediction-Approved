from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, make_scorer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import evaluate_model
from src.preprocessing import build_preprocessor


DATA_PATH = PROJECT_ROOT / "dataset" / "loan_data.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
RESULTS_PATH = PROJECT_ROOT / "model_results.csv"
TARGET_COLUMN = "Loan_Status"


def load_training_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH).drop_duplicates()
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain a {TARGET_COLUMN!r} column.")

    data = data.dropna(subset=[TARGET_COLUMN]).copy()
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(str).str.strip()
    data[TARGET_COLUMN] = data[TARGET_COLUMN].replace({"Y": "Approved", "N": "Rejected"})
    target_values = set(data[TARGET_COLUMN].unique())
    if target_values != {"Approved", "Rejected"}:
        raise ValueError(
            "Loan_Status must contain both Approved and Rejected labels; "
            f"found {sorted(target_values)}."
        )

    data = data.drop(columns=["Loan_ID"], errors="ignore")
    if "Dependents" in data.columns:
        data["Dependents"] = data["Dependents"].replace("3+", "3")

    features = data.drop(columns=[TARGET_COLUMN])
    target = data[TARGET_COLUMN]
    return features, target


def train_models():
    features, target = load_training_data()
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    models = {
        "KNN": KNeighborsClassifier(),
        "SVC": SVC(),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }
    parameter_grids = {
        "KNN": {
            "model__n_neighbors": [3, 5, 7, 9],
            "model__weights": ["uniform", "distance"],
        },
        "SVC": {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["linear", "rbf"],
        },
        "Naive Bayes": {"model__var_smoothing": [1e-9, 1e-8, 1e-7]},
        "Decision Tree": {
            "model__max_depth": [3, 5, 7, None],
            "model__min_samples_split": [2, 5, 10],
        },
    }

    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    approved_f1 = make_scorer(f1_score, pos_label="Approved", zero_division=0)
    preprocessor = build_preprocessor(X_train)
    results = []
    best_score = -1.0
    best_model = None
    best_model_name = None

    for name, estimator in models.items():
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grids[name],
            cv=cross_validation,
            scoring=approved_f1,
            n_jobs=1,
        )
        search.fit(X_train, y_train)

        print(f"\n{name} best parameters: {search.best_params_}")
        print(f"{name} cross-validation F1: {search.best_score_:.4f}")
        predictions = search.best_estimator_.predict(X_test)
        metrics = evaluate_model(y_test, predictions)
        results.append(
            {
                "Model": name,
                "CV F1 Score": search.best_score_,
                **metrics,
            }
        )

        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_model = search.best_estimator_
            best_model_name = name

    results_frame = pd.DataFrame(results).sort_values(
        "CV F1 Score", ascending=False
    )
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_frame.to_csv(RESULTS_PATH, index=False)
    joblib.dump(best_model, MODEL_PATH)

    print("\nModel comparison:")
    print(results_frame.to_string(index=False))
    print(f"\nBest model: {best_model_name} (CV F1: {best_score:.4f})")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved results: {RESULTS_PATH}")


if __name__ == "__main__":
    train_models()

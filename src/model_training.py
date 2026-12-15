"""Module 3: Train baseline churn classifiers with a stratified holdout."""
from pathlib import Path
import argparse
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from data_ingestion import load_data
from data_preprocessing import clean_data, split_features_target, build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=42),
    "decision_tree": lambda: DecisionTreeClassifier(random_state=42),
    "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
}


def train_models(dataset, output_dir=ROOT / "models"):
    """Fit preprocessing on training data only and save three baseline models."""
    data = clean_data(load_data(dataset))
    x, y = split_features_target(data)
    if len(data) < 20 or y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("Need at least 20 rows and at least two customers in each class")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, estimator in MODELS.items():
        model = Pipeline([("preprocessing", build_preprocessor(x_train)), ("classifier", estimator())])
        model.fit(x_train, y_train)
        predicted = model.predict(x_test.iloc[:1])
        probability = model.predict_proba(x_test.iloc[:1])[0, 1]
        if len(predicted) != 1 or predicted[0] not in (0, 1) or not np.isfinite(probability):
            raise ValueError(f"Invalid prediction from {name}")
        path = destination / f"{name}.joblib"
        joblib.dump(model, path)
        print(f"Trained {name} | sample P(churn)={probability:.3f} | saved {path.name}")
    print(f"Train rows: {len(x_train)} | Held-out test rows: {len(x_test)}")
    print(f"Train class distribution: {y_train.value_counts().sort_index().to_dict()}")
    print(f"Test class distribution: {y_test.value_counts().sort_index().to_dict()}")
    return len(x_train), len(x_test)


def main():
    parser = argparse.ArgumentParser(description="Train baseline customer churn classifiers")
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "data" / "telco_churn.csv"))
    parser.add_argument("--output", default=str(ROOT / "models"))
    args = parser.parse_args()
    try:
        train_models(args.dataset, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()

"""Module 4: Tune churn classifiers on training folds; evaluate the winner once."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from data_ingestion import load_data
from data_preprocessing import clean_data, split_features_target, build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "logistic_regression": (LogisticRegression(max_iter=1000, random_state=42), {"classifier__C": [0.1, 1.0, 10.0]}),
    "decision_tree": (DecisionTreeClassifier(random_state=42), {"classifier__max_depth": [4, 8], "classifier__min_samples_leaf": [5, 20]}),
    "random_forest": (RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1), {"classifier__max_depth": [8, None], "classifier__min_samples_leaf": [2, 5]}),
}


def evaluate_models(csv_path, report_dir=ROOT / "reports"):
    """Use CV F1 to choose a model without selecting on held-out test records."""
    data = clean_data(load_data(csv_path))
    x, y = split_features_target(data)
    if len(data) < 30 or y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("Need 30+ rows and at least 5 examples in each class")
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates, results = {}, []
    for name, (estimator, parameters) in MODELS.items():
        pipe = Pipeline([("preprocessing", build_preprocessor(x_train)), ("classifier", estimator)])
        search = GridSearchCV(pipe, parameters, scoring="f1", cv=cv, n_jobs=1, refit=True)
        search.fit(x_train, y_train)
        candidates[name] = search.best_estimator_
        results.append({"model": name, "cv_f1": round(search.best_score_, 4), "best_parameters": json.dumps(search.best_params_)})
        print(f"{name}: best CV F1 = {search.best_score_:.4f}; {search.best_params_}")
    winner = max(results, key=lambda item: item["cv_f1"])
    best = candidates[winner["model"]]
    pred = best.predict(x_test)
    prob = best.predict_proba(x_test)[:, 1]
    if not np.isfinite(prob).all():
        raise ValueError("Invalid predicted probabilities")
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
    }
    cm = confusion_matrix(y_test, pred, labels=[0, 1]).tolist()
    output = Path(report_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "module4_cv_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    report = {"selected_model": winner["model"], "selection_metric": "5-fold training CV F1", "train_rows": len(x_train), "test_rows": len(x_test), "best_parameters": json.loads(winner["best_parameters"]), "test_metrics": metrics, "confusion_matrix": cm}
    (output / "module4_test_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected: {winner['model']} | Test F1={metrics['f1']:.4f} | ROC-AUC={metrics['roc_auc']:.4f}")
    print("Confusion matrix [TN, FP], [FN, TP]:", cm)
    return report, results


def main():
    parser = argparse.ArgumentParser(description="Evaluate and tune churn classifiers")
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "data" / "telco_churn.csv"))
    parser.add_argument("--reports", default=str(ROOT / "reports"))
    args = parser.parse_args()
    try:
        evaluate_models(args.dataset, args.reports)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()

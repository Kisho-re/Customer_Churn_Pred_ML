"""One-command customer churn retraining with unique model versions."""
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import argparse
import hashlib
import json
import os
import sys
import tempfile
import joblib
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from data_ingestion import load_data
from data_preprocessing import clean_data, split_features_target, build_preprocessor
from model_evaluation import evaluate_models, MODELS


def run_pipeline(csv_path, models_dir=ROOT / "models", reports_dir=ROOT / "reports"):
    """Select on training folds, refit on all valid data, save a distinct version."""
    csv_path = Path(csv_path)
    cleaned = clean_data(load_data(csv_path))
    x, y = split_features_target(cleaned)
    if len(y) < 30 or y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("Need at least 30 rows and 5 customers in each churn class")
    with tempfile.TemporaryDirectory() as folder:
        report, _ = evaluate_models(csv_path, Path(folder))
    name = report["selected_model"]
    estimator = MODELS[name][0]
    model = Pipeline([("preprocessing", build_preprocessor(x)), ("classifier", estimator)])
    model.set_params(**report["best_parameters"])
    model.fit(x, y)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"churn_model_{version}.joblib"
    staging = models_dir / f".churn_model_{version}.tmp"
    metadata = {"version": version, "model": name, "rows": int(len(y)),
                "dataset_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                "training_class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
                "held_out_test_metrics": report["test_metrics"],
                "best_parameters": report["best_parameters"],
                "note": "Held-out metrics were measured before refitting on the full dataset."}
    try:
        joblib.dump(model, staging)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)
    (reports_dir / f"churn_model_{version}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {path.name} | Model: {name} | Training rows: {len(y)}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Validate, select, retrain and version a churn classifier")
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "data" / "telco_churn.csv"))
    parser.add_argument("--models", default=str(ROOT / "models"))
    parser.add_argument("--reports", default=str(ROOT / "reports"))
    args = parser.parse_args()
    try:
        run_pipeline(args.dataset, args.models, args.reports)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Pipeline failed: {exc}\n")


if __name__ == "__main__":
    main()

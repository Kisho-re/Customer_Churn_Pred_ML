"""Predict churn probability using the newest saved model version."""
from pathlib import Path
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from data_preprocessing import clean_data, split_features_target

ROOT = Path(__file__).resolve().parents[1]


def latest_model(models_dir=ROOT / "models"):
    versions = sorted(Path(models_dir).glob("churn_model_*.joblib"))
    if not versions:
        raise FileNotFoundError("No saved version found. Run python pipeline.py first.")
    return versions[-1]


def predict_churn(record, model_path=None, models_dir=ROOT / "models"):
    """Use a full Telco-style JSON record; don't require a real customer ID."""
    if not isinstance(record, dict):
        raise ValueError("Provide a JSON object with customer feature values")
    if "Churn" in record or "churn" in record:
        raise ValueError("Don't include the target label Churn in prediction input")
    cleaned_input = {str(key).strip().lower().replace(" ", ""): value for key, value in record.items()}
    mandatory = ["tenure", "contract", "monthlycharges", "totalcharges"]
    missing = [key for key in mandatory if key not in cleaned_input]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")
    for key in ["tenure", "monthlycharges", "totalcharges"]:
        try:
            amount = float(cleaned_input[key])
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a nonnegative number") from None
        if not np.isfinite(amount) or amount < 0:
            raise ValueError(f"{key} must be a nonnegative finite number")
    if not str(cleaned_input["contract"]).strip():
        raise ValueError("Contract must not be empty")
    raw = {"seniorcitizen": np.nan, **cleaned_input, "customerid": "new-customer", "churn": "No"}
    data = clean_data(pd.DataFrame([raw]))
    x, _ = split_features_target(data)
    path = Path(model_path) if model_path else latest_model(models_dir)
    model = joblib.load(path)
    required = list(model.feature_names_in_)
    missing_model_features = [col for col in required if col not in x]
    for col in missing_model_features:
        x[col] = np.nan  # Fit-time imputers handle optional omitted fields.
    x = x[required]
    probability = float(model.predict_proba(x)[0, 1])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Prediction probability is invalid")
    return {"churn_probability": round(probability, 4), "prediction": "Yes" if probability >= .5 else "No", "model_file": path.name}


def main():
    parser = argparse.ArgumentParser(description="Predict customer churn from a Telco-style JSON object")
    parser.add_argument("--input", required=True, help="Path to JSON containing new customer features")
    parser.add_argument("--model", default=None, help="Optional saved model path")
    parser.add_argument("--models", default=str(ROOT / "models"))
    args = parser.parse_args()
    try:
        record = json.loads(Path(args.input).read_text(encoding="utf-8"))
        print(json.dumps(predict_churn(record, args.model, args.models), indent=2))
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(1, f"Prediction failed: {exc}\n")


if __name__ == "__main__":
    main()

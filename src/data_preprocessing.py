"""Module 2: Prepare Telco churn features; fit transformations in Module 3 only."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from data_ingestion import load_data

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ["seniorcitizen", "tenure", "monthlycharges", "totalcharges"]
TARGET = "churn"
DROP = {"customerid", TARGET}


def clean_data(df):
    """Standardise columns and target; preserve missing feature values for imputation."""
    data = df.copy().drop_duplicates()
    data = data.replace(r"^\s*$", pd.NA, regex=True)
    required = set(NUMERIC) | {"customerid", TARGET, "contract"}
    if missing := sorted(required - set(data.columns)):
        raise ValueError(f"Missing required columns: {missing}")
    if data["customerid"].isna().any() or data["customerid"].duplicated().any():
        raise ValueError("Missing or duplicate customer IDs")
    data[TARGET] = data[TARGET].str.strip().str.lower().map({"yes": 1, "no": 0})
    if data[TARGET].isna().any():
        raise ValueError("Invalid or missing Churn label")
    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in ["tenure", "monthlycharges", "totalcharges"]:
        data.loc[data[col] < 0, col] = float("nan")
    data.loc[~data["seniorcitizen"].isin([0, 1]), "seniorcitizen"] = float("nan")
    data["tenure_group"] = pd.cut(data["tenure"], [-1, 12, 24, 48, float("inf")], labels=["0-12 months", "13-24 months", "25-48 months", "49+ months"]).astype("object")
    categorical = [c for c in data.columns if c not in DROP and c not in NUMERIC]
    for col in categorical:
        data[col] = data[col].astype("string").str.strip().astype(object)
        data[col] = data[col].where(pd.notna(data[col]), np.nan)
    return data.reset_index(drop=True)


def split_features_target(data):
    """Exclude the customer identifier and split features from the binary label."""
    features = data.drop(columns=["customerid", TARGET])
    return features, data[TARGET].astype("int64")


def build_preprocessor(features):
    """Return an unfitted transformer; call fit only after the train/test split."""
    num = [c for c in NUMERIC if c in features.columns]
    cat = [c for c in features.columns if c not in num]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("numeric", numeric, num), ("categorical", categorical, cat)])


def inspect_data(data):
    """Print basic EDA summaries without customer identifiers."""
    print(f"Clean rows: {len(data)} | Columns: {len(data.columns)}")
    print("Churn counts:", data[TARGET].value_counts().sort_index().to_dict())
    print("Missing TotalCharges:", int(data["totalcharges"].isna().sum()))
    print("Churn rate by contract:", data.groupby("contract")[TARGET].mean().round(3).to_dict())
    print("Customer ID excluded from features:", "customerid" not in split_features_target(data)[0])


def main():
    parser = argparse.ArgumentParser(description="Clean and inspect Telco churn data")
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "data" / "telco_churn.csv"))
    args = parser.parse_args()
    try:
        data = clean_data(load_data(args.dataset))
        inspect_data(data)
        x, y = split_features_target(data)
        print(f"Features: {x.shape[1]} | Targets: {len(y)} | Preprocessor: {type(build_preprocessor(x)).__name__} (unfitted)")
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        parser.exit(1, f"Preprocessing failed: {exc}\n")


if __name__ == "__main__":
    main()

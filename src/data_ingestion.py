"""Module 1: Load and inspect the IBM Telco Customer Churn CSV."""
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data" / "telco_churn.csv"
REQUIRED_COLUMNS = {"customerid", "tenure", "contract", "monthlycharges", "totalcharges", "churn"}


def load_data(path=DEFAULT_DATASET):
    """Read CSV and validate essential customer-churn columns."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    data = pd.read_csv(path, dtype=str)
    data.columns = data.columns.str.strip().str.lower().str.replace(r"\s+", "", regex=True)
    if data.empty or data.columns.duplicated().any():
        raise ValueError("Dataset is empty or has duplicate column names")
    missing = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    labels = set(data["churn"].dropna().str.strip().str.lower())
    if not labels or not labels <= {"yes", "no"}:
        raise ValueError("Churn must contain only Yes or No values")
    return data


def inspect_data(data):
    """Print quality information without showing customer IDs."""
    print(f"Rows: {len(data)} | Columns: {len(data.columns)}")
    print("Duplicate rows:", int(data.duplicated().sum()))
    print("Duplicate IDs:", int(data["customerid"].duplicated().sum()))
    blanks = sum(data[column].fillna("").str.strip().eq("").sum() for column in data.columns)
    print("Blank or missing cells:", int(blanks))
    print("Churn classes:", data["churn"].value_counts(dropna=False).to_dict())
    print("Columns:", ", ".join(data.columns))


def main():
    parser = argparse.ArgumentParser(description="Validate Telco customer churn data")
    parser.add_argument("dataset", nargs="?", default=str(DEFAULT_DATASET))
    args = parser.parse_args()
    try:
        inspect_data(load_data(args.dataset))
    except (OSError, ValueError, pd.errors.ParserError) as error:
        parser.exit(1, f"Ingestion failed: {error}\n")


if __name__ == "__main__":
    main()

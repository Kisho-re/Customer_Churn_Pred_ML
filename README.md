# Customer Churn Prediction — Classification ML

A beginner-friendly, five-module classification project based on IBM Telco Customer Churn.

## Project progress

| Module | Task | Weight | Status |
| --- | --- | ---: | --- |
| 1 | Data ingestion and validation | 15% | Complete — full uploaded CSV validated |
| 2 | Data cleaning, EDA and feature engineering | 25% | Not started |
| 3 | Classification model training | 20% | Not started |
| 4 | Evaluation and hyperparameter tuning | 25% | Not started |
| 5 | Prediction, automatic retraining and model versioning | 15% | Not started |

**Overall completion: 15%.** Module 1 validated against the full supplied dataset; Module 2 awaits approval.

## Dataset

Source: [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and save it locally as `data/telco_churn.csv`. The full CSV has been validated locally but **not published** to the public repository. The committed `data/sample_telco.csv` contains **three invented rows only for ingestion testing**, not real Telco records.

## Module 1 — Data ingestion and validation

```bash
python -m pip install -r requirements.txt
python src/data_ingestion.py data/sample_telco.csv
python src/data_ingestion.py data/telco_churn.csv
```

The ingestion script checks file presence, required columns, empty files, valid Yes/No churn labels, duplicate rows and customer IDs, and blank/missing values. Data cleaning and visualization will be implemented in Module 2.

Command-line validation has passed against the full uploaded IBM CSV (7,043 rows, 21 columns) as well as negative tests (missing file, missing columns, invalid churn labels, empty CSV). The full dataset contains 11 blank TotalCharges values, 0 duplicate rows, and a Churn split of 5,174 No / 1,869 Yes. See [Module 1 validation report](reports/module1_validation.md). The original dataset was intentionally not published in this public repository.

## Planned structure

- `data/` — dataset, sample fixture
- `src/` — five module Python files (plus EDA visualization helpers)
- `models/` — saved trained model versions
- `reports/images/` — EDA visualizations
- `pipeline.py` — automated retraining, to be implemented in Module 5

No Pytest is used. Uploaded customer records will not be pushed to a public GitHub repository without an explicit privacy and licence check.

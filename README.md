# Customer Churn Prediction — Classification ML

A beginner-friendly, five-module classification project based on IBM Telco Customer Churn.

## Project progress

| Module | Task | Weight | Status |
| --- | --- | ---: | --- |
| 1 | Data ingestion and validation | 15% | In progress: fixture tested, full dataset pending |
| 2 | Data cleaning, EDA and feature engineering | 25% | Not started |
| 3 | Classification model training | 20% | Not started |
| 4 | Evaluation and hyperparameter tuning | 25% | Not started |
| 5 | Prediction, automatic retraining and model versioning | 15% | Not started |

**Overall completion: 0%.** The first 15% milestone requires full-dataset validation.

## Dataset

Source: [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and save it locally as `data/telco_churn.csv`. The full CSV has **not** yet been validated or published. The committed `data/sample_telco.csv` contains **three invented rows only for ingestion testing**, not real Telco records.

## Module 1 — Data ingestion and validation

```bash
python -m pip install -r requirements.txt
python src/data_ingestion.py data/sample_telco.csv
python src/data_ingestion.py data/telco_churn.csv
```

The ingestion script checks file presence, required columns, empty files, valid Yes/No churn labels, duplicate rows and customer IDs, and blank/missing values. Data cleaning and visualization will be implemented in Module 2.

Command-line validation has passed for the three-row fixture and negative tests (missing file, missing columns, invalid churn labels, empty CSV). **The real Kaggle dataset is still required to complete Module 1.**

## Planned structure

- `data/` — dataset, sample fixture
- `src/` — five module Python files (plus EDA visualization helpers)
- `models/` — saved trained model versions
- `reports/images/` — EDA visualizations
- `pipeline.py` — automated retraining, to be implemented in Module 5

No Pytest is used. Uploaded customer records will not be pushed to a public GitHub repository without an explicit privacy and licence check.

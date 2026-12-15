# Customer Churn Prediction — Classification ML

A beginner-friendly, five-module classification project based on IBM Telco Customer Churn.

## Project progress

| Module | Task | Weight | Status |
| --- | --- | ---: | --- |
| 1 | Data ingestion and validation | 15% | Complete — full uploaded CSV validated |
| 2 | Data cleaning, EDA and feature engineering | 25% | Complete — full dataset tested, graphs committed |
| 3 | Classification model training | 20% | Complete — trained and validated on full uploaded CSV |
| 4 | Evaluation and hyperparameter tuning | 25% | Not started |
| 5 | Prediction, automatic retraining and model versioning | 15% | Not started |

**Overall completion: 60%.** Modules 1–3 are implemented and validated; Module 4 awaits approval.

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

## Module 2 — Cleaning, EDA and Feature Engineering

The following scripts use the **full IBM Telco dataset**, not the three-row Module 1 fixture:

```bash
python src/data_preprocessing.py data/telco_churn.csv
python src/eda_visualizations.py data/telco_churn.csv
```

- Standardise blank fields as missing and convert `SeniorCitizen`, `tenure`, `MonthlyCharges`, and `TotalCharges` to numeric.
- Encode `Churn` as `No=0`, `Yes=1`, rejecting missing or unexpected labels.
- Exclude `customerID` from training features and reject duplicate or missing customer IDs.
- Engineer `tenure_group`: 0–12, 13–24, 25–48, and 49+ months.
- Return an **unfitted** scikit-learn preprocessing pipeline with median numeric imputation, most-frequent categorical imputation, StandardScaler and OneHotEncoder. **Module 3 must split data first and fit preprocessing on training rows only** to avoid leakage.
- Leave 11 missing `TotalCharges` fields to be imputed during training, not before splitting.

### Verified results (full uploaded CSV)

- **7,043** cleaned customers retained, **20** predictor columns prepared, **1** binary target.
- **5,174** stayed; **1,869** churned. Churn rate **26.5%**.
- Missing numeric `TotalCharges`: **11**.
- Contract churn rates: month-to-month **42.7%**, one-year **11.3%**, two-year **2.8%**.
- Local command-line tests passed for categorical missing values, numeric missing values, duplicate IDs, invalid labels, and fit/predict compatibility on an 80/20 stratified split (5,634/1,409).
- No classification model has been trained for the project yet; the temporary fit in validation was only a compatibility check, not a saved model.

### EDA image files

These are **aggregate visualisations** of the full user-uploaded dataset, without individual customer identifiers:

![Churn distribution](reports/images/churn_distribution.svg)
![Tenure by churn](reports/images/tenure_by_churn.svg)
![Contract churn rate](reports/images/contract_churn_rate.svg)
![Numerical correlation heatmap](reports/images/churn_correlation_heatmap.svg)

The `src/eda_visualizations.py` script regenerates charts in `reports/images/` using matplotlib. The committed SVG visuals reproduce the aggregate distributions and rounded correlations; their presentation may differ from regenerated matplotlib SVGs.

**Data availability:** The full source dataset was uploaded in ChatGPT for validation, but is not stored in this public repo. Download it from the linked Kaggle dataset and save to `data/telco_churn.csv` to rerun Modules 1 and 2. Verify source rights and privacy before publishing any complete dataset.

## Module 3 — Classification Model Training

Three baseline classifiers are trained with a reproducible **80% / 20% stratified** split (random_state=42):

- Logistic Regression (`max_iter=1000`)
- Decision Tree Classifier
- Random Forest Classifier (100 trees)

The complete preprocessing `Pipeline` fits only on the **training** subset to prevent data leakage. On the 7,043-row IBM Telco CSV, the split has **5,634 train / 1,409 held-out test** rows. Training distribution: 4,139 non-churn and 1,495 churn; test distribution: 1,035 non-churn and 374 churn.

Run:
```bash
python src/model_training.py data/telco_churn.csv
```

This saves `models/logistic_regression.joblib`, `models/decision_tree.joblib`, and `models/random_forest.joblib` locally. Baseline model files are temporary and overwritten if Module 3 is rerun; **Module 5 will implement versioned model saving**. The generated binaries are excluded from the public GitHub repository. The `sample_telco.csv` fixture has only 3 rows and is insufficient for model training, so the full CSV is required.

**Validated locally:** all three algorithms fitted using the user-provided full dataset, produced valid labels and churn probabilities, and the joblib files loaded successfully for repeat predictions. Missing-file, one-class and too-few-rows checks also passed. This module does **not** use the held-out test set for ranking models or report predictive accuracy; comparison, classification metrics and hyperparameter tuning are reserved for Module 4.

**Caution:** only load joblib files you trust. They can execute code during deserialization.

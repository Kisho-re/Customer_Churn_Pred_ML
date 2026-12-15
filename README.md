# Customer Churn Prediction — Classification ML

A beginner-friendly, five-module classification project based on IBM Telco Customer Churn.

## Project progress

| Module | Task | Weight | Status |
| --- | --- | ---: | --- |
| 1 | Data ingestion and validation | 15% | Complete — full uploaded CSV validated |
| 2 | Data cleaning, EDA and feature engineering | 25% | Complete — full dataset tested, graphs committed |
| 3 | Classification model training | 20% | Complete — trained and validated on full uploaded CSV |
| 4 | Evaluation and hyperparameter tuning | 25% | Complete — full dataset validated and results committed |
| 5 | Prediction, automatic retraining and model versioning | 15% | Complete — locally validated, committed |

**Overall completion: 100%.** All five modules implemented and validated.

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

## Module 4 — Evaluation and Hyperparameter Tuning

Run against the full Telco dataset (the three-row fixture is too small):

```bash
python src/model_evaluation.py data/telco_churn.csv
```

- Clean and prepare predictors using Module 2, excluding customer IDs.
- Use the same **stratified 80/20 split** as Module 3: **5,634 training / 1,409 held-out test**.
- Tune Logistic Regression, Decision Tree and Random Forest with **5-fold stratified GridSearchCV** on **training data only**, selecting by **F1** to account for class imbalance.
- Fit the preprocessing transformer separately within each training fold (no validation/test leakage).
- Select the winner using training CV F1; evaluate the winner **once** on the untouched test set. Results are saved as CSV and JSON.

### Five-fold training cross-validation

| Algorithm | Tuned CV F1 | Best parameters |
| --- | ---: | --- |
| Logistic Regression | 0.5943 | `C=10.0` |
| Decision Tree | 0.5567 | `max_depth=8, min_samples_leaf=5` |
| Random Forest | 0.5825 | `max_depth=8, min_samples_leaf=5` |

**Selected: Logistic Regression.** These scores are from training folds, not the final test set.

### Held-out test results (Logistic Regression)

| Metric | Value |
| --- | ---: |
| Accuracy | 0.7963 |
| Precision (churn) | 0.6417 |
| Recall (churn) | 0.5267 |
| F1-score (churn) | 0.5786 |
| ROC-AUC | 0.8415 |

Confusion matrix (rows actual `Stayed, Churned`; columns predicted `Stayed, Churned`): `[[925,110],[177,197]]`, accounting for all 1,409 test customers. These results describe the provided IBM Telco dataset and are not guaranteed to generalise to new companies or populations.

### Files and visualisations

- [Source code](src/model_evaluation.py)
- [Training-fold comparison CSV](reports/module4_cv_results.csv)
- [Held-out metrics JSON](reports/module4_test_results.json)
- ![Training cross-validation scores](reports/images/module4_cv_comparison.svg)
- ![Held-out confusion matrix](reports/images/module4_confusion_matrix.svg)

**Validation:** executed using the full user-uploaded CSV with command-line execution (no Pytest), verified generated metrics and confusion matrix, and confirmed clear failures for missing files, insufficient records and single-class input. Model files are not saved in Module 4; Module 5 will add prediction and **versioned automatic retraining**. Raw customer records remain outside the public repository.

## Module 5 — Churn probability prediction and versioned retraining

To retrain, place the full IBM Telco CSV at `data/telco_churn.csv`, install the dependencies, then run:

```bash
python pipeline.py
```

For an updated dataset (with the same raw columns and `Churn` labels):

```bash
python pipeline.py data/updated_telco.csv
```

Each invocation validates and cleans the data using Modules 1–2, runs the **Module 4 stratified five-fold CV selection on the training split** and reports metrics measured on held-out data, then **refits the selected model on every validated record** for production prediction. Each run creates a new unique file `models/churn_model_<UTC_timestamp>_<suffix>.joblib` and a matching `reports/churn_model_<version>.json` metadata file. Prior versions are retained rather than overwritten. The pipeline is run on demand; it does **not** watch for changes in the background.

### Predict churn for a new customer

```bash
python src/model_prediction.py --input data/sample_customer.json
```

This **invented example** is included in GitHub and contains no real customer identifier. Output includes a churn probability between 0 and 1 and a Yes/No label based on a 0.50 threshold. To choose a specific earlier model instead of the latest model, pass `--model models/churn_model_<version>.joblib`. At least `tenure`, `contract`, `monthlycharges`, and `totalcharges` must be supplied; additional Telco-style features improve input completeness. Never supply the actual `Churn` target to the prediction function.

### Validation results

- Initial full-data retraining: **7,043** rows, selected **Logistic Regression** by training-CV F1.
- Two successive retraining runs produced two **separate saved model versions** without overwriting each other.
- Adding one synthetic customer record produced **7,044** rows and a third model version; all three files remained.
- An illustrative prediction on a complete new-customer feature record returned **0.6435** probability of churn (64.35%) and Yes; a minimal four-feature input also worked.
- Tests of missing dataset, missing model, invalid negative tenure, missing required features and accidental target label input failed with clear error messages. Used direct Python/command-line checks, **not Pytest**.

### Important limitations

- The public repository contains the **scripts, reports and synthetic prediction example**, not the complete 7,043-row customer CSV or the generated binary `.joblib` models. Model and metadata files are created in the environment where the pipeline is executed, and will not remain available through GitHub unless separately stored.
- This project is an educational classification model, not a verified real-world customer-retention solution; the held-out metrics are from the IBM Telco sample. The final full-data model is trained **after** the held-out evaluation, so the metrics describe the model-selection process before full-data refitting, not a separate evaluation of the final artifact.
- Only load your own trusted joblib model files because deserialising untrusted files can execute code.

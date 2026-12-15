# Module 1 — Full Dataset Validation

Dataset: IBM Telco Customer Churn (user-provided CSV, checked in the execution environment).

| Check | Result |
| --- | --- |
| Customer records | 7,043 |
| Columns | 21 |
| Duplicate rows | 0 |
| Duplicate customer IDs | 0 |
| Blank or missing cells | 11 |
| Churn: No | 5,174 |
| Churn: Yes | 1,869 |
| Churn labels valid | Yes |
| Required columns present | Yes |
| Missing-file error test | Passed |
| Missing-columns error test | Passed |
| Invalid-churn-label test | Passed |
| Empty-dataset test | Passed |

The 11 blank cells occur in `TotalCharges` and will be handled by Module 2. Churn is imbalanced (about 73.5% No versus 26.5% Yes), so later modules should use stratified splitting and consider precision, recall, F1, and ROC-AUC rather than accuracy alone.

**Privacy/source note:** The full user-provided CSV was analysed but not published to this public GitHub repository. `data/sample_telco.csv` remains a small, artificial fixture, not the original dataset. For reproducing the full-data check, obtain the dataset from the linked Kaggle source and save it locally as `data/telco_churn.csv`.

Dataset SHA-256 (provided file): `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a`.

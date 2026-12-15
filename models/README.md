# Trained classification model artifacts

Running `python src/model_training.py data/telco_churn.csv` creates three local, unversioned baseline files:

- `logistic_regression.joblib`
- `decision_tree.joblib`
- `random_forest.joblib`

Each contains its own fitted preprocessing and classifier pipeline. These model binaries are ignored by Git and **not pushed to GitHub**. Re-run the script with the full dataset to recreate them. Module 4 will compare and tune models. Module 5 will add versioned model filenames and automatic retraining.

Only load model files you trust; joblib deserialization can execute code.

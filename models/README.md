# Versioned classification models

Run `python pipeline.py` in the repository root with the full Telco CSV at `data/telco_churn.csv`.

Each successful run creates a **new** file named `churn_model_<UTC timestamp>_<unique suffix>.joblib`. No earlier version is overwritten. New models contain both the fitted preprocessing pipeline and the selected classifier. A matching metadata JSON is saved in `reports/` with the input hash, row count, model choice, and held-out evaluation metrics.

Run `python src/model_prediction.py --input data/sample_customer.json` to predict using the most recent saved version, or select a previous model with `--model`.

Generated binaries are excluded from GitHub. GitHub stores code to recreate them, not the files themselves. Save binary models in persistent private storage if you need to retain them between execution environments. Never load untrusted joblib files.

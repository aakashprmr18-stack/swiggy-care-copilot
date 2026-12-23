# Model registry

| version | file | training data file | model type | key hyperparameters | test ROC AUC | test F1 | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% train part) | logistic regression (untuned) | StandardScaler + LogisticRegression(max_iter=2000) | 0.7908 | 0.3429 | 2026-12-23 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% train part) | XGBoost (tuned) | {'subsample': 1.0, 'n_estimators': 100, 'min_child_weight': 5, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8} | 0.7944 | 0.3168 | 2026-12-23 |

F1 values are at threshold 0.5 for both versions (the same basis as the tables in `docs/modelling_report.md`). Served decisions use `RISK_THRESHOLD` = 0.2 (champion F1 there: 0.4130). Both files are fitted on the training part only (80 percent of orders, `random_state=42`).

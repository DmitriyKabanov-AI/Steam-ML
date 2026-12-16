# Metrics
No real training run was performed in the build environment. DNS access to Hugging Face failed; Kaggle data was not downloaded. No synthetic records or estimated metrics are used.

| Task | Baseline | Model |
|---|---|---|
| Genre micro/macro F1, Hamming loss, per-class F1 | [уточнить: метрика] | [уточнить: метрика] |
| Hit PR-AUC, ROC-AUC, F1, Brier | [уточнить: метрика] | [уточнить: метрика] |
| Rating MAE, RMSE, R² | [уточнить: метрика] | [уточнить: метрика] |

Run `docker compose exec engine python -m scripts.train` and `docker compose exec engine python -m scripts.evaluate` to replace this report with real metrics and SHAP plots.

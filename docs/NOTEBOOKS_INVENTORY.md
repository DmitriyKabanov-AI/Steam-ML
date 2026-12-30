# Действующие ноутбуки

| Файл в `models/notebooks/` | Назначение |
|---|---|
| 00_download_data.ipynb | Загрузка исходных данных |
| 01_data_preparation.ipynb | Проверка покрытия, временных границ, подготовка признаков и загрузка в ClickHouse |
| 02_model_training.ipynb | Определения всех моделей и бэктеста в ячейках `steam-model`, обучение жанров, хита и рейтинга |
| 03_evaluation_analytics.ipynb | Публикация, вызов функций из 02 для поиска, сегментации и временной проверки, шесть разделов отчёта |
| 04_cleanup_datasets.ipynb | Оценка объёма данных и отдельное подтверждение очистки |

Порядок запуска описан в [руководстве](RUNBOOK.md). Ниже сохранена история предыдущей структуры до объединения ноутбуков.

# Инвентаризация до правок

Вход — восемь файлов с суффиксом загрузки (1). Все 8 побайтово сохранены в `notebooks/_legacy` с исходными именами проекта. Входные файлы не содержат сохранённых выводов и PNG. Нумерация ячеек ниже начинается с 1 и включает Markdown. Общие импорты — pathlib, json, sys, shutil, IPython.display, utils.common, utils.notebook_workflow. Основной рабочий путь — `models/notebooks`. Этапы 08–11 названы в старом README, их исходников в поставке нет.

|Ноутбук|Входы и дополнительные модули|Графические ячейки до изменений|Выходы и проверяемые имена PNG|
|---|---|---|---|
|00_download_data|каталог HF, Kaggle ZIP, utils.streaming, scripts.ingest, pandas|нет|stream/manifest.json, profile.json, Parquet; новый source_rows|
|01_data_profile_eda|profile.json, pandas, matplotlib, scripts.transform|5, Parsed creation year: MEMBER для каждого непустого years|inline; years_0…N|
|02_spark_features_clickhouse|manifest, профиль, policy, datetime, calendar, Spark, matrix, history, numpy, pandas, matplotlib, load_clickhouse|4, Train log10(review count + 1), Train Wilson rating|inline; review_hist, wilson_hist; review_policy.json, review_dedup.json, catalog, history_games, features, core.games|
|03_genre_classification|catalog, scripts.train, sklearn, SentenceTransformer, pandas, matplotlib|4, Test F1 by genre|inline; genres_f1, training/genres_metrics.json, encoder|
|04_hit_classification|features, CatBoost, калибратор, SHAP, pandas, matplotlib|4, Training hit prevalence by minimum reviews и изображение SHAP|inline; hit_prevalence и docs/reports/shap_hit.png, training/hit_metrics.json|
|05_rating_regression|features, CatBoost, SHAP, pandas, matplotlib|4, Test error (lower is better) и изображение SHAP|inline; rating_error, docs/reports/shap_rating.png, training/rating_metrics.json|
|06_evaluation_publish|все training, history_games, evaluate, publish, requests, ClickHouse|4, повторный показ двух файлов SHAP|metrics.json, metrics.md, bundle.joblib, prediction_history.parquet, индекс; shap_hit, shap_rating|
|07_cleanup_datasets|статус, system.parts, serving_check, shutil|нет|предпросмотр, по умолчанию без удаления; новый storage|

## React до правок

Верхняя и внутренняя навигация, статусы и порядок задач имеют отдельный контракт. Сводка сохраняет TaskView/EmptyTask, ModelTable, SplitBar и ReadingGuide. Графики TaskCharts — PR-AUC и ROC-AUC против baseline, чувствительность к минимуму отзывов, MAE/RMSE/R², F1 жанров, основной показатель по моделям. Diagnostics принимает roc_curve, pr_curve, calibration_curve, actual_vs_predicted, confusion_matrix, feature_importance. ShapPanel использует /dashboard/shap/{task}. MarketSection показывает релизы, рейтинг Вилсона, жанры и насыщенность, таблицы по годам и студиям. Данные и Spark, поиск и прогноз вне области правок.

## Расширение

Шесть новых тетрадей находятся в notebooks. Общие входы — один снимок аналитики, его присвоенный run_id и идентификатор набора. Общий модуль визуализации сохраняет PNG и подкладывает исходные ряды для численной сверки. Дополнительные графики для каждого шага и полный список реально построенных файлов фиксируются в reports/notebooks/manifest.json. Старые версии не входят в пакетный запуск, который мог бы инициировать загрузку и публикацию.

## Состав новых тетрадей после расширения

Каждая тетрадь использует utils.analytics.notebook и текущий снимок версии 1. В девятой ячейке вызывается построение PNG. В synthetic файлы лежат под reports/notebooks/after, в project под docs/reports/analytics/notebooks/after. Имена в таблице приведены без расширения .png.

| Тетрадь | Вход | Ряды и изображения |
|---|---|---|
| 01_data_quality | dq, профиль и пропуски | missing, source_rows |
| 02_features_drift | drift, segments, feature_importance | drift, shap_hit, shap_rating и доступные разрезы по жанрам |
| 03_models_compare | models, research, market | roc_curve, pr_curve, confusion, prediction, genres_f1, rating_error, ranking, clusters, market_trend |
| 04_backtest | backtest.folds, backtest.summary | fold_hit, fold_rating, fold_genre |
| 05_calibration_threshold_cost | config.costs, значения классификаторов | calibration_curve, threshold_cost, business |
| 06_forecast_business_impact | forecast, timeline, стоимость ошибок | time_hit, time_rating, business |

Оценки поиска, кластеров и стоимости строятся только при наличии соответствующих измерений. Имена экземпляров сегментных графиков и их контрольные суммы записаны в records. Архивная тетрадь с повторным показом SHAP не учитывается как два новых уникальных графика.

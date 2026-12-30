# Steam Launch Radar

A reproducible data engineering and machine learning project for Steam game research. Explore past launches, find similar games and estimate early launch outcomes before release. It is a retrospective research prototype for publishers, studios and market analysts. It does not predict sales or revenue.

## Аналитика шести задач

В разделе «Качество моделей» шесть вкладок. У каждой свой набор графиков и таблиц. Расчёт выбирается над графиками. Исторический снимок сохраняет собственные модели, время, выборки и графики. Текущий каталог ClickHouse показывается отдельно только для последнего рабочего отчёта.

| Вкладка | Что проверить |
|---|---|
| Успешность релиза | PR-кривые, калибровка, ошибки и порог решения, динамика хитов и бэктест |
| Рейтинг игры | Прогноз и факт по месяцам, ошибки рейтинга Вилсона, отклонения по играм и SHAP |
| Жанры по описанию | F1 и размер тестовой выборки по каждому жанру, новые метки и бэктест |
| Семантический поиск | Охват выдачи, размер индекса по годам, качество ранжирования при наличии разметки |
| Сегменты игр | Размеры групп, частые жанры и примеры игр отдельно для K-Means и Gaussian Mixture |
| Обзор рынка | Релизы, доля хитов, рейтинги и срезы по жанрам и студиям |

### Где менять модели

Всё обучение находится в [02_model_training.ipynb](models/notebooks/02_model_training.ipynb). В разделе «Определения моделей» собраны признаки для сравнительных алгоритмов, параметры, обучение и бэктест. Сохраните изменения перед запуском. Каждый рабочий этап выполняется в отдельном процессе и читает сохранённые ячейки с тегом `steam-model`. В этих ячейках размещайте импорты и определения функций. Запуск этапов, вывод таблиц и построение графиков остаются в обычных ячейках.

| Задача | Функции в ноутбуке 02 |
|---|---|
| Жанры | `train_genres`, `fit_genre_model`, `vocabulary` |
| Успешность релиза | `train_hit`, `fit_hit` с калибровкой |
| Рейтинг | `train_rating`, `fit_rating`, `rating_baseline` |
| Общие параметры и сравнение | `boosting_options`, `fit_comparisons` |
| Поиск и сегменты | `text_models`, `retrieval`, `segments` |
| Временная проверка | `backtest` |

После подготовки данных в 00–01 запустите 02. Затем [03_evaluation_analytics.ipynb](models/notebooks/03_evaluation_analytics.ipynb) публикует основные модели и индекс, вызывает функции поиска, сегментации и бэктеста из 02 и выводит отчёт. Ноутбук 04 предназначен для отдельной очистки.

Jupyter, Engine, исторический DAG Airflow и обучение кандидата Steam используют одни и те же определения. В `scripts/train.py` остались загрузчик, команды запуска, работа с артефактами, SHAP и проверка отчёта. В `scripts/analytics.py` находятся подготовка и проверка данных, оценка прогнозов, графики и сборка снимка. Чтение отчёта через API не запускает обучение.

### Обновление существующей установки

Перед применением лимитов дождитесь завершения активных задач в затронутых сервисах. Из корня проекта с актуальными файлами и локальными настройками выполните

```bash
docker compose config --quiet
docker compose up -d --wait clickhouse
docker compose --profile frontend run --rm --build --no-deps frontend
docker compose up -d --no-deps engine notebook api
docker compose up -d --no-deps airflow
```

Последняя команда нужна при использовании Airflow. При пересоздании ClickHouse запросы к нему будут временно недоступны. Для существующих весов, соответствующих обработанных таблиц и локального энкодера можно обновить аналитику отдельно

```bash
docker compose exec -T engine python -m scripts.analytics --build-only
```

Этот расчёт сохраняет новый снимок с бэктестом. Для старых весов он обучит недостающие сравнительные модели. Боевые модели в API сохранятся. Если таблицы очищены, сначала восстановите их в ноутбуках 00–01. Для нового обучения и публикации выполните 02–03. Ноутбук 04 предназначен для отдельной очистки после проверки результата.

### Ресурсы и кеш

Профиль рассчитан на указанный для проекта сервер с 24 CPU и 50 ГБ памяти. Лимиты задаются в Compose и применяются при пересоздании соответствующих контейнеров. Тяжёлые запуски Engine, Airflow и Jupyter выполняйте по очереди. Spark работает в контейнере запуска. Объём памяти драйвера остался в параметре `SPARK_DRIVER_MEMORY` (18 ГиБ в профиле сервера).

| Параметр Compose | По умолчанию | Назначение |
|---|---:|---|
| `RADAR_JOB_CPUS` | 20 | Лимит каждого вычислительного контейнера. Для Jupyter доступен отдельный `JUPYTER_CPUS` |
| `RADAR_SPARK_CORES` | 16 | Локальные потоки Spark |
| `RADAR_ML_THREADS` | 20 | Общий бюджет на этапе ML, внутри контейнера передаётся как `ML_THREADS` |
| `EMBEDDING_WORKERS`, `EMBEDDING_BATCH_SIZE` | 4, 64 | До четырёх процессов по пять потоков на большом каталоге. Бюджет ограничен доступной квотой CPU |
| `clickhouse.mem_limit` | 4g | Лимит ClickHouse |
| `airflow.mem_limit` | 4g | Лимит Airflow |
| `engine.mem_limit` | 8g | Лимит Engine |
| `JUPYTER_MEM_LIMIT` | 24g | Лимит Jupyter |
| `RADAR_HOST_CPUS` | 24 | Знаменатель для оценки доли CPU сервера. Укажите доступные Docker ядра |

Лимиты ClickHouse, Airflow и Engine заданы непосредственно в `docker-compose.yml`. Старые значения `CH_MEM_LIMIT`, `RADAR_AIRFLOW_MEM_LIMIT` и `RADAR_ENGINE_MEM_LIMIT` из `.env` на них больше не влияют. При `SPARK_DRIVER_MEMORY=18g` запускайте Spark из Jupyter через ноутбук 01. Для такого драйвера в Engine и Airflow недостаточно памяти.

20 из 24 CPU дают потолок около 83% для одного активного контейнера. Средняя загрузка зависит от вычислений и ввода-вывода. Во вкладке «Данные по моделям» отображаются взвешенная загрузка CPU, число занятых ядер и время с замерами. Доля CPU сервера охватывает записанные этапы пайплайна. Суммарную нагрузку всех сервисов можно наблюдать через `docker stats`.

Замороженный энкодер обрабатывает каталог один раз. Временный файл `models/artifacts/training/vectors.npz` привязывает нормированные векторы к содержимому энкодера, App ID и описанию. Индекс и аналитика используют подходящие строки независимо от порядка. Новые и изменённые описания рассчитываются отдельно. Обновление Steam использует собственное рабочее пространство. Очистка обучающих файлов удаляет и кеш.

```mermaid
flowchart LR
  A["Каталог и отзывы"] --> B["Spark и Parquet"]
  B --> C["Обучение и проверка по времени"]
  C --> D["Снимок аналитики"]
  D --> E["FastAPI /api/v1"]
  E --> F["Шесть вкладок React"]
  D --> G["Jupyter и PNG"]
  B --> H["ClickHouse"]
  H --> I["Штатный обзор рынка"]
```

| Переменная | Назначение |
|---|---|
| `CH_PASSWORD`, `JUPYTER_TOKEN`, `SERVER_BIND_IP`, `JUPYTER_HOST_PORT` | Настройки действующего Compose. Секреты остаются локальными. |
| `RADAR_MODE`, `RADAR_CONFIG` | Существующий режим sample/full и путь к YAML. |
| `REVIEW_SNAPSHOT`, `RADAR_CUTOFF_EVIDENCE` | Проверенная дата среза и её обоснование для ноутбука 01. |
| `COMPLETE_REVIEW_COVERAGE` | Только при подтверждённой полноте отсутствие отзыва считается нулём. |
| `RADAR_TRAIN_END`, `RADAR_VALID_END` | Исключающие правые границы. Даты в формате YYYY-MM-DD. |
| `RADAR_COST_FP`, `RADAR_COST_FN` | Цена ложного хита и пропуска. Задайте обе переменные либо оставьте обе пустыми. |
| `RADAR_QRELS` | Локальный JSON с оценками релевантности для поиска. |
| `RADAR_ANALYTICS_MODE` | По умолчанию project. Режим synthetic только для изолированных проверок. |
| `RADAR_ROOT`, `RADAR_API_URL` | Корень проекта и базовый адрес API для тетрадей. |
| `RADAR_CHECK_DIR`, `RADAR_NOTEBOOK_ENGINE` | Папка тестов и выбор nbconvert либо papermill. |

Для оценки поиска укажите в `RADAR_QRELS` путь внутри контейнера к JSON-массиву из 1–500 записей. Каждая запись содержит `query_app_id` из теста и список `relevant_app_ids` из первых 10 000 игр обучающей выборки. Все методы сравниваются при одинаковом K до 10. Без разметки измеряется только охват выдачи по выборке до 128 запросов. Метрики релевантности в этом случае отсутствуют. Гибридный поиск усредняет сходство TF-IDF и плотных векторов. LSA обучается на текстах кандидатов. Кластеризация сравнивается на одних и тех же векторах до 2 000 тестовых игр. Числа групп у алгоритмов независимы.

### Проверки в изолированной среде

```bash
python -m pip install pytest nbconvert
python -m scripts.selfcheck
python -m pytest -q
RADAR_ANALYTICS_MODE=synthetic RADAR_CHECK_DIR=/tmp/steam-checks SPARK_MASTER='local[16]' PYTHONPATH=. python tests/spark_parity.py
cd frontend && npm ci && npm run build
```

Проверки предполагают установленное окружение проекта. Для варианта без ZMQ установите `papermill` и задайте `RADAR_NOTEBOOK_ENGINE=papermill`. Тест выполняет пять ноутбуков на синтетических данных до шага подтверждения удаления. Исторические результаты ниже относятся к прежнему серверному запуску.

## Project status — 2026-12-17

The historical pipeline (notebooks 00–06) has completed and is the currently published version (v1). The first recurring Steam API refresh (v2 candidate) is running through Airflow, with a cutoff of **2026-12-16 UTC**. The candidate is not yet trained or published. The existing dashboard and models remain available during collection. Historical cleanup (07) is not confirmed.

## Results from the first full server run

The following figures come from the supplied server logs and notebook outputs, not from synthetic data or benchmark estimates.

| Result | Measured value |
|---|---:|
| Data sources | 3 |
| Input files | 15 (2 Parquet, 13 CSV) |
| Main review CSV rows | 113,883,717 |
| Filtered review CSV rows | 498,094 |
| Auxiliary review CSV rows | 15,437,471 |
| Total review rows scanned | 129,819,282 |
| Spark review chunks | 189 |
| Uncompressed review CSV size | 45.17 GiB |
| Ingestion elapsed time | 38 min 49 sec |
| Compact review projections and checkpoints after ingestion | 0.293 GiB |
| Free disk after ingestion | 13.74 GiB |
| Labeled game-level rows published in ClickHouse | 52,889 |
| Eligible search catalog (Parquet row count before indexing) | 59,197 |

Review counts include overlaps. They are not unique review counts. The ingestion log confirms every CSV member was verified. Notebook 06 was reported complete; the final live index count and API results can be checked in the dashboard. Notebook 07 cleanup has not been confirmed yet. The numbers above describe the observed run, not all future runs. The exact unique app/review coverage of the original sources has not been established.

### Current Steam refresh (candidate, not serving)

| Result | Value |
|---|---:|
| Requested observation cutoff | 2026-12-16 UTC |
| Combined eligible metadata catalog | 146,728 games |
| Queue for Steam API collection | 87,531 games |
| Metadata Parquet revision | `9ed3320922f8eacdffea796469b433012eecff6` |
| Collection progress reported by operator on 2026-12-17 | Approximately 10% |
| Candidate model metrics | Pending |

The catalog is approximately 2.48 times the original search catalog. The queue includes launches after 2022-11-03 (not only games released after 2023). The 10% figure is a dated operator report, not a live count. The exact aggregated review count and completed/unknown game counts must be read from the workspace. Do not add Steam API aggregate review counts to the 129.8 million scanned CSV rows and present the sum as unique reviews or physically processed rows.

## Business questions

- Which genres have more releases and higher conservative ratings in the observed historical cohort?
- Which games are close to a new idea in terms of description and gameplay?
- What is the estimated probability of meeting an early hit definition?
- Which features contribute most to the model output?

## Dashboard

The interface is an English, responsive, single-page HTML/CSS/JavaScript dashboard served by FastAPI. It has no Node build step, CDN dependencies or separate frontend container. It reads real ClickHouse data and saved reports. It does not use mock metrics or hard-coded KPI values.

| Page | Purpose |
|---|---|
| Overview | Live counts, observed hit share, release chart, source coverage |
| Market analytics | Annual game counts, Wilson ratings, genre filter, saturation, developer ranking |
| Game discovery | Semantic text search, title lookup, App ID similarity, Steam store links |
| Launch prediction | Labeled form, fillable example, calibrated probability, rating, genres and signed SHAP factors |
| Model performance | Actual test metrics, baselines, per-genre F1, threshold sensitivity and SHAP images |
| Data pipeline | Source coverage, time policy and notebook workflow |

Try these inputs:

- Semantic search: `Open world survival game with crafting` or `Cozy farming RPG with fishing`.
- Title lookup: `Stardew Valley`. Select **Similar games** on a result, or enter App ID `413150` in the App ID mode. Results depend on the published catalog.
- Prediction: choose **Fill example**, inspect the inputs and select **Run launch prediction**. The example is illustrative inference input, not a training record or a real game. Use English descriptions, comma-separated genres and studio names, price in USD and a planned release date. Other metadata can be set under **Additional game metadata**.

No numerical prediction or search example is claimed here without a captured API response.

## Stack

| Layer | Technology |
|---|---|
| Runtime | Python 3.11, Debian Bookworm, OpenJDK 17, Docker Compose |
| Data ingestion | HTTP Range, Hugging Face Hub, Kaggle, Steamworks public review API, requests, PyArrow 19.0.1 |
| Incremental state | SQLite durable per-app checkpoints and closed-window cache |
| Processing | PySpark 3.5.5 in local mode, Parquet + ZSTD |
| Warehouse | ClickHouse 24.8, clickhouse-connect 0.8.17 |
| ML | CatBoost 1.2.8, scikit-learn 1.6.1, SHAP 0.47.2 |
| NLP | sentence-transformers 3.4.1, all-MiniLM-L6-v2, CPU PyTorch |
| Research | JupyterLab 4.3.6, Python notebooks |
| Serving | FastAPI 0.115.12, Uvicorn, HTML/CSS/JavaScript, SVG charts |
| Orchestration | Airflow 2.10.5, SequentialExecutor, scheduled Steam refresh and manual ML publication |

## Architecture

```mermaid
flowchart TD
  HF[Hugging Face pinned metadata] --> G[Spark metadata normalization]
  K[Historical Kaggle ZIP archives] --> R[HTTP Range + Arrow CSV blocks]
  R --> P[Temporary full-column Parquet]
  P --> S[Spark full-column profiles]
  S --> C[Atomic checkpoints and compact projection]
  S --> D[Delete transient chunks]
  C --> B[Deduplication and historical labels]
  G --> B
  B --> H[Historical features and ML v1]
  H --> LIVE[Live models and ClickHouse tables]
  AF[Airflow every two months] --> Q[Prepare or resume dated workspace]
  G --> Q
  B --> L[Persistent legacy baseline]
  L --> Q
  ST[Steamworks review API] --> V[Validate counts and bounded pagination]
  Q --> V
  V --> SQ[SQLite per-app checkpoints]
  SQ --> CA[Persistent successful closed windows]
  CA --> Q
  SQ --> F[Candidate features and notebook 02 models]
  F --> M[Candidate index and metrics]
  M --> A{Explicit publication approval}
  A --> LIVE
  LIVE --> API[FastAPI]
  API --> UI[Dashboard]
  A --> X[Verified candidate cleanup]
```

## Repository structure

```text
steam-launch-radar/
├── airflow/scripts/
│   └── steam_incremental_update_dag.py  # Scheduled collection
├── data/
│   ├── raw/                  # Downloaded metadata only; temporary research data
│   ├── processed/            # Historical checkpoints and ML datasets
│   ├── cache/                # Source/model download cache
│   ├── steam_update/         # Isolated dated research workspaces
│   └── steam_update_state/   # Persistent baseline and closed-window cache
├── db/init/                  # ClickHouse SQL schema
├── docs/
│   ├── reports/              # Published profiles, metrics and SHAP plots
│   └── steam_update.md       # Additional refresh guide (see this README for latest status)
├── frontend/src/index.html   # Dashboard
├── models/
│   ├── artifacts/            # Final model bundle, history, encoder and temporary training files
│   └── notebooks/            # 00–04, model definitions in 02
├── scripts/                  # Historical pipeline and serving API
│   ├── api.py
│   ├── train.py              # Notebook runner, model artifacts and reports
│   ├── analytics.py          # Scoring, snapshots and charts
│   ├── notebook_workflow.py  # Stage locks, subprocesses and checkpoints
│   ├── analytics_metrics.py  # Shared features and evaluation metrics
│   ├── steam_client.py       # Reviews, validation and baseline state
│   ├── run_steam_refresh.py  # Scheduled refresh entry point
│   └── sync_steam_reviews.py # Prepare, probe, collect, train, stage, promote, cleanup
├── spark/                    # Local Spark configuration
├── spark-state/              # Pipeline state and scratch
├── .env.example
├── .gitignore
├── docker-compose.yml
├── Dockerfile                # One multi-stage Dockerfile
├── requirements.txt
└── README.md
```

## Data sources and licenses

- [FronkonGames Steam Games Dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) — MIT as listed by the source. Real Parquet revision is pinned by ingestion.
- [100M+ Steam Reviews](https://www.kaggle.com/datasets/kieranpoc/steam-reviews) — MIT as reported by Kaggle during the run. All CSV members are scanned. Only `all_reviews/all_reviews.csv` provides labels.
- [Steam Reviews Dataset](https://www.kaggle.com/datasets/forgemaster/steam-reviews-dataset) — auxiliary EDA only. Check the source license before redistribution.

- [Steamworks IUserReviewsService](https://partner.steamgames.com/doc/webapi/IUserReviewsService) — fourth source, used by the incremental refresh for public date-filtered review counts; no publisher API key is used. Steam access conditions and rate limits apply.

The repository does not redistribute source data. The primary review source has 24 observed columns and the auxiliary source has 13. The full actual schemas, null counts and data ranges are written to `docs/reports/profile.json`. The games metadata description is taken from the real source field `About the game`; missing short/detailed description fields are not fabricated.

## Bounded-disk ingestion

The full review archives are larger than the available local disk. The pipeline reads their ZIP members remotely with HTTP Range (16 MiB blocks). It validates HTTP 206 responses, range and archive identity. Kaggle requests use IPv4 and bounded retries. Arrow reads CSV in 64 MiB blocks. Four batches form a temporary full-column Parquet chunk (approximately 256 MiB uncompressed; record boundaries vary).

Spark reads every row and column in each chunk, profiles missing values, character lengths, recognized dates and votes. It commits statistics and compact review projections together, then deletes the full-column Parquet. The primary projection contains only app ID, review ID, timestamp and vote within the first 365 days after a known release. Auxiliary reviews are profiled separately and are not merged into training labels.

Chunk checkpoints are pinned to member CRC, size, schema, game revision and chunk policy. Completed members are reused. After interruption within a compressed member, reading replays from the start and skips committed chunks after verification; it is not random-access deflate resume. Thirty-two game hash buckets support exact `(app_id, review_id)` deduplication within the selected label window. Conflicting duplicate labels stop the pipeline.

The disk guard keeps a target reserve of 5 GiB and polls during notebook subprocesses. It is not a hard filesystem quota: Spark spills, separate Docker volumes and other workloads may affect available space. In `sample` mode a stable 5% game hash is selected after the complete review scan. Notebook 00 defaults to `full` and selects all eligible games.

## Time policy and leakage protection

The observed main review range is **2010-10-15 22:24:52 – 2023-11-03 16:16:25**. The current run uses **2023-11-03** as a conservative observation cutoff, not proof of complete coverage. `COMPLETE_REVIEW_COVERAGE=False` remains in effect. Games without observed reviews in the window have unknown labels, not automatic zero counts.

| Split | Release date range in published v1 |
|---|---|
| Train | Before 2021-01-01 |
| Validation / calibration cohort | 2021 (observed calibration dates 2021-01-01 through 2021-10-02) |
| Test | 2022-01-01 to 2022-11-03 |

The 12-month maturity requirement makes the original 2023+ test infeasible with the observed cutoff. Notebook 02 uses the historical split above. For hit/rating training and calibration, label availability must also precede the corresponding split boundary; recent releases within train/validation can therefore be excluded. Keep the 12-month filter, exclude demos/playtests and empty descriptions, and use only games with valid dates.

For the December 2026 candidate, nominal boundaries are train before 2024-01-01, validation in 2024 and test from 2025-01-01 through 2025-12-16, subject to complete label windows and the same maturity rules. Recent 2026 releases can enter the search catalog and coverage reporting, not the mature prediction training cohort.

Features use description, genres, categories, price, languages, platforms, age, release date, developer, publisher and time-safe history. Reviews, owners, playtime, peak CCU, recommendations, Metacritic and user scores are not features. Target history uses only releases strictly before the prediction date and only mature label events available strictly before that date. Notebook checks cover feature allowlists and sampled historical events. Current game metadata is not a verified historical pre-release snapshot, so this is not a leakage-free prospective benchmark.

## ML tasks and measured metrics

| Task | Baseline | Model |
|---|---|---|
| Multilabel genres | TF-IDF + OneVsRest LogisticRegression | Sentence embeddings + LogisticRegression, TF-IDF + LinearSVC |
| Hit classification | Constant training prevalence | CatBoost with and without calibration, Logistic Regression, Random Forest |
| Rating regression | Training genre mean rating | CatBoostRegressor, Ridge, Random Forest |
| Semantic retrieval | TF-IDF | Sentence embeddings, LSA, hybrid ranking |
| Segmentation | K-Means | Diagonal Gaussian mixture |

Comparisons use chronological holdouts. Validation determines the cost-sensitive hit threshold when both costs are supplied. Serving still uses calibrated CatBoost, CatBoost regression, the embedding-based genre classifier and cosine search in ClickHouse. The additional models are evaluated offline.

The hit rule is at least 500 reviews and at least 80% positive in the first 90 days. The report includes training threshold sensitivity at 100, 500 and 1,000 reviews. The rating target is the Wilson lower confidence bound of the positive-vote share (0 to 1); it is not the raw approval percentage.

### Published v1 evaluation (actual server `metrics.json`)

| Split for launch-outcome models | Game-level records |
|---|---:|
| Training | 32,901 |
| Calibration | 6,769 |
| Held-out test | 8,580 |
| Total | 48,250 |

These are the reported outcome split sizes, not a count of all NLP training samples or of the unique games in all raw reviews. Individual tasks can further filter rows.

| Genre classifier | Micro-F1 ↑ | Macro-F1 ↑ | Hamming loss ↓ |
|---|---:|---:|---:|
| TF-IDF | **0.667471** | 0.206842 | **0.052271** |
| Sentence embeddings | 0.636089 | **0.225180** | 0.057639 |

TF-IDF performs better on micro-F1 and Hamming loss; embeddings perform better on macro-F1. Several rare labels have zero F1. The 33-label taxonomy contains software/video categories as well as game genres. For example, TF-IDF F1 is 0.831826 for Indie, 0.743253 for Action and 0.664365 for Adventure.

| Hit classifier | PR-AUC ↑ | ROC-AUC ↑ | F1 ↑ | Brier ↓ |
|---|---:|---:|---:|---:|
| Constant baseline | 0.035198 | 0.500000 | 0.000000 | 0.033959 |
| CatBoost uncalibrated | 0.274789 | 0.882293 | **0.138504** | 0.029331 |
| CatBoost calibrated | 0.274789 | 0.882293 | 0.109195 | **0.029034** |

Training hit prevalence is 3.5622%; median review count is 12. The calibrated classifier improves PR-AUC about 7.8 times over baseline and improves Brier score modestly over the uncalibrated model. Low thresholded F1 remains a limitation. Ranking quality is stronger than binary decision quality. Select future operating thresholds using validation data, not the held-out test.

| Rating regressor | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Genre-mean baseline | 0.226423 | 0.265410 | 0.007864 |
| CatBoost | **0.187827** | **0.229919** | **0.255465** |

MAE improves approximately 17.0% and RMSE 13.4% versus baseline. The absolute rating error remains material (about 18.8 points on a 0–100 Wilson scale). The new Steam candidate has no measured ML metrics yet; comparisons across different test years are not controlled comparisons.

SHAP plots are generated from held-out examples and displayed in the dashboard. The report files are retained after cleanup:

- [Actual metric report](docs/reports/metrics.md)
- [Hit SHAP plot](docs/reports/shap_hit.png)
- [Rating SHAP plot](docs/reports/shap_rating.png)

## Run and use

### Existing server: safe dashboard updates during Steam collection

The Compose services `api` and `airflow` are separate containers, both using the project bind mount `.:/app`. The dashboard route returns `FileResponse(ROOT/'frontend/src/index.html')`, so frontend-only HTML/CSS/JavaScript edits take effect on the next page load without a container restart. Apply only the intended frontend files and README, preferably via an atomic file replacement. Refresh with Ctrl+F5.

If `scripts/api.py` changes, keep the same read-only API contracts and restart **only** the API service:

```bash
cd /opt/Steam-ML
docker compose restart api
curl -fsS http://10.11.10.204:18476/health
```

This briefly interrupts serving, not the separate Airflow collector. Do not run `docker compose down`, a whole-stack recreate/build, volume deletion, cleanup, or overwrite active collection scripts/shared utilities while the job runs. Do not apply a full repository ZIP blindly. Avoid schema changes, mutations of serving artifacts and heavy concurrent Spark/ML workloads. New frontend features must distinguish published data from the in-progress candidate and tolerate missing candidate reports. A new search catalog is not available in the live API until publication. Read-only research can use existing tables or committed workspace data with resource limits; do not bypass the shared pipeline lock for writes.

### New installation / new research run

Copy `.env.example` to `.env`. Set the ClickHouse password, Kaggle credentials, Jupyter token, local IP and free ports. Keep `.env` private and excluded from Git and Docker build context.

```bash
cp .env.example .env
# Edit .env before starting.
docker compose up -d --build
```

Open JupyterLab and run one notebook at a time. Use Python 3 and **Run All Cells**. Shut down the previous kernel before the next stage. Review the cutoff and split configuration in notebook 01. Do not run Airflow in parallel with notebooks. The original research DAG is manual. The separate `steam_incremental_update` DAG uses the shared stage lock and a recurring collection schedule; do not run it concurrently with research stages that mutate data.

| Notebook | Work |
|---|---|
| 00_download_data | Download and checkpoint source datasets |
| 01_data_preparation | Audit, deduplication, historical features, time splits and ClickHouse |
| 02_model_training | Define all learning algorithms and backtests, train the three serving tasks and their comparisons |
| 03_evaluation_analytics | Publish the serving bundle and index, run research functions from 02 and display all six reports |
| 04_cleanup_datasets | Preview storage and confirm cleanup separately |

The server resource profile is documented above. Local Spark uses 16 threads with the existing 18 GiB driver heap. Container limits are ceilings and do not reserve RAM.

### Local server URLs

| Service | Address |
|---|---|
| Dashboard | http://10.11.10.204:18476/ |
| API documentation | http://10.11.10.204:18476/docs |
| Health | http://10.11.10.204:18476/health |
| JupyterLab | http://10.11.10.204:18478/lab/tree/models/notebooks |
| Airflow | http://10.11.10.204:18477/ |

These are private-network addresses. For external deployment use appropriate authentication, TLS and access control. The dashboard is not an authenticated public service.

## Serving API and warehouse

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Check API and local serving artifacts |
| GET | `/search?q=...&k=10` | Text similarity |
| GET | `/lookup?q=...` | Find a game title |
| GET | `/similar/{app_id}?k=10` | Similar indexed games |
| POST | `/predict` | Launch probability, Wilson rating, genres and SHAP |
| GET | `/trends`, `/developers` | Original mart endpoints |
| GET | `/dashboard/overview` | Live counts and source-profile summary |
| GET | `/dashboard/market` | Full annual and genre series, saturation and top developers |
| GET | `/dashboard/metrics` | Measured model metrics and SHAP availability |
| GET | `/dashboard/shap/{task}` | Fixed hit/rating SHAP image |

`core.games` keeps compact labeled game-level values. `marts.genre_year`, `marts.developers` and `marts.genre_saturation` are analytics views. `marts.embeddings` is the searchable vector index. MergeTree sorting is `(release_date, app_id)` for game analytics and `app_id` for embeddings. Stage tables are exchanged to avoid duplicate inserts. The raw ClickHouse review table is not populated by this pipeline. Genre counts are multi-label counts; annual unique game counts are queried from `core.games`. The currently published dashboard omits blank genre labels and displays a partial 2022 cohort, not the full Steam market. The candidate remains separate until explicitly promoted.

## Incremental Steam refresh and Airflow

The `steam_incremental_update` DAG uses `scripts.run_steam_refresh` and task `refresh_steam_data`. It collects new research data only. Model training and promotion remain manual in Jupyter. The initial collection is a multi-day backfill; later runs reuse successful full windows and collect missing or extended windows. The following settings are implemented in the scheduled DAG:

| Setting | Value |
|---|---|
| Schedule | `0 2 1 2,4,6,8,10,12 *` (UTC) |
| Regular runs | Feb, Apr, Jun, Aug, Oct, Dec 1 at 02:00 UTC |
| First regular run | 2027-02-01, subject to DAG remaining enabled |
| Cutoff | Previous complete UTC day, or explicit `asof` |
| Freshness threshold | 45 days |
| Catchup | Disabled |
| Maximum active runs / tasks | 1 / 1 |
| Airflow retries | 2, separated by 2 hours |
| Per-attempt timeout | 7 days |
| API interval | 1.2 seconds by default; minimum 1 second |
| Disk target reserve | 5 GiB (not a hard quota) |
| Automatic model publication | No |

A pending workspace is resumed at its original cutoff, not overwritten with a new one. A completed workspace awaiting review/cleanup prevents creation of a second workspace. `force=true` bypasses freshness only; `full_rescan=true` is an explicit alternate source policy, not a way to overwrite an existing legacy-mode workspace. Airflow uses SequentialExecutor, so the long-running collection can occupy its only task slot.

### API source and reliability

- Uses `IUserReviewsService/GetAppReviews/v1/`, explicit UTC date bounds, all languages and purchase types, including off-topic activity. The interval is `[release day, min(release + 90 days, cutoff + 1 day))`; API end is inclusive and receives the exclusive end minus one second.
- Requests all/positive/negative `total_matching` and checks consistency and returned sample dates/votes. Two live non-empty short windows are validated against cursor pagination and adjacent-window additivity before bulk collection. These checks do not prove global coverage.
- Empty JSON, invalid JSON, transient network errors, HTTP 429 and server errors have bounded retries. The client respects Retry-After. If filtered responses contradict the unfiltered total or vote type, bounded unfiltered pagination (up to 10,000 reviews) can recover a count, with ID deduplication and cursor/date checks. An unrecoverable app-specific result is recorded as unknown (NULL) where the collector can establish healthy controls; sustained API errors can still stop the run for retry. A confirmed zero is different from an unavailable game.
- Each processed app commits to SQLite with `synchronous=FULL`. Unknown labels are excluded from model training and not cached as successful closed windows. Completed full 90-day successful windows are reused by app ID, dates and policy in subsequent cycles; partial/unavailable windows may be queried again. They are not automatically refreshed for later edits/deletions.
- No review texts or author data are retained by the refresh. Counts describe currently visible public reviews created in the specified windows, not lifetime reviews, historical vote snapshots or an exhaustive archive of Steam.

### Current collection and monitoring

The current workspace is `data/steam_update/2026-12-16/`, with `manifest.json`, `all_catalog/`, `legacy_labels/`, `probe.json` and `counts.sqlite`. Server logs confirmed resume from 110 then 225 then 437 apps, and a successful pagination recovery for app 777390 (823 total, 720 positive). The operator subsequently reported roughly 10% progress. A full multi-day completion has not been verified.

```bash
cd /opt/Steam-ML
docker compose exec airflow airflow dags list-runs -d steam_incremental_update
docker compose top airflow
docker compose exec airflow python -m scripts.sync_steam_reviews status --asof 2026-12-16
df -h .
du -sh data/steam_update data/steam_update_state
```

`completed_apps` includes processed unknown/unavailable apps, `remaining_apps` is the pending queue, and `observed_reviews` sums successful observed counts. To distinguish these groups, run a read-only query on the checkpoint database:

```bash
docker compose exec -T airflow python - <<'PY'
import sqlite3
with sqlite3.connect('file:/app/data/steam_update/2026-12-16/counts.sqlite?mode=ro', uri=True, timeout=30) as db:
    print(dict(zip(('queued','processed','known','unknown','reviews','positive'), db.execute("""
        SELECT count(*), count(observed_at), count(n_reviews),
               count(CASE WHEN observed_at IS NOT NULL AND n_reviews IS NULL THEN 1 END),
               coalesce(sum(n_reviews),0), coalesce(sum(n_positive),0) FROM queue
    """).fetchone())))
PY
```

For detailed progress use Airflow Grid → `refresh_steam_data` → Logs, selecting the newest attempt. Alternatively:

```bash
docker compose exec airflow bash -c '
DIR="$(airflow config get-value logging base_log_folder)/dag_id=steam_incremental_update"
LOG=$(find "$DIR" -name "attempt=*.log" -printf "%T@ %p\n" | sort -nr | head -1 | cut -d" " -f2-)
echo "$LOG"; tail -n 40 "$LOG"
'
```

For a live view use `tail -f` on the selected file. Re-run the discovery command after a retry to select the new attempt. A DAG run marked `running` may have a task waiting for retry; inspect task state and the actual process. The running scheduler task is independent of SSH. Use `dags trigger` only when there is no active collection, and `dags test` only for deliberate foreground testing (it performs real work and an interrupted test can leave stale run state). Do not trigger duplicate runs to check progress.

### After collection

1. Verify the queue has no pending apps, inspect unavailable counts and source coverage. Do not assume every processed app has a usable label.
2. For the collected cutoff, run the `features` and `train` stages of `python -m scripts.sync_steam_reviews` with the same `--asof YYYY-MM-DD`. Training reads notebook 02 and writes to the isolated candidate workspace. Review its metrics and data checks.
3. Run the `stage` command for that cutoff. Inspect `core.games_steam_next` and `marts.embeddings_steam_next`. Only confirm `PUBLISH STEAM UPDATE` when ready. Individual table exchanges are atomic. The complete files and tables switch spans multiple operations. Avoid serving traffic during promotion and inspect the publication journal if interrupted.
4. Verify prediction, search and market analytics before considering cleanup. Never run cleanup while collection, publication or recovery is active.

## Final cleanup and persistent assets

Historical notebook 04 requires `DELETE DATASETS` after preview and verification. It removes intermediate data, training artifacts, caches and Spark scratch. The separate Steam candidate cleanup requires a verified publication and explicit confirmation with `DELETE STEAM RESEARCH`.

Preserve:

- `models/artifacts/bundle.joblib`, `encoder/`, `prediction_history.parquet` — published serving artifacts.
- ClickHouse `core.games`, `marts.embeddings` and analytics views; `docs/reports/` — published metrics, profiles and SHAP plots.
- `data/steam_update_state/legacy_baseline/` — original compact label/metadata baseline.
- `data/steam_update_state/closed_windows.sqlite` and `last_collection.json` — reusable counts and successful collection marker (marker is written only after completion).
- The active dated workspace until publication and verified cleanup. It contains the resumable queue; do not delete it to reclaim disk while the job is in progress.

## Limitations and future work

- Retrospective data; no verified pre-release metadata archive. Review coverage is not fully verified, sources overlap, and survival bias is possible. Historical review votes can be edited/deleted.
- Steam-only data. Models estimate the defined target, not revenue, causation or guaranteed commercial success. Out-of-period probabilities may be poorly calibrated.
- The published historical test is from 2022. The 2025 test and 2026 catalog are candidate scope, not published evaluation. Newer data do not guarantee better performance.
- Improve threshold selection, rare-label handling, calibration and rating features; compare model versions on a common independent cohort.
- Benchmark exact cosine search and consider compatible embedding reuse as the catalog grows. Search quality is not yet independently measured.
- Add prospective validation, monitoring, data provenance and authenticated public serving before a production deployment. The current refresh has demonstrated checkpoint recovery and fallback on the server, not a completed full cycle.

## Resume highlights

- Implemented a bounded-disk Spark pipeline scanning 129.8 million review rows across 15 files from three historical sources without storing complete review archives.
- Published 52,889 game-level records in ClickHouse and prepared a 59,197-game semantic catalog.
- Built and evaluated CatBoost launch classifiers/regressors and multilabel NLP models; achieved historical test ROC-AUC 0.8823, PR-AUC 0.2748 and rating MAE 0.1878.
- Built a FastAPI analytics dashboard and a checkpointed, scheduled Airflow refresh using public Steam review-window counts; first expanded-catalog collection is in progress.

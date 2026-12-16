# Steam Launch Radar

A reproducible data engineering and machine learning project for Steam game research. Explore past launches, find similar games and estimate early launch outcomes before release. It is a retrospective research prototype for publishers, studios and market analysts. It does not predict sales or revenue.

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

Review counts include overlaps. They are not unique review counts. The ingestion log confirms every CSV member was verified. Notebook 06 was reported complete; the final live index count and API results can be checked in the dashboard. Notebook 07 cleanup has not been confirmed yet. The numbers above describe the observed run, not all future runs.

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
| Data ingestion | HTTP Range, Hugging Face Hub, Kaggle, PyArrow 19.0.1 |
| Processing | PySpark 3.5.5 in local mode, Parquet + ZSTD |
| Warehouse | ClickHouse 24.8, clickhouse-connect 0.8.17 |
| ML | CatBoost 1.2.8, scikit-learn 1.6.1, SHAP 0.47.2 |
| NLP | sentence-transformers 3.4.1, all-MiniLM-L6-v2, CPU PyTorch |
| Research | JupyterLab 4.3.6, Python notebooks |
| Serving | FastAPI 0.115.12, Uvicorn, HTML/CSS/JavaScript, SVG charts |
| Orchestration | Airflow 2.10.5 (optional manual DAG) |

## Architecture

```mermaid
flowchart TD
  HF[Hugging Face games Parquet] --> G[Spark games profile]
  K[Both Kaggle ZIP archives] --> R[HTTP Range 16 MiB]
  R --> A[Arrow CSV blocks 64 MiB]
  A --> P[Temporary full-column Parquet]
  P --> S[Spark full-column profiles]
  G --> S
  S --> C[Atomic chunk checkpoint and label-window projection]
  S --> D[Delete full-column Parquet]
  C --> B[Spark hash bucket dedup and labels]
  B --> H[Point-in-time history and compact features]
  H --> M[Genre / hit / rating models]
  H --> CH[ClickHouse serving tables]
  M --> API[FastAPI]
  M --> E[Local encoder and embedding index]
  E --> CH
  CH --> API
  REP[Metrics JSON and SHAP reports] --> API
  M --> REP
  API --> UI[Dashboard]
  API --> F[Verify before and after cleanup]
  F --> X[Delete research datasets and caches]
```

## Repository structure

```text
steam-launch-radar/
├── airflow/scripts/          # Optional DAG
├── data/
│   ├── raw/                  # Downloaded metadata only; temporary research data
│   └── processed/            # Checkpoints, projections and ML datasets
├── db/init/                  # ClickHouse SQL schema
├── docs/reports/             # Data profiles, metrics and SHAP plots
├── frontend/src/index.html   # Dashboard
├── models/
│   ├── artifacts/            # Final model bundle, history, encoder and temporary training files
│   └── notebooks/            # 00–07 research workflow
├── scripts/                  # Ingest, transform, load, train, evaluate, publish and API
├── spark/                    # Local Spark configuration
├── spark-state/              # Pipeline state and scratch
├── utils/                    # Shared config, feature logic, streaming, search and notebook helpers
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

The repository does not redistribute source data. The primary review source has 24 observed columns and the auxiliary source has 13. The full actual schemas, null counts and data ranges are written to `docs/reports/profile.json`. The games metadata description is taken from the real source field `About the game`; missing short/detailed description fields are not fabricated.

## Bounded-disk ingestion

The full review archives are larger than the available local disk. The pipeline reads their ZIP members remotely with HTTP Range (16 MiB blocks). It validates HTTP 206 responses, range and archive identity. Kaggle requests use IPv4 and bounded retries. Arrow reads CSV in 64 MiB blocks. Four batches form a temporary full-column Parquet chunk (approximately 256 MiB uncompressed; record boundaries vary).

Spark reads every row and column in each chunk, profiles missing values, character lengths, recognized dates and votes. It commits statistics and compact review projections together, then deletes the full-column Parquet. The primary projection contains only app ID, review ID, timestamp and vote within the first 365 days after a known release. Auxiliary reviews are profiled separately and are not merged into training labels.

Chunk checkpoints are pinned to member CRC, size, schema, game revision and chunk policy. Completed members are reused. After interruption within a compressed member, reading replays from the start and skips committed chunks after verification; it is not random-access deflate resume. Thirty-two game hash buckets support exact `(app_id, review_id)` deduplication within the selected label window. Conflicting duplicate labels stop the pipeline.

The disk guard keeps a target reserve of 5 GiB and polls during notebook subprocesses. It is not a hard filesystem quota: Spark spills, separate Docker volumes and other workloads may affect available space. In `sample` mode a stable 5% game hash is selected after the complete review scan. Notebook 00 defaults to `full` and selects all eligible games.

## Time policy and leakage protection

The observed main review range is **2010-10-15 22:24:52 – 2023-11-03 16:16:25**. The current run uses **2023-11-03** as a conservative observation cutoff, not proof of complete coverage. `COMPLETE_REVIEW_COVERAGE=False` remains in effect. Games without observed reviews in the window have unknown labels, not automatic zero counts.

| Split | Release date range in current run |
|---|---|
| Train | Before 2021-01-01 |
| Validation | 2021-01-01 to 2021-12-31 |
| Test | 2022-01-01 to 2022-11-03 |

The 12-month maturity requirement makes the original 2023+ test infeasible with the observed cutoff. Notebook 02 uses the historical split above. For hit/rating training and calibration, label availability must also precede the corresponding split boundary; recent releases within train/validation can therefore be excluded. Keep the 12-month filter, exclude demos/playtests and empty descriptions, and use only games with valid dates.

Features use description, genres, categories, price, languages, platforms, age, release date, developer, publisher and time-safe history. Reviews, owners, playtime, peak CCU, recommendations, Metacritic and user scores are not features. Target history uses only releases strictly before the prediction date and only mature label events available strictly before that date. Notebook checks cover feature allowlists and sampled historical events. Current game metadata is not a verified historical pre-release snapshot, so this is not a leakage-free prospective benchmark.

## ML tasks and measured metrics

| Task | Baseline | Model |
|---|---|---|
| Multilabel genres | TF-IDF + OneVsRest LogisticRegression | Sentence embeddings + OneVsRest LogisticRegression |
| Hit classification | Constant training prevalence | CatBoost + validation-only logistic calibration |
| Rating regression | Training genre mean rating | CatBoostRegressor |
| Semantic retrieval | — | Normalized sentence embeddings + exact cosine distance in ClickHouse |

The hit rule is at least 500 reviews and at least 80% positive in the first 90 days. The report includes training threshold sensitivity at 100, 500 and 1,000 reviews. The rating target is the Wilson lower confidence bound of the positive-vote share (0 to 1); it is not the raw approval percentage.

The user's training and publication notebooks were reported complete, but their final `metrics.json` / `metrics.md` numerical values were not supplied with this update. Do not invent them. Read `docs/reports/metrics.md` or open **Model performance** for actual values.

| Task | Metrics (baseline and model) | Value in this README |
|---|---|---|
| Genres | Micro-F1, macro-F1, Hamming loss, F1 by genre | [verify: measured metrics.json] |
| Hit | PR-AUC, ROC-AUC, F1, Brier score | [verify: measured metrics.json] |
| Rating | MAE, RMSE, R² | [verify: measured metrics.json] |

SHAP plots are generated from held-out examples and displayed in the dashboard. The report files are retained after cleanup:

- [Actual metric report](docs/reports/metrics.md)
- [Hit SHAP plot](docs/reports/shap_hit.png)
- [Rating SHAP plot](docs/reports/shap_rating.png)

## Run and use

### Existing server: dashboard-only update

Apply this ZIP over `/opt/Steam-ML` with the directory structure unchanged. The update replaces `frontend/src/index.html`, `scripts/api.py` and this README only. Keep the current `.env`, models, ClickHouse volumes and reports. The project is bind-mounted at `/app`.

```bash
cd /opt/Steam-ML
docker compose restart api
```

No rebuild, retraining, dataset download or database migration is needed. Refresh the browser. The four added API endpoints are read-only and use the existing serving schema and report files. If a report is missing, the UI shows an explicit unavailable state.

### New installation / new research run

Copy `.env.example` to `.env`. Set the ClickHouse password, Kaggle credentials, Jupyter token, local IP and free ports. Keep `.env` private and excluded from Git and Docker build context.

```bash
cp .env.example .env
# Edit .env before starting.
docker compose up -d --build
```

Open JupyterLab and run one notebook at a time. Use Python 3 and **Run All Cells**. Shut down the previous kernel before the next stage. Review the cutoff and split configuration in notebook 02. Do not run Airflow in parallel with notebooks. Airflow is optional and its manual DAG uses the stage lock; it needs the verified cutoff and matching split settings in its environment.

| Notebook | Work |
|---|---|
| 00_download_data | Full source scan, temporary Parquet, Spark profiles and checkpoints |
| 01_data_profile_eda | Schemas, missing data, sizes, date/vote/year profiles |
| 02_spark_features_clickhouse | Time policy, bucket dedup, labels, history, leakage checks, serving tables |
| 03_genre_classification | Genre baselines and text embeddings |
| 04_hit_classification | CatBoost, calibration and SHAP |
| 05_rating_regression | Wilson regression, genre baseline and SHAP |
| 06_evaluation_publish | Actual reports, final models, local encoder, vector index, API checks |
| 07_cleanup_datasets | Preview, confirm and verify cleanup |

The current server has 50 GB RAM and 24 CPU cores in total. The configured notebook limit is 27 GiB and 8 CPU cores; Spark uses `local[6]` with an 18 GiB driver heap inside that limit. These are limits, not reservations. Avoid simultaneous heavy workloads across projects. Spark is local to the notebook; there is no separate Spark Master in this project. A Spark UI, if separately mapped, exists only during a live session.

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

`core.games` keeps compact labeled game-level values. `marts.genre_year`, `marts.developers` and `marts.genre_saturation` are analytics views. `marts.embeddings` is the searchable vector index. MergeTree sorting is `(release_date, app_id)` for game analytics and `app_id` for embeddings. Stage tables are exchanged to avoid duplicate inserts. The raw ClickHouse review table is not populated by this pipeline. Genre counts are multi-label counts; annual unique game counts are queried from `core.games`. The dashboard omits blank genre labels and displays a partial 2022 cohort, not the full Steam market.

## Final cleanup

Verify the dashboard and API after notebook 06. Only then open notebook 07 and inspect the cleanup preview. Confirm explicitly with `DELETE DATASETS`. The cleanup removes raw data, intermediate Parquet, checkpoints, training intermediates, source/model download caches and Spark scratch. It also truncates legacy raw review rows and removes staging tables. It checks predictions and search before and after cleanup.

Keep these serving assets:

- `models/artifacts/bundle.joblib` — trained models and calibrator.
- `models/artifacts/encoder/` — local text encoder and tokenizer.
- `models/artifacts/prediction_history.parquet` — compact history needed for point-in-time inference.
- ClickHouse `core.games` and `marts.embeddings` with analytics views.
- `docs/reports/` — actual source profiles, metrics and SHAP graphs.

Do not delete the serving assets manually. New research on full review text or new training requires re-reading sources. The dashboard patch does not touch any of these files or run cleanup.

## Limitations and future work

- Retrospective data; no archived pre-release feature snapshot. Review coverage is not fully verified, sources overlap, and survival bias is possible.
- Steam-only data. Models estimate the defined target, not revenue or causal effects. Out-of-period predictions may be poorly calibrated.
- Current historical test ends in 2022. Newer verified snapshots are needed for more recent evaluation.
- Exact cosine retrieval on CPU is simple and suitable for the current catalog. Reuse compatible embeddings, add index checkpoints, and benchmark retrieval as the catalog grows.
- Add prospective validation, monitoring, data provenance and authenticated public serving before a production deployment.
- The current UI patch was checked locally with fixture API responses; it still needs a live-server smoke test. Existing metrics and model files were not re-generated.

## Resume bullets (English)

- Built a Spark pipeline that scanned 129.8 million review rows from 3 data sources.
- Read 15 input files with a bounded-disk workflow and saved only useful data.
- Published 52,889 game-level records in ClickHouse.
- Built ML models and a semantic search dashboard with FastAPI.

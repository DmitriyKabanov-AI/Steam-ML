# Steam Launch Radar

## Problem
A publisher wants to estimate game success before launch. An analyst wants to find similar games. This project builds a data pipeline, three ML tasks, and a search API. It is a retrospective study, not a proven pre-launch forecast.

## Architecture
```mermaid
flowchart TD
 H[Hugging Face] --> I[Ingest]
 K[Kaggle] --> I
 I --> S[Spark profile and transform]
 S --> P[Parquet]
 P --> C[ClickHouse raw core marts]
 P --> M[Train and evaluate]
 M --> B[Model bundle]
 P --> E[Embedding index]
 E --> C
 C --> A[FastAPI]
 B --> A
 A --> D[HTML dashboard]
 O[Airflow] -. orchestrates .-> I
```

## Data and licenses
- [FronkonGames Steam Games](https://huggingface.co/datasets/FronkonGames/steam-games-dataset): MIT, auto-converted Parquet. The current viewer shows about 155k rows. `About the game` is the actual description column.
- [Steam Reviews](https://www.kaggle.com/datasets/kieranpoc/steam-reviews): review license and coverage must be verified on Kaggle before redistribution. No raw data is included.
- [Fallback reviews](https://www.kaggle.com/datasets/forgemaster/steam-reviews-dataset): optional, not automatically substituted.

## Run
Use Docker Compose v2 with BuildKit. The local `.env` is included in the project archive with a generated ClickHouse password and server resource settings. It is not tracked by Git. For a new installation from Git, copy `.env.example` to `.env` and set a strong password. Set `KAGGLE_USERNAME` and `KAGGLE_KEY`, or place the downloaded review files in `data/raw/reviews`. Set `SERVER_BIND_IP` to your server address only if remote access is needed. The default bind address is localhost.

Start the services and download the data:

```sh
docker compose up -d --build
docker compose ps
docker compose exec engine python -m scripts.ingest
docker compose exec engine python -m scripts.transform
```

The first transform run intentionally stops before labels if the review snapshot date is missing. Inspect `docs/reports/profile.json` and verify the actual review collection cutoff. Set `REVIEW_SNAPSHOT` in `.env`. Set `COMPLETE_REVIEW_COVERAGE=true` only if missing games really have zero reviews. Apply the new settings and run the pipeline:

```sh
docker compose up -d --force-recreate engine airflow api
docker compose exec engine python -m scripts.transform
docker compose exec engine python -m scripts.load_clickhouse
docker compose exec engine python -m scripts.train
docker compose exec engine python -m scripts.evaluate
docker compose exec engine python -m scripts.publish
docker compose exec engine ruff check --target-version py311 --select F,E9 .
```

The profile scans the full input even in sample mode. Allow disk space for archives, extracted CSV and Spark temporary files. Sample mode keeps all reviews for a deterministic 5% of games. The search index covers the selected catalog subset in sample mode.

The included `.env` starts in sample mode with server limits: 27 GB per compute container, 8 CPUs, 6 Spark cores, 18 GB Spark driver memory, 256 shuffle partitions and 4 ML threads. Spark runs locally, so the former executor memory budget is applied to the driver instead. Airflow runs the same pipeline inside its own container and needs the compute budget too. Do not run manual pipeline commands and Airflow jobs at the same time. The limits are per container, not reserved memory. On a 16 GB laptop use the smaller limits listed in `.env`.

For full mode, set `RADAR_MODE=full` in `.env`, recreate the engine, Airflow and API with the command above, then repeat ingestion and the complete pipeline. Alternatively, trigger DAG `steam_launch_radar` in Airflow after setting the review snapshot. Airflow UI: http://localhost:8080 (standalone credentials are in its logs). Dashboard: http://localhost:8000; API docs: http://localhost:8000/docs.

Stop the services with `docker compose down`. Do not remove the volumes unless you want to delete the stored database and Airflow state.

## ML and leakage
Hit default: at least 500 reviews and 80% positive in 90 days. The threshold is provisional until the training-only distribution is measured. Wilson lower bound is the rating target. Unreviewed games have no defined rating. Games within 12 months of review snapshot are removed. Demo and playtest exclusion uses title matching, not a verified app type. Release dates use the current metadata. Historical prices, genre tags and descriptions may have changed. The project does not claim strict historical metadata availability.

Train releases before 2022, validation 2022, test 2023 onward. Labels must mature before the next split starts; the run fails if the mature validation cohort is too small. History excludes same-day releases and labels that mature on or after prediction day. In sample mode history uses the sampled games only. Unmatched review games are excluded from supervised training unless coverage is explicitly confirmed. Review edits and partial coverage can bias labels. Genre classifier uses only description. Hit and rating models use allowed metadata and description length. Calibration uses logistic regression on raw validation scores. SHAP explains raw model outputs, not calibrated probabilities.

## Storage
ClickHouse uses MergeTree. Review order `(app_id, created, review_id)` supports time-window scans for a game. Core order `(release_date, app_id)` supports time filters. Embedding order `app_id` supports lookup; cosine distance is an exact scan. Views aggregate genre and developer data. Staging tables are replaced with EXCHANGE TABLES to avoid duplicates on reruns. Raw reviews in ClickHouse are cleaned, window-filtered records, not the full original dump; the original files remain on disk. No multi-table transaction is claimed.

## Results
See [metrics](docs/reports/metrics.md), [profile](docs/reports/profile.md), and [resume bullets](docs/reports/resume.md). No real run has been completed here.

| Task | Baseline | Model |
|---|---|---|
| Genre F1 | [уточнить: метрика] | [уточнить: метрика] |
| Hit PR-AUC | [уточнить: метрика] | [уточнить: метрика] |
| Rating MAE | [уточнить: метрика] | [уточнить: метрика] |

SHAP files are generated in `docs/reports/`. Example query (not a measured result): `/search?q=cozy%20farming%20game`. Find a title with `/lookup?q=...`, then use `/similar/{app_id}`.

## Limits and next steps
Only Steam games are covered. The data is a snapshot and has survival bias. A review may have been edited after its creation. Historical store snapshots and review collection manifests are needed for a strict production forecast. Improve full-mode storage by using partitioned Parquet, audit app type and source coverage, and add retrieval relevance judgments, monitoring and versioned artifact publication.

## Repository layout
`airflow/scripts` contains the DAG. `scripts` contains all executable pipeline and API modules. `utils` contains shared code and configuration. `db/init` contains SQL. `frontend/src` contains the web UI. `models/notebooks` is reserved for EDA. `docs/reports` contains reports. `spark` and `spark-state` are reserved for Spark settings and local state. One multi-stage Dockerfile builds runtime and Airflow images.

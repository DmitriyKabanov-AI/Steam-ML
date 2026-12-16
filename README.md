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

## Run with JupyterLab
Use Docker Compose v2 with BuildKit. For a new installation, copy `.env.example` to `.env`. Set the ClickHouse password, Jupyter token, and host ports. Do not commit `.env`. Keep the existing `.env` when applying the notebook update.

For an existing running installation, copy the update files into the project and run once:

```sh
docker compose up -d --no-build --force-recreate notebook api
```

For a new installation, run `docker compose up -d --build` instead.

Open JupyterLab at `http://10.11.10.204:18478/` (or your configured bind address and port). Use the token from `.env`. Open `models/notebooks/` and run the notebooks in order. All research steps run from notebook cells. No terminal commands are needed for downloading, transforming, training, evaluating, publishing or deleting datasets. The notebooks call the same reusable Python modules as Airflow.

| Notebook | Purpose |
|---|---|
| `00_download_data.ipynb` | Set sample or full mode; fetch real data. Enter Kaggle credentials in a hidden prompt if needed. |
| `01_data_profile_eda.ipynb` | Inspect schemas, rows, nulls and dates. |
| `02_spark_features_clickhouse.ipynb` | Enter the verified review cutoff; create labels and temporal features; load ClickHouse. |
| `03_genre_classification.ipynb` | Train TF-IDF and embedding-based genre models. |
| `04_hit_classification.ipynb` | Train and calibrate CatBoost hit classifier. |
| `05_rating_regression.ipynb` | Train CatBoost rating regressor and compare with genre baseline. |
| `06_evaluation_publish.ipynb` | Combine model artifacts; write measured reports; build the search index; check the API. |
| `07_cleanup_datasets.ipynb` | Preview disk usage; explicitly confirm local dataset deletion; check serving after cleanup. |

The notebook run status is saved in `spark-state/notebook-run.json`. A failed stage can be repeated. Repeating an earlier stage invalidates later stage status. Edit `utils/default.yaml` in JupyterLab before repeating the transform if thresholds need changes. Notebook mode and snapshot settings are saved in the run state, not in `.env`; a separate Airflow run still uses its own environment and config. Kaggle credentials entered in notebook prompts are passed only to the download process.

The profile scans the full input, even in sample mode. Allow disk space for the archive, extracted reviews, and Spark spill. Sample mode keeps all reviews for a deterministic 5% of games. The search index covers the selected subset in sample mode. Verify the review collection cutoff; do not infer it from the last review date. Keep `COMPLETE_REVIEW_COVERAGE=False` unless missing games are known to have no reviews.

The notebook container inherits the engine memory and CPU limits unless `JUPYTER_MEM_LIMIT` or `JUPYTER_CPUS` is set in `.env`. With the server settings, it has a 27 GB limit, 8 CPU limit and an 18 GB Spark driver. For a 16 GB laptop, use the smaller engine and Spark limits in `.env`. Each compute stage runs in a separate process to release Spark and ML memory on exit. Run only one notebook stage at a time; do not trigger the Airflow DAG while a notebook is running. Airflow remains available for batch automation.

The last notebook requires the text `DELETE DATASETS`. It removes local raw and processed datasets, notebook Spark scratch space and temporary training artifacts. It preserves `models/artifacts/bundle.joblib`, `prediction_history.parquet`, reports, the encoder cache and ClickHouse data. The dashboard can still serve predictions and search. Raw reviews stored in ClickHouse still use disk space. Download the datasets again to retrain after cleanup. Do not force-stop the kernel during a compute stage or cleanup.

Dashboard: `http://10.11.10.204:18476/`; API docs: `/docs`; Airflow: `http://10.11.10.204:18477/`. Ports follow `.env`. Stop with `docker compose down`; do not remove database volumes unless you want to delete their contents.

## ML and leakage
Hit default: at least 500 reviews and 80% positive in 90 days. The threshold is provisional until the training-only distribution is measured. Wilson lower bound is the rating target. Unreviewed games have no defined rating. Games within 12 months of review snapshot are removed. Demo and playtest exclusion uses title matching, not a verified app type. Release dates use the current metadata. Historical prices, genre tags and descriptions may have changed. The project does not claim strict historical metadata availability.

Train releases before 2022, validation 2022, test 2023 onward. Labels must mature before the next split starts; the run fails if the mature validation cohort is too small. History excludes same-day releases and labels that mature on or after prediction day. In sample mode history uses the sampled games only. Unmatched review games are excluded from supervised training unless coverage is explicitly confirmed. Review edits and partial coverage can bias labels. Genre classifier uses only description. Hit and rating models use allowed metadata and description length. Calibration uses logistic regression on raw validation scores. SHAP explains raw model outputs, not calibrated probabilities.

## Storage
ClickHouse uses MergeTree. Review order `(app_id, created, review_id)` supports time-window scans for a game. Core order `(release_date, app_id)` supports time filters. Embedding order `app_id` supports lookup; cosine distance is an exact scan. Views aggregate genre and developer data. Staging tables are replaced with EXCHANGE TABLES to avoid duplicates on reruns. Raw reviews in ClickHouse are cleaned, window-filtered records, not the full original dump; the original files remain on disk. No multi-table transaction is claimed.

## Results
See [metrics](docs/reports/metrics.md), [profile](docs/reports/profile.md), and [resume bullets](docs/reports/resume.md). No real training run has been completed in this development environment. The notebooks generate these reports after successful execution.

| Task | Baseline | Model |
|---|---|---|
| Genre F1 | [уточнить: метрика] | [уточнить: метрика] |
| Hit PR-AUC | [уточнить: метрика] | [уточнить: метрика] |
| Rating MAE | [уточнить: метрика] | [уточнить: метрика] |

SHAP files are generated in `docs/reports/`. Example query (not a measured result): `/search?q=cozy%20farming%20game`. Find a title with `/lookup?q=...`, then use `/similar/{app_id}`.

## Limits and next steps
Only Steam games are covered. The data is a snapshot and has survival bias. A review may have been edited after its creation. Historical store snapshots and review collection manifests are needed for a strict production forecast. Improve full-mode storage by using partitioned Parquet, audit app type and source coverage, and add retrieval relevance judgments, monitoring and versioned artifact publication.

## Repository layout
`airflow/scripts` contains the DAG. `scripts` contains all executable pipeline and API modules. `utils` contains shared code and configuration. `db/init` contains SQL. `frontend/src` contains the web UI. `models/notebooks` contains the complete interactive research workflow. `docs/reports` contains reports. `spark` and `spark-state` are reserved for Spark settings and local state. One multi-stage Dockerfile builds runtime and Airflow images.

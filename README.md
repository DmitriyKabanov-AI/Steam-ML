# Steam Launch Radar — bounded-disk research pipeline

Predict a game's early Steam outcome and find similar games from their descriptions. The project is a retrospective ML prototype for publishers. It uses Python 3.11, Spark 3.5.5, ClickHouse 24.8, CatBoost, scikit-learn, Sentence Transformers, FastAPI, JupyterLab and optional Airflow.

## Architecture

```mermaid
flowchart TD
  HF[Hugging Face games Parquet] --> G[Spark games profile]
  K[Kaggle full and auxiliary ZIP members] --> R[HTTP Range 16 MiB]
  R --> A[Arrow CSV batches 64 MiB]
  A --> P[Temporary full-column Parquet]
  P --> S[Spark full-column profile]
  G --> S
  S --> C[Atomic chunk checkpoint and label-window projection]
  S --> D[Delete full-column Parquet]
  C --> B[Spark hash bucket dedup and labels]
  B --> H[Point-in-time history and compact features]
  H --> M[Genre / hit / rating models]
  H --> CH[ClickHouse serving tables]
  M --> API[FastAPI and dashboard]
  CH --> API
  M --> E[Local encoder and embedding index]
  E --> CH
  API --> F[Verify before and after cleanup]
  F --> X[Delete research datasets and caches]
```

## Data and scope

- [FronkonGames Steam Games Dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset), MIT as listed by the source. Pin the real Parquet revision.
- [100M+ Steam Reviews](https://www.kaggle.com/datasets/kieranpoc/steam-reviews), MIT as reported by Kaggle in the user's run. Read every CSV member. Only `all_reviews/all_reviews.csv` is used for model labels.
- [Steam Reviews Dataset](https://www.kaggle.com/datasets/forgemaster/steam-reviews-dataset), auxiliary analysis only. Check its source license before redistribution. The data are not included in this repository.

The observed file list from the user's Kaggle query contains 40.22 GiB uncompressed in the primary archive and about 4.95 GiB in the auxiliary archive. These are source listing sizes, not new measured results. All CSV members are scanned. Sources can overlap; their summed row counts are not a unique review count. Actual schemas and missing values are reported in `docs/reports/profile.json`. Review text and all other original fields are temporarily present in a full-column Parquet chunk for Spark profiling. Full text is not retained for training. If a primary required field is missing, stop and show the actual schema. No synthetic data and no substitution.

## Storage design

- HTTP Range reads at most 16 MiB per network block. It requires HTTP 206 and validates the requested range and archive identity. IPv4 only for Kaggle requests. Bounded retries. A complete ZIP is never saved locally.
- Arrow reads 64 MiB CSV blocks. Four batches form one transient Parquet chunk (roughly 256 MiB uncompressed; exact size depends on record boundaries). Spark reads all its columns and rows, counts missing values and character lengths, and profiles recognized dates/votes. The full-column chunk is deleted after successful processing. Only necessary main-source rows from the first 365 days after a known release are retained as a typed, ZSTD Parquet projection; no review sampling during ingestion.
- Each chunk commits its statistics and projection together by directory rename. Checkpoints are pinned to source member CRC, size, schema, game revision and chunk policy. Full member reading verifies ZIP CRC. On interrupted member retry, decompression replays from the start; committed batches are skipped after checking their row counts. Completed members are reused. It is not random-access resume within a deflate stream.
- Hash buckets (32) hold each game in one partition family. Spark processes one bucket at a time for exact `(app_id, review_id)` dedup within the selected label window. Conflicting duplicate labels stop execution. Compact game-level counts are retained. The auxiliary sources are never merged into training labels.
- The disk guard checks before large steps and polls during notebook subprocesses. Default reserve: 5 GiB; it stops near the reserve. This is a conservative guard, **not an absolute filesystem quota**. Actual projection size, Spark spill, external processes and separate Docker volume filesystems affect capacity. If it stops, free disk and resume. Old raw files from previous versions are ignored and require user-approved deletion.
- `sample` selects 5% of eligible games by stable hash only after the complete review scan; `full` selects all eligible games. Notebook 00 defaults to `full` independently of `.env`.

## Run on the existing server

Keep the current `.env` (Kaggle, ClickHouse, Jupyter secrets and local ports). Do not commit it. The patch uses the existing runtime images and mount `.:/app`. After applying files, refresh notebook and API once:

```bash
cd /opt/Steam-ML
docker compose up -d --no-build --force-recreate notebook api
```

For a fresh deployment, copy `.env.example` to `.env`, set secrets, then `docker compose up -d --build`. Run only one research notebook/process at a time. Airflow is optional and must not run concurrently; its manual DAG uses the same stage lock and requires a verified cutoff in `.env`.

Open JupyterLab: `http://10.11.10.204:18478/lab/tree/models/notebooks`. Use Python 3 and Run All Cells on one notebook at a time.

| Notebook | Work |
|---|---|
| 00 | Complete source scan, temporary full-column Parquet, Spark per-chunk EDA, checkpoints |
| 01 | Actual schemas, missing data, sizes, dates, vote and year profiles for every CSV member |
| 02 | Explicit time policy, Spark bucket dedup, labels, history features, leakage checks, ClickHouse |
| 03 | Genre classification: TF-IDF and text embeddings |
| 04 | Hit classifier, validation calibration, SHAP |
| 05 | Wilson rating regression, genre baseline, SHAP |
| 06 | Actual metrics, local model bundle and encoder, semantic search, API checks |
| 07 | Preview and confirm cleanup, check serving before and after |

### Time policy (required before notebook 02)

Keep the 12-month maturity requirement. The default split remains train before 2022, validation 2022, test 2023 onward. A 2023 review cutoff makes that test impossible; choose an explicitly justified historical split (for example train before 2021, validation 2021, test 2022) or obtain a newer source. No automatic date or threshold changes. Enter a verified collection/analysis cutoff and evidence in notebook 02. An observed maximum review timestamp is not proof of complete coverage. With coverage false, games with no observed reviews in the window have unknown labels, not zero labels. Review labels can enter historical target features only after their window closes. The notebook verifies feature allowlist and actual sampled point-in-time history. Current metadata are not guaranteed to be pre-release snapshots.

## Serving and final cleanup

Dashboard: `http://10.11.10.204:18476/`. Swagger: `/docs`. Airflow: `http://10.11.10.204:18477/`.

The raw ClickHouse review table is not populated by this pipeline. `core.games` keeps compact game-level values for genre/developer marts; `marts.embeddings` is the searchable vector index. MergeTree ordering uses `(release_date,app_id)` for analytics and `app_id` for embeddings. Stage tables are exchanged to avoid duplicate inserts. The model bundle contains the classifier, calibrator, regressor and genre model. `models/artifacts/encoder` contains the local text encoder and tokenizer. `prediction_history.parquet` is a compact serving feature artifact, not raw reviews. It is necessary for the API to compute history for a new release. `docs/reports` keeps actual metrics, source profiles and SHAP graphs.

Notebook 07 previews and, only after explicit `DELETE DATASETS`, removes raw and processed data (including checkpoints), model training intermediates, source/model download cache and Spark scratch. It also truncates the legacy `raw.reviews` table and removes staging tables. It checks API predictions and search before and after cleanup. Keep ClickHouse serving tables and final weights/artifacts. The next research run must read the source again. Do not run cleanup while another workload is active.

## Measured results

No production data run was completed in the development environment. The actual metrics are generated by notebook 06 in `docs/reports/metrics.md`. No figures are invented. The current snapshot is retrospective, Steam-only, and subject to source coverage and survival bias. More recent verified review snapshots and archived pre-release metadata would improve the study.

"""Manual historical workflow; use the same guarded stages as Jupyter."""
from datetime import datetime, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator

STAGES = (
    "ingest",
    "profile",
    "transform",
    "load",
    "genres",
    "hit",
    "rating",
    "evaluate",
    "publish",
)

# Airflow cannot respond to the interactive prompts in notebook_workflow.
# Check the required environment before starting the expensive source scan.
PREFLIGHT = """set -eu
: "${KAGGLE_USERNAME:?Set KAGGLE_USERNAME in the Airflow environment}"
: "${KAGGLE_KEY:?Set KAGGLE_KEY in the Airflow environment}"
: "${REVIEW_SNAPSHOT:?Set a verified REVIEW_SNAPSHOT before starting the historical DAG}"
"""

with DAG(
    dag_id="steam_launch_radar",
    start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
) as dag:
    previous = None
    for name in STAGES:
        command = f"exec python -u -m scripts.notebook_workflow {name}"
        if name == "ingest":
            command = PREFLIGHT + command
        task = BashOperator(
            task_id=name,
            cwd="/app",
            append_env=True,
            env={"PYTHONUNBUFFERED": "1"},
            bash_command=command,
            retries=0,
            do_xcom_push=False,
        )
        if previous is not None:
            previous >> task
        previous = task

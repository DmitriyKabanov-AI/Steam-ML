"""Optional manual orchestration. Use the same guarded stages as Jupyter, never concurrently."""
from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG('steam_launch_radar',start_date=datetime(2024,1,1),schedule=None,catchup=False,max_active_runs=1) as dag:
    previous=None
    for name in ('ingest','profile','transform','load','genres','hit','rating','evaluate','publish'):
        task=BashOperator(task_id=name,bash_command=f'cd /app && python -m utils.notebook_workflow {name}',retries=0)
        if previous is not None: previous >> task
        previous=task

"""One active run; each task replaces its own output."""
from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator
with DAG('steam_launch_radar',start_date=datetime(2024,1,1),schedule=None,catchup=False,max_active_runs=1) as dag:
    previous=None
    for name,module in [('ingest','scripts.ingest'),('spark_transform','scripts.transform'),('load_clickhouse','scripts.load_clickhouse'),('train','scripts.train'),('evaluate','scripts.evaluate'),('publish','scripts.publish')]:
        task=BashOperator(task_id=name,bash_command=f'cd /app && python -m {module}',retries=0)
        if previous is not None: previous >> task
        previous=task

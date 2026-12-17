"""Collect fresh Steam data every two months; keep ML promotion manual."""
from datetime import timedelta
import pendulum
from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.timetables.trigger import CronTriggerTimetable

# UTC; first day of February, April, June, August, October and December.
SCHEDULE = '0 2 1 2,4,6,8,10,12 *'
with DAG(
    dag_id='steam_incremental_update',
    description='Bimonthly Steam collection with persistent checkpoints; no automatic publication',
    start_date=pendulum.datetime(2026,12,17,tz='UTC'),
    schedule=CronTriggerTimetable(SCHEDULE,timezone='UTC'),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    is_paused_upon_creation=True,
    tags=['steam','incremental','research'],
    params={
        'asof':Param('',type='string',pattern=r'^(|\d{4}-\d{2}-\d{2})$',description='Optional completed UTC day; blank uses the scheduled day minus one.'),
        'interval':Param(1.2,type='number',minimum=1,description='Minimum seconds between Steam requests.'),
        'full_rescan':Param(False,type='boolean',description='Explicit permission to query old history if the legacy baseline is missing.'),
        'force':Param(False,type='boolean',description='Bypass freshness threshold, not pending workspace or duplicate safeguards.'),
    },
    default_args={'retries':2,'retry_delay':timedelta(hours=2)},
) as dag:
    refresh=BashOperator(
        task_id='refresh_steam_data',
        cwd='/app',
        append_env=True,
        env={
            'STEAM_ASOF':'{{ params.asof }}',
            'STEAM_CUTOFF':'{{ (data_interval_end.in_timezone("UTC") - macros.timedelta(days=1)).strftime("%Y-%m-%d") }}',
            'STEAM_INTERVAL':'{{ params.interval }}',
            'STEAM_FULL':'{{ params.full_rescan }}',
            'STEAM_FORCE':'{{ params.force }}',
            'PYTHONUNBUFFERED':'1',
            'SPARK_LOCAL_DIRS':'/app/spark-state/airflow-tmp',
        },
        bash_command='''set -eu
set -- --scheduled-cutoff "$STEAM_CUTOFF" --interval "$STEAM_INTERVAL" --min-age-days 45
if [ -n "$STEAM_ASOF" ]; then set -- "$@" --asof "$STEAM_ASOF"; fi
case "$STEAM_FULL" in True|true) set -- "$@" --full-rescan;; esac
case "$STEAM_FORCE" in True|true) set -- "$@" --force;; esac
exec python -u -m scripts.run_steam_refresh "$@"
''',
        execution_timeout=timedelta(days=7),
        skip_on_exit_code=99,
        do_xcom_push=False,
    )

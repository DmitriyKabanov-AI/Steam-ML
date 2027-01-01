"""Parse both DAGs in the Airflow image. No task, download or publication is started."""

from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
import unittest

DAG_DIR = Path(__file__).resolve().parents[1] / "airflow/scripts"


@unittest.skipUnless(
    find_spec("airflow") and find_spec("airflow.models"), "Run in the Airflow image"
)
class SteamDags(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from airflow.models import DagBag

        cls.bag = DagBag(dag_folder=str(DAG_DIR), include_examples=False)

    def test_discovery(self):
        self.assertFalse(self.bag.import_errors, self.bag.import_errors)
        self.assertEqual(
            set(self.bag.dags), {"steam_launch_radar", "steam_incremental_update"}
        )
        self.assertEqual(len({dag.fileloc for dag in self.bag.dags.values()}), 1)
        for dag in self.bag.dags.values():
            self.assertFalse(dag.catchup)
            self.assertEqual((dag.max_active_runs, dag.max_active_tasks), (1, 1))

    def test_historical_pipeline_is_manual_and_sequential(self):
        dag = self.bag.dags["steam_launch_radar"]
        self.assertFalse(dag.timetable.can_be_scheduled)
        stages = (
            "ingest profile transform load genres hit rating evaluate publish".split()
        )
        self.assertEqual(set(dag.task_ids), set(stages))
        for index, name in enumerate(stages):
            task = dag.get_task(name)
            self.assertEqual(
                task.upstream_task_ids, {stages[index - 1]} if index else set()
            )
            self.assertTrue(
                task.bash_command.endswith(f"scripts.notebook_workflow {name}")
            )
        for key in ("KAGGLE_USERNAME", "KAGGLE_KEY", "REVIEW_SNAPSHOT"):
            self.assertIn(key, dag.get_task("ingest").bash_command)

    def test_scheduled_collection(self):
        import pendulum
        from airflow.timetables.base import TimeRestriction
        from airflow.timetables.trigger import CronTriggerTimetable

        dag = self.bag.dags["steam_incremental_update"]
        self.assertIsInstance(dag.timetable, CronTriggerTimetable)
        self.assertTrue(dag.is_paused_upon_creation)
        self.assertEqual(dag.task_ids, ["refresh_steam_data"])
        task = dag.get_task("refresh_steam_data")
        self.assertEqual((task.retries, task.retry_delay), (2, timedelta(hours=2)))
        self.assertEqual(task.execution_timeout, timedelta(days=7))
        self.assertIn(99, task.skip_on_exit_code)
        self.assertIn("scripts.run_steam_refresh", task.bash_command)
        self.assertIn("--min-age-days 45", task.bash_command)
        # Enumerate future ticks deterministically, independent of the test clock.
        restriction = TimeRestriction(
            earliest=dag.start_date, latest=None, catchup=True
        )
        previous = None
        for month in range(2, 13, 2):
            info = dag.timetable.next_dagrun_info(
                last_automated_data_interval=previous, restriction=restriction
            )
            previous = info.data_interval
            self.assertEqual(
                info.run_after, pendulum.datetime(2027, month, 1, 2, tz="UTC")
            )
        env = task.render_template(
            task.env,
            {
                "data_interval_end": pendulum.datetime(2027, 2, 1, 2, tz="UTC"),
                "params": dag.params,
                "macros": {"timedelta": timedelta},
            },
        )
        self.assertEqual(env["STEAM_CUTOFF"], "2027-01-31")
        self.assertEqual(env["STEAM_ASOF"], "")
        self.assertEqual(env["STEAM_INTERVAL"], "1.2")
        self.assertEqual(env["STEAM_FORCE"], "False")
        self.assertEqual(env["STEAM_FULL"], "False")
        self.assertEqual(env["SPARK_LOCAL_DIRS"], "/app/spark-state/airflow-tmp")
        self.assertEqual(env["SPARK_MASTER"], "local[2]")
        self.assertEqual(env["SPARK_SHUFFLE_PARTITIONS"], "32")
        self.assertIn("--driver-memory 2g", env["PYSPARK_SUBMIT_ARGS"])


if __name__ == "__main__":
    unittest.main()

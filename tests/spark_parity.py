"""Cross-check the original Spark implementation without writing to ClickHouse."""

import os
import numpy as np
import pandas as pd

from scripts.analytics import generate, is_demo, output, prepare, processed, put, settings, work
from scripts.common import spark_history, spark_session
from scripts.analytics_metrics import HISTORY

if __name__ == "__main__":
    if not is_demo():
        raise RuntimeError("Run in synthetic mode only")
    generate(work() / "raw", settings())
    prepare()
    os.environ.setdefault("SPARK_MASTER", "local[2]")
    os.environ.setdefault("SPARK_SHUFFLE_PARTITIONS", "4")
    os.environ["SPARK_LOCAL_DIRS"] = str((output() / "spark-tmp").resolve())
    spark = spark_session("Steam-history-parity")
    try:
        assert spark.conf.get("spark.sql.session.timeZone") == "UTC"
        assert spark.conf.get("spark.sql.shuffle.partitions") == os.environ["SPARK_SHUFFLE_PARTITIONS"]
        conf = spark.sparkContext.getConf()
        assert conf.get("spark.ui.showConsoleProgress") == "false"
        assert conf.get("spark.local.dir") == os.environ["SPARK_LOCAL_DIRS"]
        cols = [
            "app_id",
            "release_date",
            "label_available",
            "developers",
            "publishers",
            "genres",
            "rating",
            "hit",
        ]
        src = pd.read_parquet(processed() / "history_games", columns=cols)
        for k in ("release_date", "label_available"):
            src[k] = src[k].dt.date
        actual = (
            spark_history(spark.createDataFrame(src))
            .select("app_id", *HISTORY)
            .toPandas()
            .set_index("app_id")
            .sort_index()
        )
        expected = pd.read_parquet(processed() / "features").set_index("app_id").sort_index()[HISTORY]
        np.testing.assert_array_equal(actual.index, expected.index)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6, equal_nan=True)
        result = {
            "spark": spark.version, "parallelism": spark.sparkContext.defaultParallelism,
            "rows": len(actual),
            "features": len(HISTORY),
            "max_absolute_error": float(np.nanmax(abs(actual - expected))),
        }
        put(output() / "checks/spark.json", result)
        print(result)
    finally:
        spark.stop()

"""Cross-check the original Spark implementation without writing to ClickHouse."""

import os
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

from scripts.analytics import generate, is_demo, output, prepare, processed, put, settings, work
from scripts.common import spark_history
from scripts.analytics_metrics import HISTORY

if __name__ == "__main__":
    if not is_demo():
        raise RuntimeError("Run in synthetic mode only")
    generate(work() / "raw", settings())
    prepare()
    spark = (
        SparkSession.builder.master(os.getenv("SPARK_MASTER", "local[2]"))
        .appName("Steam-history-parity")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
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

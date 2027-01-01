"""Steam Launch Radar — common. Consolidated from: common(1), streaming(1), history(1)."""
from __future__ import annotations

import os
from pathlib import Path
import yaml
import json
import shutil
import tempfile

# --- common ---

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
CORE = ROOT / 'data/processed'
ART = ROOT / 'models/artifacts'
REPORT = ROOT / 'docs/reports'

DEFAULT_CONFIG = {
    "mode": "sample",
    "seed": 42,
    "sample_percent": 5,
    "train_end": "2022-01-01",
    "valid_end": "2023-01-01",
    "review_snapshot": "",
    "complete_review_coverage": False,
    "horizon_days": 90,
    "hit_min_reviews": 500,
    "hit_min_positive": 0.8,
    "min_rating_reviews": 1,
    "review_dataset": "kieranpoc/steam-reviews",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "hf_revision": "",
}


def config() -> dict:
    from datetime import date
    from math import isfinite

    # Keep support for explicitly supplied external profiles. A checkout needs no YAML.
    if profile := os.getenv("RADAR_CONFIG"):
        path = ROOT / profile
        with path.open(encoding="utf-8") as handle:
            c = yaml.safe_load(handle)
        if not isinstance(c, dict):
            raise ValueError(f"Expected YAML mapping: {path}")
    else:
        c = DEFAULT_CONFIG.copy()
    env = {
        "mode": ("RADAR_MODE", str), "seed": ("SEED", int),
        "sample_percent": ("SAMPLE_PERCENT", int),
        "train_end": ("RADAR_TRAIN_END", str), "valid_end": ("RADAR_VALID_END", str),
        "review_snapshot": ("REVIEW_SNAPSHOT", str),
        "horizon_days": ("HORIZON_DAYS", int), "hit_min_reviews": ("HIT_MIN_REVIEWS", int),
        "hit_min_positive": ("HIT_MIN_POSITIVE", float),
        "min_rating_reviews": ("MIN_RATING_REVIEWS", int),
        "embedding_model": ("EMBEDDING_MODEL", str), "hf_revision": ("HF_REVISION", str),
        "review_dataset": ("REVIEW_DATASET", str),
    }
    for key, (var, cast) in env.items():
        value = os.getenv(var)
        if value not in (None, ""):
            c[key] = cast(value)
        elif key in c and c[key] is not None:
            c[key] = cast(c[key])
        elif key not in ("review_snapshot", "hf_revision"):
            raise ValueError(f"Missing config key: {key}")
    value = os.getenv("COMPLETE_REVIEW_COVERAGE", str(c.get("complete_review_coverage", False)))
    if value.lower() not in ("true", "false"):
        raise ValueError("COMPLETE_REVIEW_COVERAGE must be true or false")
    c["complete_review_coverage"] = value.lower() == "true"
    if c["mode"] not in ("sample", "full"):
        raise ValueError("RADAR_MODE must be sample or full")
    if not 1 <= c["sample_percent"] <= 100 or not 1 <= c["horizon_days"] <= 365:
        raise ValueError("Invalid sample percentage or horizon")
    if c["hit_min_reviews"] < 1 or c["min_rating_reviews"] < 1 or not isfinite(c["hit_min_positive"]) or not 0 <= c["hit_min_positive"] <= 1:
        raise ValueError("Invalid review thresholds")
    if c["seed"] < 0:
        raise ValueError("SEED must be nonnegative")
    if date.fromisoformat(c["train_end"]) >= date.fromisoformat(c["valid_end"]):
        raise ValueError("Invalid chronological split")
    if c.get("review_snapshot"):
        c["review_snapshot"] = date.fromisoformat(c["review_snapshot"]).isoformat()
    else:
        c["review_snapshot"] = ""
    return c

def client():
    import clickhouse_connect
    return clickhouse_connect.get_client(host=os.getenv('CH_HOST','localhost'), username=os.getenv('CH_USER','radar'), password=os.environ['CH_PASSWORD'])

# --- streaming ---

GIB = 1024**3
MIB = 1024**2
STREAM = CORE / 'stream'
MANIFEST = STREAM / 'manifest.json'
PRIMARY = 'kieranpoc/steam-reviews'
FALLBACK = 'forgemaster/steam-reviews-dataset'
PRIMARY_MEMBER = 'all_reviews/all_reviews.csv'
RESERVE = int(float(os.getenv('RADAR_DISK_RESERVE_GIB', '5')) * GIB)
BUCKETS = 32
ALIASES = {'app_id': ('appid','app_id','steam_appid','app id'),
           'review_id': ('recommendationid','recommendation_id','review_id'),
           'created': ('timestamp_created','unix_timestamp_created','review_date','date','created_at'),
           'positive': ('voted_up','recommended','recommendation','is_positive')}
MAPPING = {'AppID':'app_id','Name':'name','Release date':'release_date','About the game':'description',
           'Genres':'genres','Categories':'categories','Developers':'developers','Publishers':'publishers',
           'Initial price':'price','Required age':'required_age','Supported languages':'languages',
           'Windows':'windows','Mac':'mac','Linux':'linux','Positive':'snapshot_positive','Negative':'snapshot_negative'}


def guard(extra=0):
    if RESERVE < 5*GIB:
        raise ValueError('Disk reserve must be at least 5 GiB.')
    free = shutil.disk_usage(ROOT).free
    if free < RESERVE + extra:
        raise RuntimeError(f'Disk guard: {free/GIB:.2f} GiB free; require {(RESERVE+extra)/GIB:.2f} GiB. Committed chunks retained.')
    return free


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            tmp = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def spark_session(name):
    from pyspark.sql import SparkSession
    scratch = os.getenv("SPARK_LOCAL_DIRS") or str(ROOT / "spark-state/notebook-tmp")
    for directory in scratch.split(","):
        Path(directory).mkdir(parents=True, exist_ok=True)
    session = (SparkSession.builder.master(os.getenv('SPARK_MASTER','local[4]')).appName(name)
            .config('spark.local.dir',scratch).config('spark.sql.session.timeZone','UTC')
            .config('spark.sql.ansi.enabled','false').config('spark.sql.legacy.timeParserPolicy','CORRECTED')
            .config('spark.sql.shuffle.partitions',os.getenv('SPARK_SHUFFLE_PARTITIONS','32'))
            .config('spark.ui.showConsoleProgress','false').getOrCreate())
    from scripts.telemetry import spark_session as record_spark
    record_spark(session)
    return session


def q(name):
    from pyspark.sql import functions as F
    return F.col('`'+name.replace('`','``')+'`')


def resolve(columns, aliases):
    lookup = {str(c).lower():c for c in columns}
    return next((lookup[a.lower()] for a in aliases if a.lower() in lookup),None)


def games_normalized(g):
    from pyspark.sql import functions as F
    missing=[k for k in MAPPING if resolve(g.columns,[k]) is None]
    if missing:
        raise ValueError(f'Missing games fields {missing}; actual schema: {g.columns}')
    result=g.select(*[q(resolve(g.columns,[k])).alias(v) for k,v in MAPPING.items()])
    # Dataset dates are English text; also accept actual ISO dates.
    result=result.withColumn('release_date', F.coalesce(F.to_date('release_date','MMM d, yyyy'), F.to_date('release_date','yyyy-MM-dd')))
    result=result.withColumn('app_id',F.col('app_id').cast('long'))
    for key in ('genres','categories','developers','publishers','languages'):
        dtype=result.schema[key].dataType.typeName()
        if dtype=='array': result=result.withColumn(key,F.concat_ws(',',F.col(key)))
        else: result=result.withColumn(key,F.col(key).cast('string'))
    return result


def review_normalized(df, mapping):
    from pyspark.sql import functions as F
    def get(key):
        return q(mapping[key]).cast('string') if mapping[key] else F.lit(None).cast('string')
    def clean(key):
        return F.regexp_replace(F.trim(get(key)),r'^([0-9]+)\.0+$','$1')
    raw=clean('created'); v=F.lower(F.trim(get('positive')))
    # Only recognize documented/observed formats, otherwise null and count.
    ts=F.when(raw.rlike(r'^\d{10}$'),F.to_timestamp(F.from_unixtime(raw.cast('long')))).when(raw.rlike(r'^\d{13}$'),F.to_timestamp(F.from_unixtime((raw.cast('long')/1000).cast('long')))).otherwise(F.to_timestamp(raw))
    return df.select(clean('app_id').cast('long').alias('app_id'),clean('review_id').alias('review_id'),ts.alias('created'),F.when(v.isin('true','1','yes','recommended'),F.lit(1)).when(v.isin('false','0','no','not recommended'),F.lit(0)).cast('byte').alias('positive'))

# --- history ---

GROUPS=('developers','publishers','genres')

def spark_history(g):
    from pyspark.sql import functions as F, Window
    result=g
    for key in GROUPS:
        entities=g.select('app_id','release_date','label_available','rating','hit',F.explode(F.array_distinct(F.transform(F.split(F.coalesce(F.col(key),F.lit('')),','),lambda x:F.lower(F.trim(x))))).alias('entity')).filter(F.col('entity')!='')
        day=lambda col:F.datediff(col,F.lit('1970-01-01'))
        releases=entities.select('app_id','entity',day('release_date').alias('day'),F.lit(1).alias('release_event'),F.lit(None).cast('double').alias('r'),F.lit(None).cast('double').alias('h'))
        labels=entities.select('app_id','entity',day('label_available').alias('day'),F.lit(0).alias('release_event'),F.col('rating').alias('r'),F.col('hit').cast('double').alias('h'))
        timeline=releases.unionByName(labels)
        w=Window.partitionBy('entity').orderBy('day').rangeBetween(Window.unboundedPreceding,-1)
        recent=Window.partitionBy('entity').orderBy('day').rangeBetween(-365,-1)
        a=timeline.withColumn('past',F.coalesce(F.sum('release_event').over(w),F.lit(0))).withColumn('mean_rating',F.avg('r').over(w)).withColumn('hit_rate',F.avg('h').over(w)).withColumn('days_since',F.col('day')-F.max(F.when(F.col('release_event')==1,F.col('day'))).over(w)).withColumn('recent',F.coalesce(F.sum('release_event').over(recent),F.lit(0))).filter('release_event=1')
        agg=a.groupBy('app_id').agg(*[F.avg(x).alias(f'{key}_{x}') for x in ['past','mean_rating','hit_rate','days_since','recent']])
        result=result.join(agg,'app_id','left')
    return result

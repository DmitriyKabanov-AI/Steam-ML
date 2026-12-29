"""Shared storage guards, source schema normalization and Spark setup."""
from __future__ import annotations
import json
import os
import shutil
from pathlib import Path
from utils.common import ROOT, CORE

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
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    tmp.replace(path)


def spark_session(name):
    from pyspark.sql import SparkSession
    scratch = ROOT/'spark-state/notebook-tmp'
    scratch.mkdir(parents=True, exist_ok=True)
    session = (SparkSession.builder.master(os.getenv('SPARK_MASTER','local[4]')).appName(name)
            .config('spark.local.dir',str(scratch)).config('spark.sql.session.timeZone','UTC')
            .config('spark.sql.ansi.enabled','false').config('spark.sql.legacy.timeParserPolicy','CORRECTED')
            .config('spark.sql.shuffle.partitions',os.getenv('SPARK_SHUFFLE_PARTITIONS','32'))
            .config('spark.ui.showConsoleProgress','false').getOrCreate())
    from utils.telemetry import spark_session as record_spark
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

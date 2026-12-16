"""Profile real inputs and construct review-window labels in Spark."""
import json
import os
from datetime import date
from pyspark.sql import SparkSession, functions as F
from utils.common import RAW, CORE, REPORT, config

ALIASES = {'app_id': ['appid','app_id','steam_appid'], 'review_id':['recommendationid','recommendation_id','review_id'], 'created':['timestamp_created','unix_timestamp_created'], 'positive':['voted_up','recommended']}

def resolve(columns, candidates):
    lookup = {x.lower(): x for x in columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    raise ValueError(f'Missing {candidates}; actual schema: {columns}')

def profile(df):
    values = df.agg(F.count('*').alias('rows'), *[F.count(F.when(F.col(x).isNull(),1)).alias(x) for x in df.columns]).first().asDict()
    return {'rows':values.pop('rows'),'null_counts':values,'schema':df.schema.jsonValue()}

def main(profile_only=False, skip_profile=False):
    c=config()
    s=(SparkSession.builder.master(os.getenv('SPARK_MASTER','local[4]')).appName('steam-radar').config('spark.sql.session.timeZone','UTC').config('spark.sql.shuffle.partitions',os.getenv('SPARK_SHUFFLE_PARTITIONS','32')).getOrCreate())
    try:
        manifest=json.loads((RAW/'manifest.json').read_text())
        g=s.read.parquet(*[str(RAW/'games'/manifest['games_revision']/p) for p in manifest['games_files']])
        files=[str(p) for p in (RAW/'reviews').rglob('*') if p.name.endswith(('.csv','.csv.gz','.parquet'))]
        if not files: raise RuntimeError('No review files')
        if all(p.endswith('.parquet') for p in files): r=s.read.parquet(*files)
        elif all(p.endswith(('.csv','.csv.gz')) for p in files): r=s.read.option('header',True).option('multiLine',True).option('escape','"').csv(files)
        else: raise ValueError('Mixed review formats: select one source')
        REPORT.mkdir(exist_ok=True, parents=True)
        profile_path = REPORT / 'profile.json'
        if skip_profile:
            if not profile_path.is_file():
                raise FileNotFoundError('Run the profile notebook first')
            report = json.loads(profile_path.read_text())
        else:
            report={'games':profile(g),'reviews':profile(r)}
            profile_path.write_text(json.dumps(report,indent=2,default=str))
        mapping={'AppID':'app_id','Name':'name','Release date':'release_date','About the game':'description','Genres':'genres','Categories':'categories','Developers':'developers','Publishers':'publishers','Initial price':'price','Required age':'required_age','Supported languages':'languages','Windows':'windows','Mac':'mac','Linux':'linux','Positive':'snapshot_positive','Negative':'snapshot_negative'}
        g=g.select(*[F.col(resolve(g.columns,[k])).alias(v) for k,v in mapping.items()]).withColumn('release_date',F.to_date(F.col('release_date'),'MMM d, yyyy')).withColumn('app_id',F.col('app_id').cast('long'))
        if not skip_profile:
            report['games_dates']=g.agg(F.min('release_date').alias('min'),F.max('release_date').alias('max'),F.avg(F.when((F.col('snapshot_positive')+F.col('snapshot_negative'))==0,1.0).when((F.col('snapshot_positive')+F.col('snapshot_negative'))>0,0.0)).alias('zero_review_share')).first().asDict()
        r=r.select(*[F.col(resolve(r.columns,v)).alias(k) for k,v in ALIASES.items()]).withColumn('app_id',F.col('app_id').cast('long')).withColumn('created',F.to_timestamp(F.from_unixtime(F.col('created').cast('long')))).withColumn('positive',F.lower(F.col('positive').cast('string')))
        if not skip_profile:
            report['review_dates']=r.agg(F.min('created').alias('min'),F.max('created').alias('max')).first().asDict()
            profile_path.write_text(json.dumps(report,indent=2,default=str))
        if profile_only:
            return
        if not c['review_snapshot']: raise ValueError('Set verified REVIEW_SNAPSHOT after inspecting docs/reports/profile.json')
        date.fromisoformat(c['review_snapshot'])
        if not 1 <= c['horizon_days'] <= 365: raise ValueError('horizon_days must be 1..365')
        g=g.filter(F.col('release_date')<=F.add_months(F.lit(c['review_snapshot']).cast('date'),-12)).filter(F.length(F.trim('description'))>0).filter(~F.lower('name').rlike(r'\b(demo|playtest)\b')).dropDuplicates(['app_id'])
        g.write.mode('overwrite').parquet(str(CORE/'catalog'))
        if c['mode']=='sample': g=g.filter(F.pmod(F.xxhash64('app_id'),F.lit(100))<c['sample_percent'])
        elif c['mode']!='full': raise ValueError('Invalid mode')
        r=r.join(g.select('app_id','release_date'),'app_id').filter(F.col('review_id').isNotNull() & F.col('created').isNotNull() & F.col('positive').isin('true','false','1','0')).dropDuplicates(['app_id','review_id'])
        r=r.filter((F.col('created')>=F.col('release_date')) & (F.col('created')<F.date_add('release_date',c['horizon_days'])) & (F.col('created')<F.date_add(F.lit(c['review_snapshot']).cast('date'),1)))
        r.write.mode('overwrite').parquet(str(CORE/'reviews'))
        labels=r.groupBy('app_id').agg(F.count('*').alias('n_reviews'),F.sum(F.col('positive').isin('true','1').cast('int')).alias('n_positive'))
        g=g.join(labels,'app_id','left')
        if c['complete_review_coverage']: g=g.fillna(0,['n_reviews','n_positive'])
        else: g=g.filter(F.col('n_reviews').isNotNull())
        p=F.col('n_positive')/F.greatest(F.col('n_reviews'),F.lit(1)); n=F.greatest(F.col('n_reviews'),F.lit(1)); z=1.96
        g=g.withColumn('hit',((F.col('n_reviews')>=c['hit_min_reviews']) & (p>=c['hit_min_positive'])).cast('int')).withColumn('rating',F.when(F.col('n_reviews')>=c['min_rating_reviews'],(p+z*z/(2*n)-z*F.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n))).withColumn('label_available',F.date_add('release_date',c['horizon_days']))
        g.write.mode('overwrite').parquet(str(CORE/'games'))
        from utils.history import spark_history
        spark_history(g).write.mode('overwrite').parquet(str(CORE/'features'))
    finally: s.stop()
if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--profile-only', action='store_true')
    group.add_argument('--skip-profile', action='store_true')
    args = parser.parse_args()
    main(profile_only=args.profile_only, skip_profile=args.skip_profile)

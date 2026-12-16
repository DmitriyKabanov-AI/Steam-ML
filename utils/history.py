"""Event-time history: labels enter the timeline only after their window closes."""
from pyspark.sql import functions as F, Window

GROUPS=('developers','publishers','genres')

def spark_history(g):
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

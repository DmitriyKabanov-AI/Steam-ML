"""Steam Launch Radar — transform. Consolidated from: transform(1)."""
from __future__ import annotations

import json
from datetime import date
from scripts.common import RAW, CORE, REPORT, config, BUCKETS, GIB, MIB, MANIFEST, STREAM, atomic_json, games_normalized, guard, spark_session, spark_history
from scripts import telemetry

# --- transform ---

def verify_checkpoints():
    """Count the source rows covered by verified completed checkpoints."""
    if not MANIFEST.exists():
        raise RuntimeError("Complete the streaming scan in notebook 00 first.")
    manifest = json.loads(MANIFEST.read_text())
    if not manifest["complete"] or not manifest["members"]:
        raise RuntimeError("Incomplete stream")
    total = 0
    for member in manifest["members"]:
        completed = json.loads((STREAM / "members" / member["key"] / "complete.json").read_text())
        if any(completed[k] != member[k] for k in ("chunks", "rows", "identity")):
            raise RuntimeError(f"Inconsistent source checkpoint: {member['key']}")
        total += int(completed["rows"])
    telemetry.rows(total, "строк CSV по контрольным точкам, с пересечениями")
    return total


def main(profile_only=False, skip_profile=False):
    if profile_only:
        with telemetry.measure("profile", "Проверка контрольных точек", "storage"):
            total = verify_checkpoints()
            print(f"Verified source checkpoints: {total:,} CSV rows (including overlaps).")
            return
    with telemetry.measure('features','Дедупликация, метки и временные признаки','spark'):
        return _main()


def _main():
    from pyspark.sql import functions as F, types as T
    if not MANIFEST.exists(): raise RuntimeError('Complete the streaming scan in notebook 00 first.')
    m=json.loads(MANIFEST.read_text()); report=json.loads((REPORT/'profile.json').read_text())
    if not m['complete']: raise RuntimeError('Incomplete stream')
    c=config()
    if not c['review_snapshot']: raise ValueError('Verify the collection cutoff in notebook 02.')
    cutoff=date.fromisoformat(c['review_snapshot']); a=date.fromisoformat(c['train_end']); b=date.fromisoformat(c['valid_end'])
    if a>=b: raise ValueError('train_end must be before valid_end')
    if not 1<=int(c['horizon_days'])<=365: raise ValueError('horizon_days must be 1..365')
    s=spark_session('Steam exact temporal labels'); g=None
    try:
        guard(512*MIB)
        raw=s.read.parquet(*[str(RAW/'games'/m['games_revision']/p) for p in m['games_files']]); g=games_normalized(raw)
        # Fixed 12-month maturity and real game filters. No future metadata fields in model matrix.
        g=g.filter(F.col('release_date')<=F.add_months(F.lit(cutoff.isoformat()).cast('date'),-12)).filter(F.col('app_id')>0).filter(F.length(F.trim('description'))>0).filter(F.col('name').isNotNull() & ~F.lower('name').rlike(r'\b(demo|playtest)\b'))
        # Do not silently pick between inconsistent rows for one game.
        g=g.dropDuplicates()
        if g.groupBy('app_id').count().filter('count > 1').limit(1).count(): raise ValueError('Non-identical duplicate metadata rows for an app_id.')
        g=g.drop('snapshot_positive','snapshot_negative')
        if c['mode']=='sample': g=g.filter(F.pmod(F.xxhash64('app_id'),F.lit(100))<c['sample_percent'])
        elif c['mode']!='full': raise ValueError('Invalid mode')
        g=g.persist(); n_games=g.count()
        cohorts=g.agg(F.sum(F.when(F.col('release_date')<F.lit(a.isoformat()),1).otherwise(0)).alias('train'),F.sum(F.when((F.col('release_date')>=F.lit(a.isoformat()))&(F.col('release_date')<F.lit(b.isoformat())),1).otherwise(0)).alias('valid'),F.sum(F.when(F.col('release_date')>=F.lit(b.isoformat()),1).otherwise(0)).alias('test')).first().asDict()
        print(f'Eligible catalog: {n_games:,}; release cohorts before label filtering: {cohorts}',flush=True)
        if not all(cohorts.values()): raise ValueError('Empty time split with 12-month maturity. Verify source date and explicitly choose supported historical split boundaries in notebook 02. No automatic changes.')
        g.write.mode('overwrite').parquet(str(CORE/'catalog'))
        base=STREAM/'members'/m['main_key']; completion=json.loads((base/'complete.json').read_text())
        chunks=[base/f'chunk-{i:06d}' for i in range(completion['chunks'])]
        if any(not (p/'projected'/'_SUCCESS').exists() for p in chunks): raise RuntimeError('Missing projected checkpoint')
        total=sum(json.loads((p/'stats.json').read_text())['projected_rows'] for p in chunks)
        if total!=completion['projected_rows']: raise RuntimeError('Projection checkpoint count mismatch')
        # Exact dedup per app hash bucket. Only small game-level counts are collected.
        # No all-review Spark shuffle, no giant uncompressed CSV and no raw ClickHouse inserts.
        rows=[]; projected_seen=0; invalid_duplicates=0; duplicates=0; per_bucket=[]
        rel=g.select('app_id','release_date')
        for bucket in range(BUCKETS):
            guard(256*MIB)
            paths=[str(p) for chunk in chunks for p in (chunk/'projected'/f'bucket={bucket}').glob('*.parquet')]
            if not paths: continue
            df=s.read.parquet(*paths)
            # Count physical projection rows using footer metadata, no extra data scan.
            import pyarrow.parquet as pq
            projected_seen+=sum(pq.ParquetFile(p).metadata.num_rows for p in paths)
            df=df.join(F.broadcast(rel),'app_id').filter((F.col('created')>=F.col('release_date')) & (F.col('created')<F.date_add('release_date',c['horizon_days'])) & (F.col('created')<F.date_add(F.lit(cutoff.isoformat()).cast('date'),1)))
            dedup=df.groupBy('app_id','review_id').agg(F.count('*').alias('copies'),F.min('created').alias('first_created'),F.max('created').alias('last_created'),F.min('positive').alias('first_vote'),F.max('positive').alias('last_vote'))
            conflict=(F.col('first_created')!=F.col('last_created')) | (F.col('first_vote')!=F.col('last_vote'))
            # Conflicting duplicates are reported and stop publication rather than selecting a label arbitrarily.
            agg=dedup.groupBy('app_id').agg(F.count('*').alias('n_reviews'),F.sum(F.col('first_vote').cast('long')).alias('n_positive'),F.sum(F.col('copies')-1).alias('duplicates'),F.sum(conflict.cast('long')).alias('conflicts')).collect()
            for r in agg:
                rows.append((r.app_id,r.n_reviews,r.n_positive)); duplicates+=r.duplicates; invalid_duplicates+=r.conflicts
            per_bucket.append({'bucket':bucket,'games':len(agg),'unique_reviews':sum(r.n_reviews for r in agg),'duplicate_rows':sum(r.duplicates for r in agg),'conflicting_ids':sum(r.conflicts for r in agg)})
            print(f'Bucket {bucket+1}/{BUCKETS}: {len(agg):,} games; {sum(r.n_reviews for r in agg):,} distinct review keys; free {guard()/GIB:.2f} GiB',flush=True)
        if projected_seen!=total: raise RuntimeError(f'Projection row mismatch: {projected_seen} vs {total}')
        atomic_json(REPORT/'review_dedup.json',{'projected_rows':total,'label_window_duplicate_rows':duplicates,'conflicting_ids':invalid_duplicates,'buckets':per_bucket,'scope':'Exact app_id + review_id dedup within selected label window and eligible cohort.'})
        if invalid_duplicates: raise ValueError('Conflicting duplicate review IDs found in the label window; inspect review_dedup.json.')
        schema=T.StructType([T.StructField(k,T.LongType(),False) for k in ('app_id','n_reviews','n_positive')])
        labels=s.createDataFrame(rows,schema)
        g2=g.join(labels,'app_id','left')
        if c['complete_review_coverage']: g2=g2.fillna(0,['n_reviews','n_positive'])
        p=F.col('n_positive')/F.greatest(F.col('n_reviews'),F.lit(1)); n=F.greatest(F.col('n_reviews'),F.lit(1)); z=1.96
        g2=g2.withColumn('hit',F.when(F.col('n_reviews').isNotNull(),((F.col('n_reviews')>=c['hit_min_reviews'])&(p>=c['hit_min_positive'])).cast('int'))).withColumn('rating',F.when(F.col('n_reviews')>=c['min_rating_reviews'],(p+z*z/(2*n)-z*F.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n))).withColumn('label_available',F.date_add('release_date',c['horizon_days']))
        g2.write.mode('overwrite').parquet(str(CORE/'history_games'))
        labeled=g2.filter(F.col('hit').isNotNull())
        labeled.write.mode('overwrite').parquet(str(CORE/'games'))
        # Release history includes unlabeled games, target history ignores unknown labels.
        hist=spark_history(g2).filter(F.col('hit').isNotNull())
        guard(256*MIB); hist.write.mode('overwrite').parquet(str(CORE/'features'))
        summary=s.read.parquet(str(CORE/'features')).agg(F.count('*').alias('labeled_games'),F.sum('n_reviews').alias('label_reviews'),F.avg('hit').alias('hit_share'),F.sum(F.col('rating').isNotNull().cast('int')).alias('rating_labels')).first().asDict()
        telemetry.rows(summary['labeled_games'],'игр с метками')
        telemetry.data_counts(report.get('games',{}).get('rows'),summary['labeled_games'],'Строки исходного каталога → игры с метками; после фильтров зрелости и покрытия')
        report['label_summary']={**summary,'catalog_games':n_games,'unknown_label_games':n_games-summary['labeled_games'],'review_snapshot':cutoff.isoformat(),'complete_review_coverage':c['complete_review_coverage'],'horizon_days':c['horizon_days'],'mode':c['mode']}
        atomic_json(REPORT/'profile.json',report)
        atomic_json(REPORT/'review_policy.json', {
            'cutoff': cutoff.isoformat(), 'complete_coverage': c['complete_review_coverage'],
            'train_end': c['train_end'], 'valid_end': c['valid_end'],
            'evidence': __import__('os').getenv('RADAR_CUTOFF_EVIDENCE', 'operator-provided cutoff'),
            'maturity_months': 12})
        print(f'Label summary: {report["label_summary"]}',flush=True)
    finally:
        if g is not None: g.unpersist()
        s.stop()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); group=p.add_mutually_exclusive_group(); group.add_argument('--profile-only',action='store_true'); group.add_argument('--skip-profile',action='store_true'); args=p.parse_args(); main(args.profile_only,args.skip_profile)

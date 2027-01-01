"""Steam Launch Radar — sync_steam_reviews. Consolidated from: sync_steam_reviews(1)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import time
import math
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from scripts.common import ROOT, CORE, RAW, ART, REPORT, client, config, guard, MIB, GIB, atomic_json
from scripts import telemetry
from scripts.notebook_workflow import _lock, serving_check
from scripts.steam_client import SteamReviews, SteamUnavailable, SteamEmptyResponse, SteamDataMismatch, timestamp, BASELINE, retain_baseline, save_counts, reuse_counts, record_complete

# --- sync_steam_reviews ---

BASE = ROOT/'data/steam_update'
LEGACY_CUTOFF = '2023-11-03'
LEGACY_LAST_RELEASE = '2022-11-03'
HORIZON = 90
REPORT_FILES = ('metrics.json','metrics.md','shap_hit.png','shap_rating.png','profile.json','steam_update.json','review_policy.json')
ART_FILES = ('bundle.joblib','prediction_history.parquet','encoder')
TABLES = [('core.games','core.games_steam_next'),('marts.embeddings','marts.embeddings_steam_next')]


def now(): return datetime.now(timezone.utc).isoformat()


def paths(asof):
    day = date.fromisoformat(asof)
    if day >= datetime.now(timezone.utc).date(): raise ValueError('Use a completed UTC day, not today/future')
    work = BASE/day.isoformat()
    if work.is_symlink() or work.resolve().parent != BASE.resolve(): raise ValueError("Unsafe workspace")
    return work


def read(p): return json.loads(p.read_text(encoding='utf-8'))


def manifest(w): return read(w/'manifest.json')


def connect(w):
    db=sqlite3.connect(w/'counts.sqlite',timeout=30)
    db.execute('PRAGMA journal_mode=DELETE')
    db.execute('PRAGMA synchronous=FULL')
    return db


def prepare(w, full_rescan=False):
    """Refresh the game metadata snapshot, retain old labels, build the new request queue."""
    import pandas as pd
    import pyarrow.dataset as ds
    from huggingface_hub import HfApi, hf_hub_download
    from pyspark.sql import functions as F
    from scripts.common import spark_session, games_normalized
    day=date.fromisoformat(w.name)
    if day <= date.fromisoformat(LEGACY_CUTOFF): raise ValueError('Cutoff must extend the historical run')
    if (w/'manifest.json').exists():
        m=manifest(w)
        if m['full_rescan']!=full_rescan: raise RuntimeError('Existing run uses a different collection policy')
        retain_baseline(w); save_counts(w)
        reused=reuse_counts(w); record_complete(w)
        print(f'Prepared queue already exists; resume collection. Reused {reused:,} closed windows.',flush=True); return
    legacy=CORE/'history_games'
    if not full_rescan and not legacy.exists() and not BASELINE.exists():
        raise RuntimeError('Historical history_games was cleaned. Restore it, or explicitly enable FULL_RESCAN to query all historical games from Steam. No automatic substitute.')
    w.mkdir(parents=True,exist_ok=True); guard(1024*MIB)
    repo='FronkonGames/steam-games-dataset'; api=HfApi()
    pin=w/'metadata_revision.json'
    if pin.exists(): rev=read(pin)['revision']
    else:
        rev=api.dataset_info(repo,revision='refs/convert/parquet').sha
        atomic_json(pin,{'revision':rev})
    files=sorted(x for x in api.list_repo_files(repo,repo_type='dataset',revision=rev) if x.endswith('.parquet'))
    if not files: raise RuntimeError('No real metadata Parquet files in pinned revision')
    local=[]
    for i,name in enumerate(files):
        guard(512*MIB); old=RAW/'games'/rev/name
        print(f'Metadata {i+1}/{len(files)}: {name}',flush=True)
        local.append(str(old if old.is_file() else hf_hub_download(repo,name,repo_type='dataset',revision=rev,local_dir=w/'metadata')))
    s=spark_session('Steam update metadata')
    try:
        raw=s.read.parquet(*local); print('Actual metadata schema:',raw.columns,flush=True)
        g=games_normalized(raw).drop('snapshot_positive','snapshot_negative')
        g=g.filter((F.col('app_id')>0)&(F.col('release_date')<=F.lit(day.isoformat()))&(F.length(F.trim('description'))>0)&F.col('name').isNotNull()&~F.lower('name').rlike(r'\b(demo|playtest)\b')).dropDuplicates()
        if g.groupBy('app_id').count().filter('count>1').limit(1).count(): raise ValueError('Conflicting metadata app IDs')
        if not full_rescan:
            if BASELINE.exists():
                saved=read(BASELINE/'manifest.json')
                if saved['legacy_cutoff']!=LEGACY_CUTOFF or saved['horizon_days']!=HORIZON:
                    raise ValueError('Saved legacy baseline policy mismatch')
                labels=s.read.parquet(str(BASELINE/'labels'))
                old=s.read.parquet(str(BASELINE/'catalog')).join(labels.select('app_id'),'app_id','left_semi').select(*g.columns)
            else:
                h=s.read.parquet(str(legacy)); required={'app_id','n_reviews','n_positive','release_date','label_available'}
                if not required.issubset(h.columns): raise ValueError(f'Legacy history schema: {h.columns}')
                old_profile=read(REPORT/'profile.json')['label_summary']
                if old_profile['review_snapshot']!=LEGACY_CUTOFF or old_profile['horizon_days']!=HORIZON or old_profile['mode']!='full':
                    raise ValueError('Legacy history must be the full 2023-11-03 / 90-day run. Use FULL_RESCAN for another baseline.')
                if h.filter(F.datediff('label_available','release_date')!=HORIZON).limit(1).count(): raise ValueError('Legacy horizon mismatch')
                labels=h.select('app_id','release_date','n_reviews','n_positive')
                old=h.select(*g.columns)
            if labels.groupBy('app_id').count().filter('count>1').limit(1).count(): raise ValueError('Duplicate legacy app IDs')
            if old.count()!=labels.count(): raise ValueError('Legacy catalog/labels size mismatch')
            labels.write.mode('overwrite').parquet(str(w/'legacy_labels'))
            # Keep original metadata for old games to preserve the historical experiment.
            g=old.unionByName(g.join(old.select('app_id'),'app_id','left_anti'))
        g.write.mode('overwrite').parquet(str(w/'all_catalog'))
    finally: s.stop()
    cat=ds.dataset(w/'all_catalog',format='parquet').to_table(columns=['app_id','release_date']).to_pandas()
    cat.release_date=pd.to_datetime(cat.release_date)
    if full_rescan:
        selected = cat
    else:
        legacy_ids = ds.dataset(w/'legacy_labels', format='parquet').to_table(columns=['app_id']).to_pandas().app_id
        selected = cat[(cat.release_date > pd.Timestamp(LEGACY_LAST_RELEASE)) & ~cat.app_id.isin(legacy_ids)]
    end=day+timedelta(days=1)
    with closing(connect(w)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS queue(app_id INTEGER PRIMARY KEY,release_date TEXT NOT NULL,start_ts INTEGER NOT NULL,end_ts INTEGER NOT NULL,n_reviews INTEGER,n_positive INTEGER,observed_at TEXT,error TEXT)')
        db.executemany('INSERT OR IGNORE INTO queue(app_id,release_date,start_ts,end_ts) VALUES(?,?,?,?)',[(int(r.app_id),r.release_date.date().isoformat(),timestamp(r.release_date.date()),timestamp(min(end,r.release_date.date()+timedelta(days=HORIZON)))) for r in selected.itertuples(index=False)])
        db.commit(); count=db.execute('SELECT count(*) FROM queue').fetchone()[0]
    if count!=len(selected) or not count: raise RuntimeError('Unexpected empty or inconsistent Steam queue')
    m={'asof':day.isoformat(),'metadata_revision':rev,'metadata_files':files,'catalog_games':len(cat),'queue_games':count,'full_rescan':full_rescan,'legacy_cutoff':None if full_rescan else LEGACY_CUTOFF,'horizon_days':HORIZON,'train_end':f'{day.year-2}-01-01','valid_end':f'{day.year-1}-01-01','created':now()}
    atomic_json(w/'manifest.json',m)
    retain_baseline(w)
    print(f'Reused {reuse_counts(w):,} completed launch windows from persistent cache.',flush=True)
    print(json.dumps(m,indent=2),flush=True)


def probe(w,interval):
    """Verify official filtered counters against complete pages for two real windows."""
    m=manifest(w); api=SteamReviews(interval)
    try:
        with closing(connect(w)) as db:
            candidates=db.execute('SELECT app_id,start_ts,end_ts FROM queue WHERE end_ts-start_ts>=86400*30 ORDER BY observed_at IS NOT NULL, release_date DESC, app_id LIMIT 100').fetchall()
        verified=[]
        for app,start,end in candidates:
            # Probe a short disjoint pair, so even popular titles stay inexpensive.
            mid=min(end,start+7*86400)
            try:
                total,_=api.counts(app,start,mid,allow_fallback=False)
                if not 0<total<=500: continue
                first=api.verify_window(app,start,mid,500)
                second_end=min(end,mid+7*86400)
                n,p=api.counts(app,mid,second_end,allow_fallback=False)
                combined=api.counts(app,start,second_end,allow_fallback=False)
                if combined!=(first['total']+n,first['positive']+p): raise SteamDataMismatch(f'App {app}: date windows not additive')
            except SteamUnavailable as exc:
                print(f'Probe candidate app {app} unavailable: {exc}',flush=True)
                continue
            verified.append(first)
            print('Verified:',first,flush=True)
            if len(verified)>=2: break
        if len(verified)<2: raise RuntimeError('Could not verify two bounded nonempty Steam windows; no bulk collection allowed.')
        atomic_json(w/'probe.json',{'verified':verified,'asof':m['asof'],'checked_at':now()})
    finally: api.close()


def collect(w,interval,limit=0):
    m=manifest(w)
    retain_baseline(w); save_counts(w)
    if not (w/'probe.json').exists(): raise RuntimeError('Run the real API probe first')
    controls=read(w/'probe.json')['verified']
    if len(controls)<2: raise RuntimeError('Run the real API probe first')
    api=SteamReviews(interval); start=time.monotonic(); session_done=0
    try:
        with closing(connect(w)) as db:
            total=m['queue_games']; done=db.execute('SELECT count(*) FROM queue WHERE observed_at IS NOT NULL').fetchone()[0]
            print(f'Resuming {done:,}/{total:,} games; at least three requests per remaining app.',flush=True)
            while done<total and (not limit or session_done<limit):
                rows=db.execute('SELECT app_id,start_ts,end_ts FROM queue WHERE observed_at IS NULL ORDER BY app_id LIMIT 100').fetchall()
                for app,lo,hi in rows:
                    if limit and session_done>=limit: break
                    guard()
                    try:
                        n,p=api.counts(app,lo,hi); error=None
                    except (SteamEmptyResponse, SteamDataMismatch) as exc:
                        # If the endpoint is generally unhealthy, this raises before
                        # the queue update/commit. Never cache an ambiguous zero.
                        api.check_health(controls,exclude_app=app)
                        n,p,error=None,None,str(exc)
                    except SteamUnavailable as exc:
                        n,p,error=None,None,str(exc)
                    db.execute('UPDATE queue SET n_reviews=?,n_positive=?,observed_at=?,error=? WHERE app_id=? AND observed_at IS NULL',(n,p,now(),error,app)); db.commit()
                    done+=1; session_done+=1
                    if error: print(f'Unavailable app {app}: {error}; label unknown',flush=True)
                    if session_done==1 or session_done%10==0 or done==total:
                        observed = format(n, ',') if n is not None else 'unknown'
                        elapsed=time.monotonic()-start; eta=(total-done)*elapsed/session_done
                        print(f'Steam {done:,}/{total:,} ({100*done/total:.2f}%) | app {app}: {observed} reviews | {api.requests:,} requests this run | ETA ~{eta/3600:.2f} h | free {guard()/GIB:.2f} GiB',flush=True)
            print(f'Checkpoint: {done:,}/{total:,}; remaining {total-done:,}',flush=True)
        print(f'New persistent closed windows: {save_counts(w):,}',flush=True)
        record_complete(w)
    finally: api.close()


def research_config(w):
    m=manifest(w); c=config()
    c.update(mode='full',review_snapshot=m['asof'],complete_review_coverage=False,horizon_days=HORIZON,train_end=m['train_end'],valid_end=m['valid_end'])
    if (c['hit_min_reviews'],c['hit_min_positive'],c['min_rating_reviews'])!=(500,0.8,1): raise RuntimeError('Unexpected target thresholds; preserve old policy or explicitly review it')
    return c


def _telemetry_id(w):
    return 'steam-' + w.name

def features(w):
    if (w/'promotion.json').exists(): raise RuntimeError('Publication journal exists')
    with telemetry.scope(w/'compute-telemetry.json', _telemetry_id(w), 'features'):
        telemetry.reset(w/'compute-telemetry.json', _telemetry_id(w), ('features','train','stage'))
        with telemetry.measure('features','Обновлённые метки и временные признаки','spark'):
            return _features(w)

def _features(w):
    """Spark builds updated labels and point-in-time features without reading raw reviews."""
    import pandas as pd
    from pyspark.sql import functions as F
    from scripts.common import spark_session
    from scripts.common import spark_history
    m=manifest(w); c=research_config(w); guard(512*MIB)
    if (w/'promotion.json').exists(): raise RuntimeError('Publication journal exists')
    for name in ('trained.json','staged.json','reports/steam_update.json'):
        (w/name).unlink(missing_ok=True)
    with closing(connect(w)) as db:
        q=pd.read_sql_query('SELECT * FROM queue',db)
    if len(q)!=m['queue_games'] or q.observed_at.isna().any(): raise RuntimeError('Collection incomplete; resume the collect stage')
    if not q.n_reviews.notna().any(): raise RuntimeError('No observable Steam apps in completed queue')
    if ((q.n_positive<0)|(q.n_positive>q.n_reviews)).any(): raise ValueError('Invalid observed counts')
    # Preserve nullable integers, including unobservable apps.
    q['n_reviews']=q.n_reviews.astype('Int64'); q['n_positive']=q.n_positive.astype('Int64')
    q.to_parquet(w/'steam_counts.parquet',index=False,compression='zstd')
    s=spark_session('Steam updated temporal features')
    p=w/'processed'; p.mkdir(exist_ok=True)
    try:
        cat=s.read.parquet(str(w/'all_catalog'))
        labels=s.read.parquet(str(w/'steam_counts.parquet')).select('app_id','n_reviews','n_positive')
        if not m['full_rescan']:
            old=s.read.parquet(str(w/'legacy_labels')).select('app_id','n_reviews','n_positive')
            labels=old.unionByName(labels)
        if labels.groupBy('app_id').count().filter('count>1').limit(1).count(): raise ValueError('Overlapping label sources')
        allg=cat.join(labels,'app_id','left')
        eligible=F.col('release_date')<=F.add_months(F.lit(m['asof']).cast('date'),-12)
        # Do not train on partial 2026 windows, even if observed counts are available.
        cat.filter(eligible).write.mode('overwrite').parquet(str(p/'catalog'))
        cat.write.mode('overwrite').parquet(str(p/'search_catalog'))
        h=allg.withColumn('n_reviews',F.when(eligible,F.col('n_reviews'))).withColumn('n_positive',F.when(eligible,F.col('n_positive')))
        n=F.greatest(F.col('n_reviews'),F.lit(1)); ratio=F.col('n_positive')/n; z=1.96
        h=h.withColumn('hit',F.when(F.col('n_reviews').isNotNull(),((F.col('n_reviews')>=c['hit_min_reviews'])&(ratio>=c['hit_min_positive'])).cast('int'))).withColumn('rating',F.when(F.col('n_reviews')>=c['min_rating_reviews'],(ratio+z*z/(2*n)-z*F.sqrt(ratio*(1-ratio)/n+z*z/(4*n*n)))/(1+z*z/n))).withColumn('label_available',F.date_add('release_date',HORIZON))
        h.write.mode('overwrite').parquet(str(p/'history_games'))
        h.filter(F.col('hit').isNotNull()).write.mode('overwrite').parquet(str(p/'games'))
        spark_history(h).filter(F.col('hit').isNotNull()).write.mode('overwrite').parquet(str(p/'features'))
        f=s.read.parquet(str(p/'features'))
        summary=f.agg(F.count('*').alias('labeled_games'),F.sum('n_reviews').alias('label_reviews'),F.avg('hit').alias('hit_share'),F.sum(F.col('rating').isNotNull().cast('int')).alias('rating_labels')).first().asDict()
        summary.update(catalog_games=cat.filter(eligible).count(),review_snapshot=m['asof'],complete_review_coverage=False,horizon_days=HORIZON,mode='full',train_end=c['train_end'],valid_end=c['valid_end'])
        summary['unknown_label_games']=summary['catalog_games']-summary['labeled_games']
        release_bounds = cat.agg(F.min('release_date').alias('min'), F.max('release_date').alias('max')).first().asDict()
        label_bounds = f.agg(F.min('release_date').alias('min'), F.max('release_date').alias('max')).first().asDict()
        summary['labeled_release_dates'] = label_bounds
        telemetry.rows(summary['labeled_games'],'игр с метками')
        telemetry.data_counts(m['catalog_games'],summary['labeled_games'],'Игры полного каталога → игры с метками; после фильтров зрелости и покрытия')
        # Scope of the observed Steam counts, not a row-by-row scan or lifetime totals.
        annual=q.assign(year=q.release_date.str[:4]).groupby('year').agg(games=('app_id','size'),observed_games=('n_reviews','count'),review_count=('n_reviews','sum'),positive_count=('n_positive','sum')).reset_index().to_dict('records')
        r={'asof':m['asof'],'metadata_revision':m['metadata_revision'],'queried_games':len(q),'observed_games':int(q.n_reviews.notna().sum()),'unavailable_games':int(q.n_reviews.isna().sum()),'unavailable_apps':[{'app_id':int(r.app_id),'error':r.error} for r in q[q.n_reviews.isna()].itertuples(index=False)],'observed_window_reviews':int(q.n_reviews.sum()),'observed_window_positive':int(q.n_positive.sum()),'zero_review_games':int((q.n_reviews==0).sum()),'annual':annual,'full_rescan':m['full_rescan'],'train_end':c['train_end'],'valid_end':c['valid_end'],'observed_from':str(q.observed_at.min()),'observed_to':str(q.observed_at.max()),'method':'Steam total_matching: all/positive/negative, observed public reviews in first 90 days or shorter partial window; historical votes/deletions can change.'}
        reports=w/'reports'; reports.mkdir(exist_ok=True)
        profile=read(REPORT/'profile.json') if (REPORT/'profile.json').exists() else {}
        # The old raw CSV profile remains historical; do not claim new raw-review coverage.
        r['catalog_release_dates'] = release_bounds
        r['labeled_release_dates'] = label_bounds
        profile['games_dates'] = release_bounds
        profile['label_summary']=summary; profile['steam_update']=r
        atomic_json(reports/'profile.json',profile); atomic_json(reports/'steam_update.json',r)
        atomic_json(reports/'review_policy.json', {'cutoff':m['asof'],'complete_coverage':False,'train_end':c['train_end'],'valid_end':c['valid_end'],'evidence':'validated Steam API counts','maturity_months':12})
        print(json.dumps(summary,indent=2),flush=True)
    finally: s.stop()


def train(w):
    if (w/'promotion.json').exists(): raise RuntimeError('Publication journal exists')
    if not (w/'reports/steam_update.json').exists(): raise RuntimeError('Build features first')
    with telemetry.scope(w/'compute-telemetry.json', _telemetry_id(w), 'train'):
        telemetry.reset(w/'compute-telemetry.json', _telemetry_id(w), ('train','stage'))
        from scripts import train as t
        old = (t.CORE, t.ART, t.REPORT, t.STAGING, t.config)
        try:
            return _train(w)
        finally:
            t.CORE, t.ART, t.REPORT, t.STAGING, t.config = old

def _train(w):
    """Run the saved notebook stages against the isolated Steam candidate workspace."""
    from scripts import train as t
    from scripts.analytics_metrics import FEATURES, matrix
    import pandas as pd
    if not (w/'reports/steam_update.json').exists(): raise RuntimeError('Build features first')
    if (w/'promotion.json').exists(): raise RuntimeError('Publication journal exists')
    for name in ('trained.json','staged.json'): (w/name).unlink(missing_ok=True)
    c=research_config(w); t.CORE=w/'processed'; t.ART=w/'artifacts'; t.REPORT=w/'reports'; t.STAGING=t.ART/'training'; t.config=lambda:c.copy()
    with telemetry.measure('audit','Проверка временных выборок и истории','ml'):
        tr,va,te=t._splits(c)
        for name,df in [('train',tr),('valid',va),('test',te)]:
            print(f'{name}: {len(df):,} games; hits {int(df.hit.sum()):,}',flush=True)
            if len(df)<2 or df.hit.nunique()<2: raise ValueError(f'Insufficient labeled classes in {name}')
            if list(matrix(df.head(1)).columns)!=FEATURES: raise ValueError('Feature allowlist mismatch')
        # Audit actual point-in-time historical features on a deterministic sample.
        import numpy as np
        from scripts.analytics_metrics import GROUPS
        history=pd.read_parquet(t.CORE/'history_games',columns=['release_date','label_available','developers','publishers','genres','rating','hit'])
        history.release_date=pd.to_datetime(history.release_date); history.label_available=pd.to_datetime(history.label_available)
        for key in GROUPS:
            sets=history[key].fillna('').map(lambda x:set(v.strip().lower() for v in x.split(',') if v.strip()))
            for r in pd.concat([tr.head(5),va.head(5),te.head(5)]).itertuples(index=False):
                vals=[]
                value=getattr(r,key)
                if pd.isna(value): continue
                for entity in set(v.strip().lower() for v in str(value).split(',') if v.strip()):
                    prior=history[(history.release_date<r.release_date)&sets.map(lambda x:entity in x)]; known=prior[prior.label_available<r.release_date]
                    vals.append([len(prior),known.rating.mean(),known.hit.mean(),(r.release_date-prior.release_date.max()).days if len(prior) else np.nan,(prior.release_date>=r.release_date-pd.Timedelta(days=365)).sum()])
                if not vals: continue
                for i,suffix in enumerate(('past','mean_rating','hit_rate','days_since','recent')):
                    expected=pd.Series([v[i] for v in vals],dtype=float).mean(); actual=getattr(r,f'{key}_{suffix}')
                    if not np.isclose(float(actual) if pd.notna(actual) else np.nan,expected,equal_nan=True): raise ValueError(f'History mismatch {key}_{suffix}')
    for task in ('genres', 'hit', 'rating'):
        guard(512*MIB)
        # Do not mix tasks from different feature builds; features writes a fresh generation marker.
        t.run_task(task)
    t.finalize(); t.evaluate()
    atomic_json(w/'trained.json',{'at':now(),'config':c})


def stage(w):
    if (w/'promotion.json').exists(): raise RuntimeError('Promotion journal exists; do not overwrite rollback tables')
    if not (w/'trained.json').exists(): raise RuntimeError('Train the candidate first')
    with telemetry.scope(w/'compute-telemetry.json', _telemetry_id(w), 'stage'):
        telemetry.reset(w/'compute-telemetry.json', _telemetry_id(w), ('stage',))
        with telemetry.measure('stage','Загрузка витрин и построение индекса','storage'):
            result = _stage(w)
        telemetry.publish(w/'reports/metrics.json', w/'compute-telemetry.json', _telemetry_id(w), ('features','train','stage'))
        return result

def _stage(w):
    """Build candidate serving tables without changing the active dashboard."""
    import pandas as pd
    import pyarrow.dataset as ds
    from scripts.data_store import catalog_vectors
    if not (w/'trained.json').exists(): raise RuntimeError('Train the candidate first')
    if (w/'promotion.json').exists(): raise RuntimeError('Promotion journal exists; do not overwrite rollback tables')
    owner=BASE/'stage_owner.json'
    if owner.exists() and read(owner)['asof']!=w.name: raise RuntimeError('Another update owns the staging tables')
    atomic_json(owner,{'asof':w.name})
    (w/'staged.json').unlink(missing_ok=True)
    art=w/'artifacts'; report=w/'reports'; guard(512*MIB)
    # Backfill the policy for already-trained candidates from their validated manifest.
    if not (report/'review_policy.json').exists():
        m = manifest(w)
        trained = read(w/'trained.json')['config']
        if trained.get('review_snapshot') != m['asof']:
            raise ValueError('Candidate policy mismatch')
        atomic_json(report/'review_policy.json', {'cutoff':m['asof'],
            'complete_coverage':trained['complete_review_coverage'],
            'train_end':trained['train_end'],'valid_end':trained['valid_end'],
            'evidence':'validated Steam API counts','maturity_months':12})

    enc_path=art/'training/encoder'
    if not (enc_path/'modules.json').exists(): raise RuntimeError('Candidate encoder missing')
    dest=art/'encoder'
    if dest.exists(): shutil.rmtree(dest)
    shutil.copytree(enc_path,dest)
    ch=client()
    try:
        for live,temp in TABLES:
            ch.command(f'DROP TABLE IF EXISTS {temp} SYNC'); ch.command(f'CREATE TABLE {temp} AS {live}')
        cols=['app_id','name','release_date','genres','developers','rating','hit','n_reviews']; games=0
        for b in ds.dataset(w/'processed/games',format='parquet').to_batches(columns=cols,batch_size=5000):
            guard(); rows=[[r[k] or '' if k in ('name','genres','developers') else r[k] for k in cols] for r in b.to_pylist()]
            if rows: ch.insert(TABLES[0][1],rows,column_names=cols); games+=len(rows)
        cat=pd.read_parquet(w/'processed/search_catalog',columns=['app_id','name','genres','release_date','description']); total=len(cat); start=time.monotonic()
        vectors = catalog_vectors(cat, dest, enc_path.parent / "vectors.npz", save=True)
        for i in range(0,total,1024):
            guard(); b=cat.iloc[i:i+1024]
            ch.insert(TABLES[1][1],[(int(r.app_id),str(r.name),str(r.genres) if pd.notna(r.genres) else '',r.release_date,v.tolist()) for r,v in zip(b.itertuples(index=False),vectors[i:i+1024])],column_names=['app_id','name','genres','release_date','embedding'])
            done=min(i+1024,total); elapsed=time.monotonic()-start
            print(f'Index {done:,}/{total:,} ({100*done/total:.1f}%) | ETA ~{elapsed*(total-done)/done/60:.1f} min',flush=True)
        for (_,table),expected in zip(TABLES,(games,total)):
            n,unique=ch.query(f'SELECT count(),uniqExact(app_id) FROM {table}').result_rows[0]
            if n!=expected or unique!=expected or not n: raise RuntimeError(f'Candidate count mismatch: {table}')
        dims=ch.query(f'SELECT min(length(embedding)),max(length(embedding)) FROM {TABLES[1][1]}').result_rows[0]
        if dims[0]!=dims[1] or dims[0]<=0: raise RuntimeError('Invalid embedding dimensions')
        for f in ART_FILES:
            if not (art/f).exists(): raise RuntimeError(f'Candidate artifact missing: {f}')
        for f in REPORT_FILES:
            if not (report/f).is_file(): raise RuntimeError(f'Candidate report missing: {f}')
        telemetry.rows(total,'игр в индексе')
        atomic_json(w/'staged.json',{'games':games,'indexed_games':total,'at':now()})
        print(f'Candidate ready: {games:,} labeled games; {total:,} indexed games. Live data unchanged.')
    finally: ch.close()


def copy_replace(src:Path,dst:Path):
    """Copy to a sibling first; replace only after a complete copy."""
    tmp=dst.with_name(dst.name+'.steam-tmp')
    if tmp.exists():
        if tmp.is_dir(): shutil.rmtree(tmp)
        else: tmp.unlink()
    dst.parent.mkdir(parents=True,exist_ok=True)
    if src.is_dir():
        shutil.copytree(src,tmp)
        previous=dst.with_name(dst.name+'.steam-old')
        if previous.exists(): raise RuntimeError(f'Recovery required: {previous}')
        if dst.exists(): dst.rename(previous)
        try: tmp.rename(dst)
        except BaseException:
            if previous.exists(): previous.rename(dst)
            raise
        if previous.exists(): shutil.rmtree(previous)
    else:
        shutil.copy2(src,tmp); os.replace(tmp,dst)


def promote(w,confirm):
    """Explicit maintenance operation; backup both live tables and serving files."""
    if confirm!='PUBLISH STEAM UPDATE': raise ValueError('Explicit publication confirmation required')
    if not (w/'staged.json').exists(): raise RuntimeError('Stage and review the candidate first')
    journal=w/'promotion.json'
    if journal.exists(): raise RuntimeError('Promotion already started; inspect journal before any retry')
    if read(BASE/'stage_owner.json')['asof']!=w.name: raise RuntimeError('Candidate staging ownership mismatch')
    guard(1024*MIB); serving_check(); backup=w/'backup'; backup.mkdir(exist_ok=True)
    pairs=[(w/'artifacts'/f,ART/f,backup/'artifacts'/f) for f in ART_FILES]+[(w/'reports'/f,REPORT/f,backup/'reports'/f) for f in REPORT_FILES]
    for src,dst,bak in pairs:
        if not src.exists(): raise RuntimeError(f'Missing candidate {src}')
        if dst.exists(): copy_replace(dst,bak)
    ch=client(); exchanged=[]; changed=[]
    j={'state':'in_progress','at':now(),'exchanged':[],'files':[]}
    atomic_json(journal,j)
    try:
        expected=read(w/'staged.json')
        for (_,table),n in zip(TABLES,(expected['games'],expected['indexed_games'])):
            if tuple(ch.query(f'SELECT count(),uniqExact(app_id) FROM {table}').result_rows[0])!=(n,n): raise RuntimeError('Staging table changed')
        for live,temp in TABLES:
            j['pending']=f'exchange {live} {temp}'; atomic_json(journal,j)
            ch.command(f'EXCHANGE TABLES {live} AND {temp}'); exchanged.append((live,temp)); j['exchanged'].append(live); j.pop('pending'); atomic_json(journal,j)
        for src,dst,bak in pairs:
            j['pending']=str(dst); atomic_json(journal,j); changed.append((dst,bak))
            copy_replace(src,dst); j['files'].append(str(dst)); j.pop('pending'); atomic_json(journal,j)
        serving_check()
        for (live,_),n in zip(TABLES,(expected['games'],expected['indexed_games'])):
            if ch.query(f'SELECT count() FROM {live}').result_rows[0][0]!=n: raise RuntimeError('Live count mismatch')
        j.update(state='published',completed=now()); atomic_json(journal,j)
        print('Published. API checks passed. Old serving tables and files are retained until cleanup.',flush=True)
    except BaseException:
        # If a database request failed ambiguously, do not claim that rollback is complete.
        try:
            for dst,bak in reversed(changed):
                if bak.exists(): copy_replace(bak,dst)
                elif dst.is_dir(): shutil.rmtree(dst)
                elif dst.exists(): dst.unlink()
            for live,temp in reversed(exchanged): ch.command(f'EXCHANGE TABLES {live} AND {temp}')
            j['state']='review_required'; atomic_json(journal,j)
        except BaseException:
            j['state']='recovery_required'; atomic_json(journal,j)
        raise
    finally: ch.close()


def cleanup(w,confirm):
    """Remove only candidate research files and rollback copies, after serving verification."""
    if confirm!='DELETE STEAM RESEARCH': raise ValueError('Explicit cleanup confirmation required')
    if read(w/'promotion.json')['state']!='published': raise RuntimeError('Publish and verify first')
    if read(BASE/'stage_owner.json')['asof']!=w.name: raise RuntimeError('Staging ownership mismatch')
    if w.is_symlink() or w.resolve().parent!=BASE.resolve(): raise RuntimeError('Unsafe cleanup path')
    # Preserve the compact state before deleting the research workspace.
    retain_baseline(w); save_counts(w); record_complete(w)
    serving_check(); ch=client()
    try:
        for live,temp in TABLES:
            if not ch.query(f'SELECT count() FROM {live}').result_rows[0][0]: raise RuntimeError('Empty live table')
            ch.command(f'DROP TABLE IF EXISTS {temp} SYNC')
    finally: ch.close()
    if w.is_symlink() or w.resolve().parent!=BASE.resolve(): raise RuntimeError('Unsafe cleanup path')
    before=shutil.disk_usage(ROOT).free; shutil.rmtree(w); (BASE/'stage_owner.json').unlink(missing_ok=True)
    serving_check(); print(f'Steam workspace removed. Free before: {before/GIB:.2f} GiB; after: {shutil.disk_usage(ROOT).free/GIB:.2f} GiB')


def archive(w, confirm):
    """Retire an unpromoted cutoff without deleting data or losing closed windows.

    Run under the same lock as collection and training. A staged/published
    candidate must use the existing publication/recovery/cleanup workflow.
    """
    if confirm != 'ARCHIVE STEAM RESEARCH':
        raise ValueError('Explicit archive confirmation required')
    if not w.is_dir() or w.is_symlink() or w.resolve().parent != BASE.resolve():
        raise ValueError('Missing or unsafe Steam workspace')
    if any((w / name).exists() for name in ('promotion.json', 'staged.json')):
        raise RuntimeError('Staged/published workspace: use publication/recovery/cleanup instead')
    if (BASE / 'stage_owner.json').exists():
        raise RuntimeError('Staging tables are owned by a candidate; resolve them first')
    root = BASE / '_archive'
    if root.is_symlink():
        raise ValueError('Unsafe archive directory')
    dest = root / w.name
    if dest.exists() or dest.is_symlink():
        raise RuntimeError(f'Archive already exists: {dest}')
    if (w / 'manifest.json').is_file():
        retain_baseline(w)
        count = save_counts(w)
        record_complete(w)
        print(f'Saved {count:,} additional successful closed windows.', flush=True)
    root.mkdir(exist_ok=True)
    # Same filesystem, atomic move; the queue, metadata and any training outputs survive.
    w.rename(dest)
    print(f'Archived {w.name} to {dest}. Live models unchanged; start a newer cutoff with the same collection policy.', flush=True)


def status(w):
    m=manifest(w)
    with closing(connect(w)) as db:
        n,done,review=db.execute('SELECT count(*),count(observed_at),coalesce(sum(n_reviews),0) FROM queue').fetchone()
    print(json.dumps({**m,'completed_apps':done,'remaining_apps':n-done,'observed_reviews':review,'probe_ok':(w/'probe.json').exists(),'features_ready':(w/'reports/steam_update.json').exists(),'trained':(w/'trained.json').exists(),'staged':(w/'staged.json').exists(),'publication':read(w/'promotion.json') if (w/'promotion.json').exists() else None},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['prepare','probe','collect','features','train','stage','promote','cleanup','archive','status'])
    parser.add_argument('--asof',required=True); parser.add_argument('--full-rescan',action='store_true'); parser.add_argument('--interval',type=float,default=1.2); parser.add_argument('--limit',type=int,default=0); parser.add_argument('--confirm',default='')
    a=parser.parse_args(); w=paths(a.asof)
    if a.limit<0: raise ValueError('Limit cannot be negative')
    if not math.isfinite(a.interval) or a.interval < 1: raise ValueError('Interval must be at least one second')
    if a.stage=='status': status(w); return
    with _lock():
        if a.stage=='prepare': prepare(w,a.full_rescan)
        elif a.stage=='probe': probe(w,a.interval)
        elif a.stage=='collect': collect(w,a.interval,a.limit)
        elif a.stage=='features': features(w)
        elif a.stage=='train': train(w)
        elif a.stage=='stage': stage(w)
        elif a.stage=='promote': promote(w,a.confirm)
        elif a.stage=='cleanup': cleanup(w,a.confirm)
        elif a.stage=='archive': archive(w,a.confirm)

if __name__=='__main__': main()

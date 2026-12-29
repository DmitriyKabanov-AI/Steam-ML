"""Serving API. Missing artifacts return 503 rather than fake scores."""
from functools import lru_cache
from datetime import date
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from utils.common import ROOT, ART, CORE, client
from utils.matrix import matrix, GROUPS
app=FastAPI(title='Steam Launch Radar')
@lru_cache(maxsize=1)
def _enc(version):
    from utils.search import encoder
    return encoder()
def enc():
    marker=ART/'encoder/modules.json'
    return _enc(marker.stat().st_mtime_ns if marker.exists() else 0)
@app.get('/health')
def health():
    return {'status':'ok','model_ready':(ART/'bundle.joblib').exists(),
            'prediction_history_ready':(ART/'prediction_history.parquet').is_file(),
            'local_encoder_ready':(ART/'encoder/modules.json').is_file()}
# The frontend publisher writes assets first and atomically switches index.html.
# /app is bind-mounted; subsequent frontend updates require no API restart.
RADAR_DIST = ROOT / 'frontend' / 'dist'

@app.get('/')
def dashboard():
    index = RADAR_DIST / 'index.html'
    if not index.is_file():
        index = ROOT / 'frontend' / 'src' / 'index.html'
    return FileResponse(index, headers={'Cache-Control': 'no-cache'})

app.mount('/assets', StaticFiles(directory=RADAR_DIST / 'assets', check_dir=False),
          name='radar_assets')
@app.get('/search')
def search(q:str=Query(min_length=1,max_length=4000),k:int=Query(10,ge=1,le=50)):
    from utils.search import search as run
    return list(run(client(),enc().encode(q,normalize_embeddings=True),k))
@app.get('/similar/{app_id}')
def similar(app_id:int,k:int=Query(10,ge=1,le=50)):
    from utils.search import search as run
    ch=client(); rows=ch.query('SELECT embedding FROM marts.embeddings WHERE app_id={id:UInt64}',parameters={'id':app_id}).result_rows
    if not rows: raise HTTPException(404,'Game not indexed')
    return list(run(ch,rows[0][0],k,app_id))
@app.get('/lookup')
def lookup(q:str):
    ch=client()
    try:
        return list(ch.query('SELECT app_id,name,genres,release_date FROM marts.embeddings WHERE positionCaseInsensitiveUTF8(name,{q:String})>0 LIMIT 20',parameters={'q':q}).named_results())
    finally:
        ch.close()

@app.get('/dashboard/search-bounds')
def dashboard_search_bounds():
    # The searchable catalog includes releases outside the mature training cohort.
    ch=client()
    try:
        n, first, last = ch.query('SELECT count(), min(toYear(release_date)), max(toYear(release_date)) FROM marts.embeddings').result_rows[0]
        return {'min_year': int(first) if n else None, 'max_year': int(last) if n else None}
    finally:
        ch.close()
@app.get('/trends')
def trends(): return list(client().query('SELECT * FROM marts.genre_year ORDER BY year DESC,releases DESC LIMIT 100').named_results())
@app.get('/developers')
def developers(): return list(client().query('SELECT * FROM marts.developers WHERE releases>=3 ORDER BY rating DESC LIMIT 20').named_results())
class Game(BaseModel):
    description:str=Field(min_length=1,max_length=30000)
    genres:str=''; price:float=Field(ge=0); developers:str=''; publishers:str=''; categories:str=''; languages:str=''; required_age:int=0; windows:bool=True; mac:bool=False; linux:bool=False; release_date:date
@app.post('/predict')
def predict(game:Game):
    if not (ART/'bundle.joblib').exists(): raise HTTPException(503,'Train the models first')
    bundle=joblib.load(ART/'bundle.joblib'); row=game.model_dump(); d=pd.Timestamp(game.release_date)
    # Prefer the published compact history, which survives dataset cleanup.
    history_path = ART/'prediction_history.parquet'
    if not history_path.exists():
        history_path = CORE/'games'
    if not history_path.exists():
        raise HTTPException(503, 'Prediction history missing; publish the models first')
    hist=pd.read_parquet(history_path); hist.release_date=pd.to_datetime(hist.release_date); hist.label_available=pd.to_datetime(hist.label_available)
    for key in GROUPS:
        vals=[]
        for entity in set(x.strip().lower() for x in row[key].split(',') if x.strip()):
            prior=hist[(hist.release_date<d)&hist[key].fillna('').map(lambda s:entity in [v.strip().lower() for v in s.split(',')])]; mature=prior[prior.label_available<d]
            vals.append([len(prior),mature.rating.mean(),mature.hit.mean(),(d-prior.release_date.max()).days if len(prior) else np.nan,(prior.release_date>=d-pd.Timedelta(days=365)).sum()])
        for i,suffix in enumerate(['past','mean_rating','hit_rate','days_since','recent']): row[f'{key}_{suffix}']=pd.Series([v[i] for v in vals],dtype=float).mean()
    x=matrix(pd.DataFrame([row])); clf=bundle['classifier']; reg=bundle['regressor']; raw=clf.predict(x,prediction_type='RawFormulaVal').reshape(-1,1)
    from catboost import Pool
    from utils.matrix import CATEGORICAL
    pool=Pool(x,cat_features=CATEGORICAL)
    def factors(model):
        v=model.get_feature_importance(pool,type='ShapValues')[0][:-1]; return [{'feature':x.columns[i],'shap':float(v[i])} for i in np.argsort(abs(v))[-5:][::-1]]
    y=bundle['genre_model'].predict(enc().encode([game.description],normalize_embeddings=True)); return {'hit_probability':float(bundle['calibrator'].predict_proba(raw)[0,1]),'rating':float(np.clip(reg.predict(x)[0],0,1)),'genres':list(bundle['genre_labels'].inverse_transform(y)[0]),'hit_factors':factors(clf),'rating_factors':factors(reg)}

# Read-only dashboard routes. No training, publication or dataset mutation.
import json
import math
from utils.common import REPORT


def _dashboard_clean(value):
    """Return JSON-safe numbers without inventing missing metrics."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _dashboard_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dashboard_clean(item) for item in value]
    return value


def _dashboard_report(filename):
    path = REPORT / filename
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'), parse_constant=lambda _: None)
    except (OSError, ValueError):
        raise HTTPException(503, 'Report is not readable yet')


@app.get('/dashboard/overview')
def dashboard_overview():
    """Live serving counts and measured scan totals (including overlap)."""
    ch = client()
    try:
        core = next(iter(ch.query('SELECT count() AS games, countIf(hit=1) AS hits, avg(rating) AS rating, sum(n_reviews) AS label_reviews, min(release_date) AS first_release, max(release_date) AS last_release FROM core.games').named_results()))
        indexed = ch.query('SELECT count() FROM marts.embeddings').result_rows[0][0]
    finally:
        ch.close()
    profile = _dashboard_report('profile.json') or {}
    members = profile.get('members', [])
    return {
        'core_games': core['games'], 'indexed_games': indexed,
        'hits': core['hits'], 'mean_rating': _dashboard_clean(core['rating']) if core['games'] else None,
        'label_reviews': core['label_reviews'],
        'first_release': core['first_release'] if core['games'] else None,
        'last_release': core['last_release'] if core['games'] else None,
        'review_rows': sum(m['rows'] for m in members) if members else None,
        'review_files': len(members) if members else None,
        'primary_review_rows': profile.get('reviews', {}).get('rows'),
        'source_game_rows': profile.get('games', {}).get('rows'),
        'review_dates': profile.get('review_dates'),
        'label_summary': profile.get('label_summary'),
        'steam_update': profile.get('steam_update'),
        'health': health(),
    }


@app.get('/dashboard/market')
def dashboard_market():
    """Untruncated time series, using the existing serving schema."""
    ch = client()
    try:
        annual = list(ch.query('SELECT toYear(release_date) AS year, count() AS releases, avg(rating) AS rating FROM core.games GROUP BY year ORDER BY year').named_results())
        genres = list(ch.query("SELECT year, genre, releases, rating FROM marts.genre_year WHERE notEmpty(trimBoth(genre)) ORDER BY year, releases DESC").named_results())
        saturation = list(ch.query("SELECT genre, releases FROM marts.genre_saturation WHERE notEmpty(trimBoth(genre)) ORDER BY releases DESC").named_results())
        studios = list(ch.query("SELECT developer, releases, rating FROM marts.developers WHERE releases>=3 AND notEmpty(trimBoth(developer)) AND rating IS NOT NULL ORDER BY rating DESC LIMIT 20").named_results())
        return _dashboard_clean({'annual': annual, 'genres': genres, 'saturation': saturation, 'developers': studios})
    finally:
        ch.close()


@app.get('/dashboard/metrics')
def dashboard_metrics():
    metrics = _dashboard_report('metrics.json')
    if metrics is None:
        raise HTTPException(404, 'Run notebook 06 to publish measured metrics')
    return {'metrics': metrics, 'shap': {task: (REPORT / f'shap_{task}.png').is_file() for task in ('hit', 'rating')}}


@app.get('/dashboard/shap/{task}')
def dashboard_shap(task: str):
    if task not in ('hit', 'rating'):
        raise HTTPException(404, 'Unknown SHAP report')
    path = REPORT / f'shap_{task}.png'
    if not path.is_file():
        raise HTTPException(404, 'SHAP report not available')
    return FileResponse(path, media_type='image/png')

# Isolated read-only analytics for the six report sections.
from utils.analytics.api import attach as attach_analytics
attach_analytics(app)

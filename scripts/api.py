"""Serving API. Missing artifacts return 503 rather than fake scores."""
from functools import lru_cache
from datetime import date
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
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
@app.get('/')
def dashboard(): return FileResponse(ROOT/'frontend/src/index.html')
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
def lookup(q:str): return list(client().query('SELECT app_id,name FROM marts.embeddings WHERE positionCaseInsensitiveUTF8(name,{q:String})>0 LIMIT 20',parameters={'q':q}).named_results())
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

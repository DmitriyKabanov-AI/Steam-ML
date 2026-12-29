"""Train on chronological splits; calibrate only on validation data."""
import json
import os
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (f1_score,hamming_loss,average_precision_score,roc_auc_score,brier_score_loss,mean_absolute_error,mean_squared_error,r2_score)
from sentence_transformers import SentenceTransformer
from utils.common import CORE, ART, REPORT, config
from utils.analytics.core import CATEGORICAL, matrix
from utils import telemetry

def embedder(): return SentenceTransformer(config()['embedding_model'],device='cpu')
def genres(s): return [x.strip() for x in str(s).split(',') if x.strip()]
def genre_metrics(y,p,classes):
    return {'micro_f1':f1_score(y,p,average='micro',zero_division=0),'macro_f1':f1_score(y,p,average='macro',zero_division=0),'hamming_loss':hamming_loss(y,p),'per_genre_f1':dict(zip(classes,f1_score(y,p,average=None,zero_division=0).tolist()))}
def binary(y,p): return {'pr_auc':average_precision_score(y,p),'roc_auc':roc_auc_score(y,p),'f1':f1_score(y,p>=.5,zero_division=0),'brier':brier_score_loss(y,p)}
def regression(y,p): return {'mae':mean_absolute_error(y,p),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':r2_score(y,p)}
# Intermediate task outputs stay outside the published bundle until all tasks succeed.
STAGING = ART / 'training'

def _save_task(task, payload, metrics):
    STAGING.mkdir(exist_ok=True, parents=True)
    joblib.dump({'config': config(), 'models': payload, 'metrics': metrics}, STAGING/f'{task}.joblib')
    (STAGING/f'{task}_metrics.json').write_text(json.dumps(metrics, indent=2, default=float))


def _splits(c):
    df=pd.read_parquet(CORE/'features')
    df['release_date']=pd.to_datetime(df.release_date)
    df['label_available']=pd.to_datetime(df.label_available)
    a,b=pd.Timestamp(c['train_end']),pd.Timestamp(c['valid_end'])
    tr=df[(df.release_date<a)&(df.label_available<a)]
    va=df[(df.release_date>=a)&(df.release_date<b)&(df.label_available<b)]
    te=df[df.release_date>=b]
    return tr,va,te


def _kwargs(c):
    return dict(iterations=400,depth=6,verbose=50,random_seed=c['seed'],thread_count=int(os.getenv('ML_THREADS','4')),cat_features=CATEGORICAL,allow_writing_files=False)


def _shap(name, model, frame):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import shap
    from catboost import Pool
    REPORT.mkdir(exist_ok=True, parents=True)
    x=matrix(frame.head(200))
    raw_values=model.get_feature_importance(Pool(x,cat_features=CATEGORICAL),type='ShapValues')
    values=shap.Explanation(values=raw_values[:,:-1],base_values=raw_values[:,-1],feature_names=list(x.columns))
    shap.plots.bar(values,show=False)
    plt.tight_layout(); plt.savefig(REPORT/f'shap_{name}.png'); plt.close()


def train_genres():
    with telemetry.measure('genre_split','Жанры · выборки и метки','ml'):
        c=config()
        a,b=pd.Timestamp(c['train_end']),pd.Timestamp(c['valid_end'])
        cat=pd.read_parquet(CORE/'catalog'); cat.release_date=pd.to_datetime(cat.release_date)
        gt=cat[cat.release_date<a]; ge=cat[cat.release_date>=b]
        if gt.empty or ge.empty:
            raise ValueError('Empty genre train/test split')
        telemetry.rows(len(gt)+len(ge),'игр train + test')
        mlb=MultiLabelBinarizer(); yt=mlb.fit_transform(gt.genres.fillna('').map(genres)); ye=mlb.transform(ge.genres.fillna('').map(genres))
    with telemetry.measure('genre_tfidf_model','Жанры · TF-IDF / Logistic Regression','ml'):
        telemetry.rows(len(gt),'игр в train')
        tf=TfidfVectorizer(max_features=30000,ngram_range=(1,2),min_df=2); tx=tf.fit_transform(gt.description); ex=tf.transform(ge.description)
        base=OneVsRestClassifier(LogisticRegression(max_iter=500)).fit(tx,yt)
    with telemetry.measure('genre_encode','Жанры · Sentence Transformers','ml'):
        telemetry.rows(len(gt)+len(ge),'описаний train + test')
        enc=embedder(); et=enc.encode(gt.description.tolist(),normalize_embeddings=True,show_progress_bar=True); ee=enc.encode(ge.description.tolist(),normalize_embeddings=True,show_progress_bar=True)
    with telemetry.measure('genre_embedding_model','Жанры · Logistic Regression / эмбеддинги','ml'):
        telemetry.rows(len(gt),'игр в train')
        gm=OneVsRestClassifier(LogisticRegression(max_iter=500)).fit(et,yt)
    with telemetry.measure('genre_eval','Жанры · оценка на test','ml'):
        telemetry.rows(len(ge),'игр в test')
        metrics={'genre_tfidf':genre_metrics(ye,base.predict(ex),mlb.classes_), 'genre_embeddings':genre_metrics(ye,gm.predict(ee),mlb.classes_)}
    with telemetry.measure('genre_save','Запись классификатора жанров и энкодера','storage'):
        from utils.streaming import guard, MIB
        guard(256*MIB)
        STAGING.mkdir(exist_ok=True, parents=True)
        enc.save_pretrained(str(STAGING/'encoder'))
        _save_task('genres', {'genre_model':gm,'genre_labels':mlb}, metrics)


def train_hit():
    with telemetry.measure('hit_split','Хит · временные выборки','ml'):
        c=config(); tr,va,te=_splits(c)
        if any(len(x)<2 or x.hit.nunique()<2 for x in (tr,va,te)):
            raise ValueError('Insufficient mature classes in chronological splits; inspect coverage or use full mode')
        telemetry.rows(len(tr)+len(va)+len(te),'игр train + calibration + test')
        metrics={'splits':{'train':len(tr),'calibration':len(va),'test':len(te),'calibration_start':str(va.release_date.min()),'calibration_end':str(va.release_date.max())},'hit_distribution':{'train_prevalence':float(tr.hit.mean()),'review_quantiles':{str(k):v for k,v in tr.n_reviews.quantile([.25,.5,.75,.9,.95,.99]).items()},'threshold_sensitivity':{str(n):float(((tr.n_reviews>=n)&(tr.n_positive/tr.n_reviews.clip(lower=1)>=c['hit_min_positive'])).mean()) for n in [100,500,1000]}}}
    with telemetry.measure('hit_fit','Хит · CatBoost Classifier','ml'):
        telemetry.rows(len(tr),'игр в train')
        clf=CatBoostClassifier(**_kwargs(c)).fit(matrix(tr),tr.hit)
    with telemetry.measure('hit_calibrate','Хит · логистическая калибровка','ml'):
        telemetry.rows(len(va),'игр в calibration')
        cal=LogisticRegression().fit(clf.predict(matrix(va),prediction_type='RawFormulaVal').reshape(-1,1),va.hit)
    with telemetry.measure('hit_eval','Хит · метрики и baseline','ml'):
        telemetry.rows(len(te),'игр в test')
        p=cal.predict_proba(clf.predict(matrix(te),prediction_type='RawFormulaVal').reshape(-1,1))[:,1]
        metrics['hit_calibrated']=binary(te.hit,p); metrics['hit_uncalibrated']=binary(te.hit,clf.predict_proba(matrix(te))[:,1]); metrics['hit_baseline']=binary(te.hit,np.full(len(te),tr.hit.mean()))
    with telemetry.measure('hit_shap','Хит · SHAP','ml'):
        telemetry.rows(min(200,len(te)),'игр для SHAP')
        _shap('hit',clf,te)
    with telemetry.measure('hit_save','Запись модели хита','storage'):
        _save_task('hit', {'classifier':clf,'calibrator':cal}, metrics)


def train_rating():
    with telemetry.measure('rating_split','Рейтинг · подготовка выборок','ml'):
        c=config(); tr,_,te=_splits(c)
        rt=tr.dropna(subset=['rating']); re=te.dropna(subset=['rating'])
        if len(rt)<2 or len(re)<2:
            raise ValueError('Insufficient rating labels in train/test')
        telemetry.rows(len(rt)+len(re),'игр train + test')
    with telemetry.measure('rating_fit','Рейтинг · CatBoost Regressor','ml'):
        telemetry.rows(len(rt),'игр в train')
        reg=CatBoostRegressor(**_kwargs(c)).fit(matrix(rt),rt.rating)
    with telemetry.measure('rating_eval','Рейтинг · baseline и метрики','ml'):
        telemetry.rows(len(re),'игр в test')
        exploded=rt.assign(genre=rt.genres.fillna('').map(genres)).explode('genre'); means=exploded.groupby('genre').rating.mean(); fallback=rt.rating.mean(); baseline=re.genres.fillna('').map(lambda text: float(np.mean([means.get(g,fallback) for g in genres(text)])) if genres(text) else fallback)
        metrics={'rating_baseline':regression(re.rating,baseline),'rating_model':regression(re.rating,np.clip(reg.predict(matrix(re)),0,1))}
    with telemetry.measure('rating_shap','Рейтинг · SHAP','ml'):
        telemetry.rows(min(200,len(re)),'игр для SHAP')
        _shap('rating',reg,re)
    with telemetry.measure('rating_save','Запись модели рейтинга','storage'):
        _save_task('rating', {'regressor':reg}, metrics)


@telemetry.measured('finalize','Сборка моделей и истории прогнозов','storage')
def finalize():
    c=config(); ART.mkdir(exist_ok=True,parents=True); REPORT.mkdir(exist_ok=True,parents=True)
    bundle={'config':c}; metrics={}
    for task in ('genres','hit','rating'):
        result=joblib.load(STAGING/f'{task}.joblib')
        if result['config']!=c:
            raise ValueError(f'Configuration changed since {task}; rerun training')
        bundle.update(result['models']); metrics.update(result['metrics'])
    # The API needs historical release and mature label events after raw data cleanup.
    columns=['release_date','label_available','developers','publishers','genres','rating','hit']
    history=pd.read_parquet(CORE/'history_games',columns=columns)
    if history.empty:
        raise ValueError('Cannot publish empty prediction history')
    telemetry.rows(len(history),'игр в истории')
    tmp_history=ART/'prediction_history.tmp.parquet'
    history.to_parquet(tmp_history,index=False)
    tmp_bundle=ART/'bundle.tmp.joblib'
    joblib.dump(bundle,tmp_bundle)
    tmp_history.replace(ART/'prediction_history.parquet')
    tmp_bundle.replace(ART/'bundle.joblib')
    (REPORT/'metrics.json').write_text(json.dumps(metrics,indent=2,default=float))


def main():
    train_genres(); train_hit(); train_rating(); finalize()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--task', choices=['all','genres','hit','rating','finalize'],default='all')
    task=parser.parse_args().task
    {'all':main,'genres':train_genres,'hit':train_hit,'rating':train_rating,'finalize':finalize}[task]()

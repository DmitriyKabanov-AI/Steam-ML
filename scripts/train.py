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
from utils.matrix import matrix,CATEGORICAL

def embedder(): return SentenceTransformer(config()['embedding_model'],device='cpu')
def genres(s): return [x.strip() for x in str(s).split(',') if x.strip()]
def genre_metrics(y,p,classes):
    return {'micro_f1':f1_score(y,p,average='micro',zero_division=0),'macro_f1':f1_score(y,p,average='macro',zero_division=0),'hamming_loss':hamming_loss(y,p),'per_genre_f1':dict(zip(classes,f1_score(y,p,average=None,zero_division=0).tolist()))}
def binary(y,p): return {'pr_auc':average_precision_score(y,p),'roc_auc':roc_auc_score(y,p),'f1':f1_score(y,p>=.5,zero_division=0),'brier':brier_score_loss(y,p)}
def regression(y,p): return {'mae':mean_absolute_error(y,p),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':r2_score(y,p)}
def main():
    c=config(); ART.mkdir(exist_ok=True,parents=True); REPORT.mkdir(exist_ok=True)
    df=pd.read_parquet(CORE/'features'); df['release_date']=pd.to_datetime(df.release_date); df['label_available']=pd.to_datetime(df.label_available)
    a,b=pd.Timestamp(c['train_end']),pd.Timestamp(c['valid_end'])
    # Purge labels not yet known at the next split boundary.
    tr=df[(df.release_date<a)&(df.label_available<a)]; va=df[(df.release_date>=a)&(df.release_date<b)&(df.label_available<b)]; te=df[df.release_date>=b]
    if any(len(x)<2 or x.hit.nunique()<2 for x in (tr,va,te)): raise ValueError('Insufficient mature classes in chronological splits; inspect coverage or use full mode')
    # Genre labels need no review maturity; use the complete catalog separately.
    cat=pd.read_parquet(CORE/'catalog'); cat.release_date=pd.to_datetime(cat.release_date)
    if c['mode']=='sample': cat=cat[cat.app_id.isin(df.app_id)]
    gt=cat[cat.release_date<a]; ge=cat[cat.release_date>=b]
    mlb=MultiLabelBinarizer(); yt=mlb.fit_transform(gt.genres.fillna('').map(genres)); ye=mlb.transform(ge.genres.fillna('').map(genres))
    tf=TfidfVectorizer(max_features=30000,ngram_range=(1,2),min_df=2); tx=tf.fit_transform(gt.description); ex=tf.transform(ge.description)
    base=OneVsRestClassifier(LogisticRegression(max_iter=500)).fit(tx,yt)
    enc=embedder(); et=enc.encode(gt.description.tolist(),normalize_embeddings=True,show_progress_bar=True); ee=enc.encode(ge.description.tolist(),normalize_embeddings=True,show_progress_bar=True)
    gm=OneVsRestClassifier(LogisticRegression(max_iter=500)).fit(et,yt)
    metrics={'genre_tfidf':genre_metrics(ye,base.predict(ex),mlb.classes_),'genre_embeddings':genre_metrics(ye,gm.predict(ee),mlb.classes_),'splits':{'train':len(tr),'calibration':len(va),'test':len(te),'calibration_start':str(va.release_date.min()),'calibration_end':str(va.release_date.max())},'hit_distribution':{'train_prevalence':float(tr.hit.mean()),'review_quantiles':{str(k):v for k,v in tr.n_reviews.quantile([.25,.5,.75,.9,.95,.99]).items()},'threshold_sensitivity':{str(n):float(((tr.n_reviews>=n)&(tr.n_positive/tr.n_reviews.clip(lower=1)>=c['hit_min_positive'])).mean()) for n in [100,500,1000]}}}
    kwargs=dict(iterations=400,depth=6,verbose=False,random_seed=c['seed'],thread_count=int(os.getenv('ML_THREADS','4')),cat_features=CATEGORICAL,allow_writing_files=False)
    clf=CatBoostClassifier(**kwargs).fit(matrix(tr),tr.hit)
    cal=LogisticRegression().fit(clf.predict(matrix(va),prediction_type='RawFormulaVal').reshape(-1,1),va.hit)
    p=cal.predict_proba(clf.predict(matrix(te),prediction_type='RawFormulaVal').reshape(-1,1))[:,1]
    metrics['hit_calibrated']=binary(te.hit,p); metrics['hit_uncalibrated']=binary(te.hit,clf.predict_proba(matrix(te))[:,1]); metrics['hit_baseline']=binary(te.hit,np.full(len(te),tr.hit.mean()))
    rt=tr.dropna(subset=['rating']); re=te.dropna(subset=['rating']); reg=CatBoostRegressor(**kwargs).fit(matrix(rt),rt.rating)
    exploded=rt.assign(genre=rt.genres.fillna('').map(genres)).explode('genre'); means=exploded.groupby('genre').rating.mean(); fallback=rt.rating.mean(); baseline=re.genres.fillna('').map(lambda text: float(np.mean([means.get(g,fallback) for g in genres(text)])) if genres(text) else fallback); metrics['rating_baseline']=regression(re.rating,baseline); metrics['rating_model']=regression(re.rating,np.clip(reg.predict(matrix(re)),0,1))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name,model,frame in [('hit',clf,te),('rating',reg,re)]:
        import shap
        from catboost import Pool
        x=matrix(frame.head(200)); raw_values=model.get_feature_importance(Pool(x,cat_features=CATEGORICAL),type='ShapValues'); values=shap.Explanation(values=raw_values[:,:-1],base_values=raw_values[:,-1],feature_names=list(x.columns)); shap.plots.bar(values,show=False); plt.tight_layout(); plt.savefig(REPORT/f'shap_{name}.png'); plt.close()
    joblib.dump({'classifier':clf,'calibrator':cal,'regressor':reg,'genre_model':gm,'genre_labels':mlb,'config':c},ART/'bundle.joblib')
    (REPORT/'metrics.json').write_text(json.dumps(metrics,indent=2,default=float))
if __name__=='__main__': main()

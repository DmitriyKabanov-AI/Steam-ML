"""Explicit allowlist; no outcome or popularity features."""
import pandas as pd
GROUPS=('developers','publishers','genres')
HISTORY=[f'{g}_{x}' for g in GROUPS for x in ('past','mean_rating','hit_rate','days_since','recent')]
CATEGORICAL=['genres','developers','publishers','categories','languages']
NUMERIC=['price','required_age','windows','mac','linux','release_year','release_month','description_length']+HISTORY
FEATURES=CATEGORICAL+NUMERIC

def matrix(df: pd.DataFrame) -> pd.DataFrame:
    x=df.copy()
    dates=pd.to_datetime(x['release_date'])
    x['release_year']=dates.dt.year
    x['release_month']=dates.dt.month
    x['description_length']=x['description'].fillna('').str.len()
    for k in CATEGORICAL: x[k]=x[k].fillna('').astype(str) if k in x else ''
    for k in NUMERIC: x[k]=pd.to_numeric(x[k],errors='coerce').astype(float) if k in x else float('nan')
    return x[FEATURES]

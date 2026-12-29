"""Build and query a CPU-friendly exact cosine index in ClickHouse."""
import pandas as pd
import shutil
from pathlib import Path
from utils.common import CORE, ART, client, config
from sentence_transformers import SentenceTransformer

def encoder():
    published=ART/'encoder'
    return SentenceTransformer(str(published) if (published/'modules.json').exists() else config()['embedding_model'],device='cpu')
def build():
    df=pd.read_parquet(CORE/'catalog'); ch=client()
    staged=ART/'training/encoder'
    if not (staged/'modules.json').exists(): raise RuntimeError('Trained text encoder is missing')
    enc=SentenceTransformer(str(staged),device='cpu')
    ch.command('DROP TABLE IF EXISTS marts.embeddings_stage'); ch.command('CREATE TABLE marts.embeddings_stage AS marts.embeddings')
    from utils.streaming import guard
    if df.empty: raise ValueError("Empty catalog")
    from utils import telemetry
    telemetry.rows(len(df),'игр в индексе')
    for start in range(0,len(df),256):
        guard()
        b=df.iloc[start:start+256]; vectors=enc.encode(b.description.tolist(),normalize_embeddings=True)
        ch.insert('marts.embeddings_stage',[(int(r.app_id),str(r.name),str(r.genres) if pd.notna(r.genres) else '',r.release_date,v.tolist()) for r,v in zip(b.itertuples(index=False),vectors)])
    # Keep the encoder as a serving artifact, independent of data/cache.
    next_encoder=ART/'encoder_next'; old_encoder=ART/'encoder_previous'; published=ART/'encoder'
    for p in (next_encoder,old_encoder):
        if p.exists(): shutil.rmtree(p)
    guard(256*1024**2); shutil.copytree(staged,next_encoder)
    if published.exists(): published.rename(old_encoder)
    try:
        next_encoder.rename(published)
        ch.command('EXCHANGE TABLES marts.embeddings AND marts.embeddings_stage')
    except BaseException:
        if published.exists(): shutil.rmtree(published)
        if old_encoder.exists(): old_encoder.rename(published)
        raise
    ch.command('DROP TABLE marts.embeddings_stage')
    if old_encoder.exists(): shutil.rmtree(old_encoder)
    ch.close()
def search(ch, vector, k=10, exclude=0):
    return ch.query('SELECT app_id,name,genres,release_date,1-cosineDistance(embedding,{v:Array(Float32)}) AS similarity FROM marts.embeddings WHERE app_id != {exclude:UInt64} ORDER BY similarity DESC LIMIT {k:UInt32}',parameters={'v':list(map(float,vector)),'k':k,'exclude':exclude}).named_results()

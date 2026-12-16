"""Build and query a CPU-friendly exact cosine index in ClickHouse."""
import pandas as pd
from utils.common import CORE, client, config
from sentence_transformers import SentenceTransformer

def encoder(): return SentenceTransformer(config()['embedding_model'],device='cpu')
def build():
    df=pd.read_parquet(CORE/'catalog'); ch=client(); enc=encoder()
    if config()['mode']=='sample': df=df[df.app_id.isin(pd.read_parquet(CORE/'features',columns=['app_id']).app_id)]
    ch.command('DROP TABLE IF EXISTS marts.embeddings_stage'); ch.command('CREATE TABLE marts.embeddings_stage AS marts.embeddings')
    for start in range(0,len(df),256):
        b=df.iloc[start:start+256]; vectors=enc.encode(b.description.tolist(),normalize_embeddings=True)
        ch.insert('marts.embeddings_stage',[(int(r.app_id),str(r.name),str(r.genres) if pd.notna(r.genres) else '',r.release_date,v.tolist()) for r,v in zip(b.itertuples(index=False),vectors)])
    ch.command('EXCHANGE TABLES marts.embeddings AND marts.embeddings_stage'); ch.command('DROP TABLE marts.embeddings_stage')
def search(ch, vector, k=10, exclude=0):
    return ch.query('SELECT app_id,name,genres,release_date,1-cosineDistance(embedding,{v:Array(Float32)}) AS similarity FROM marts.embeddings WHERE app_id != {exclude:UInt64} ORDER BY similarity DESC LIMIT {k:UInt32}',parameters={'v':list(map(float,vector)),'k':k,'exclude':exclude}).named_results()

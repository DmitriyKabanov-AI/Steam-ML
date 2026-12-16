"""Replace tables atomically, in bounded Arrow batches."""
import pyarrow.dataset as ds
from utils.common import ROOT,CORE,client

def main():
    ch=client()
    for sql in sorted((ROOT/'db/init').glob('*.sql')):
        for q in sql.read_text().split(';'):
            if q.strip(): ch.command(q)
    for table,path,cols in [('raw.reviews','reviews',['app_id','review_id','created','positive']),('core.games','games',['app_id','name','release_date','genres','developers','rating','hit','n_reviews'])]:
        stage=table+'_stage'; ch.command(f'DROP TABLE IF EXISTS {stage}'); ch.command(f'CREATE TABLE {stage} AS {table}')
        for batch in ds.dataset(CORE/path,format='parquet').to_batches(columns=cols,batch_size=20000):
            rows=[]
            for r in batch.to_pylist():
                if path=='reviews': r['review_id']=str(r['review_id'])
                else:
                    for k in ['name','genres','developers']: r[k]=r[k] or ''
                rows.append([r[k] for k in cols])
            if rows: ch.insert(stage,rows,column_names=cols)
        ch.command(f'EXCHANGE TABLES {table} AND {stage}'); ch.command(f'DROP TABLE {stage}')
if __name__=='__main__': main()

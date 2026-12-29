"""Publish compact serving tables only; never duplicate raw reviews in ClickHouse."""
import pyarrow.dataset as ds
from utils.common import ROOT,CORE,client
from utils.streaming import guard, MIB


from utils import telemetry

@telemetry.measured('load','Загрузка игр в ClickHouse','storage')
def main():
    guard(256*MIB); ch=client()
    try:
        for sql in sorted((ROOT/'db/init').glob('*.sql')):
            for q in sql.read_text().split(';'):
                if q.strip(): ch.command(q)
        table='core.games'; stage=table+'_stage'; cols=['app_id','name','release_date','genres','developers','rating','hit','n_reviews']
        ch.command(f'DROP TABLE IF EXISTS {stage}'); ch.command(f'CREATE TABLE {stage} AS {table}')
        n=0
        for batch in ds.dataset(CORE/'games',format='parquet').to_batches(columns=cols,batch_size=10000):
            guard(); rows=[]
            for r in batch.to_pylist():
                for k in ['name','genres','developers']: r[k]=r[k] or ''
                rows.append([r[k] for k in cols])
            if rows: ch.insert(stage,rows,column_names=cols); n+=len(rows)
        if not n: raise ValueError('Cannot publish empty core.games')
        ch.command(f'EXCHANGE TABLES {table} AND {stage}'); ch.command(f'DROP TABLE {stage}')
        telemetry.rows(n,'игр')
        print(f'Published {n:,} game-level rows. Raw reviews are not copied.',flush=True)
    finally: ch.close()
if __name__=='__main__': main()

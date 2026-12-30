"""Steam Launch Radar — ingest. Consolidated from: remote_zip(1), ingest(1)."""
from __future__ import annotations

import io
import os
import re
import socket
import time
from contextlib import contextmanager
from urllib.parse import urlparse
import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from scripts.common import RAW, REPORT, config, ALIASES, BUCKETS, FALLBACK, GIB, MIB, MANIFEST, PRIMARY, PRIMARY_MEMBER, STREAM, atomic_json, games_normalized, guard, q, resolve, review_normalized, spark_session
from scripts import telemetry

# --- remote_zip ---

@contextmanager
def ipv4_requests():
    from urllib3.util import connection as urllib3_connection
    original = urllib3_connection.allowed_gai_family
    urllib3_connection.allowed_gai_family = lambda: socket.AF_INET
    try:
        yield
    finally:
        urllib3_connection.allowed_gai_family = original

def signed_archive_url(dataset):
    import requests
    # The legacy API returns a redirect to the signed archive. Do not print it.
    username = os.environ.get('KAGGLE_USERNAME') or ''
    key = os.environ.get('KAGGLE_KEY') or ''
    if not username or not key:
        raise ValueError('Missing Kaggle credentials.')
    endpoint = 'https://www.kaggle.com/api/v1/datasets/download/' + dataset
    try:
        with requests.get(endpoint, auth=(username,key), stream=True,
                          allow_redirects=False, timeout=(15,60)) as response:
            if response.status_code not in (301,302,303,307,308):
                raise RuntimeError(f'Kaggle archive endpoint returned HTTP {response.status_code}; expected a redirect.')
            target = response.headers.get('Location','')
    except requests.RequestException as exc:
        raise RuntimeError(f'Kaggle connection failed: {type(exc).__name__}') from None
    u = urlparse(target)
    if u.scheme != 'https' or u.hostname != 'storage.googleapis.com':
        raise RuntimeError('Unexpected archive host; stopped without following the redirect.')
    return target


class RemoteZip(io.BufferedIOBase):
    """Seekable HTTP Range reader; one bounded block in RAM, no local ZIP."""
    def __init__(self, url, session, callback=lambda:None, block=16*MIB):
        super().__init__()
        if not isinstance(block, int) or not 1 <= block <= 128*MIB:
            raise ValueError("Invalid range block size")
        self.url, self.session, self.callback, self.block = url, session, callback, block
        self.pos, self.bytes_received, self.cache_start = 0, 0, -1
        self.cache, self.total, self.etag = b'', None, None
        self._fetch(0, 0)

    def _fetch(self, start, end):
        import requests
        for attempt in range(4):
            try:
                self.callback()
                headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
                if self.etag:
                    headers['If-Match'] = self.etag
                with self.session.get(self.url, headers=headers, stream=True,
                                      allow_redirects=False, timeout=(15,90)) as response:
                    if response.status_code in (408,429,500,502,503,504):
                        raise requests.ConnectionError(f'HTTP {response.status_code}')
                    if response.status_code != 206:
                        raise RuntimeError(f'Archive requires HTTP Range (206), received {response.status_code}. No full ZIP downloaded.')
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                    if not match or (int(match[1]), int(match[2])) != (start,end):
                        raise RuntimeError('Unexpected Content-Range; refusing incorrect archive bytes.')
                    total = int(match[3]); etag = response.headers.get('ETag')
                    if self.total is not None and total != self.total:
                        raise RuntimeError('Archive size changed during download.')
                    if self.etag and etag and etag != self.etag:
                        raise RuntimeError('Archive revision changed during download.')
                    if response.headers.get('Content-Encoding','identity').lower() != 'identity':
                        raise RuntimeError('Unexpected content encoding for range response.')
                    self.total, self.etag = total, etag or self.etag
                    buf = bytearray()
                    for part in response.iter_content(chunk_size=MIB):
                        buf.extend(part)
                        self.bytes_received += len(part)
                        self.callback()
                        if len(buf) > end-start+1:
                            raise RuntimeError('Range response exceeded requested size.')
                    if len(buf) != end-start+1:
                        raise requests.ConnectionError('Incomplete range response')
                    return bytes(buf)
            except requests.RequestException as exc:
                if attempt == 3:
                    raise RuntimeError(f'Archive range failed after 4 attempts: {type(exc).__name__}') from None
                print(f'Network retry {attempt+1}/3 ({type(exc).__name__})', flush=True)
                time.sleep(2**attempt)
        raise RuntimeError('Unreachable')

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        if whence not in (0,1,2): raise ValueError('Invalid whence')
        p = offset + (self.pos if whence==1 else self.total if whence==2 else 0)
        if p < 0: raise ValueError('Negative seek')
        self.pos = p
        return p
    def read(self, n=-1):
        remaining = max(0,self.total-self.pos)
        n = remaining if n is None or n < 0 else min(n,remaining)
        if n > 128*MIB:
            raise RuntimeError('Refusing unbounded archive read.')
        result = bytearray()
        while n:
            if not self.cache_start <= self.pos < self.cache_start+len(self.cache):
                start = self.pos//self.block*self.block
                self.cache = self._fetch(start,min(start+self.block,self.total)-1)
                self.cache_start = start
            offset = self.pos-self.cache_start
            take = min(n,len(self.cache)-offset)
            result.extend(self.cache[offset:offset+take]); self.pos += take; n -= take
        return bytes(result)

# --- ingest ---

# 4 parser batches, roughly 256 MiB uncompressed CSV per transient Parquet.
BLOCK = 64*MIB
BATCHES_PER_CHUNK = 4
SCAN_VERSION = 1
HF_REPO='FronkonGames/steam-games-dataset'


def fetch_games():
    from huggingface_hub import HfApi, hf_hub_download
    api=HfApi()
    pin=STREAM/'games_source.json'
    previous=json.loads(pin.read_text()) if pin.exists() else None
    requested_revision = config()['hf_revision']
    if previous and requested_revision and previous['games_revision'] != requested_revision:
        raise ValueError('Requested metadata revision differs from pinned checkpoints')
    local_revisions=[p.name for p in (RAW/'games').glob('*') if p.is_dir() and len(p.name)==40 and all(c in '0123456789abcdef' for c in p.name) and any(p.rglob('*.parquet'))]
    revision=(previous['games_revision'] if previous else (requested_revision or (local_revisions[0] if len(local_revisions)==1 else api.dataset_info(HF_REPO, revision='refs/convert/parquet').sha)))
    files=sorted(p for p in api.list_repo_files(HF_REPO,repo_type='dataset',revision=revision) if p.endswith('.parquet'))
    if not files: raise RuntimeError('No real game Parquet files found')
    if previous and previous['games_files']!=files: raise RuntimeError('Pinned game source changed')
    for index,p in enumerate(files,1):
        guard(512*MIB)
        print(f'PHASE: Games {index}/{len(files)}: {p}',flush=True)
        hf_hub_download(HF_REPO,p,repo_type='dataset',revision=revision,local_dir=RAW/'games'/revision)
    manifest={'games_revision':revision,'games_files':files}
    atomic_json(pin,manifest)
    return manifest


def profile_games(s, manifest):
    from pyspark import StorageLevel
    from pyspark.sql import functions as F
    df=s.read.parquet(*[str(RAW/'games'/manifest['games_revision']/p) for p in manifest['games_files']])
    counts=df.agg(F.count('*').alias('rows'),*[F.sum(F.when(q(c).isNull(),1).otherwise(0)).alias(f'n{i}') for i,c in enumerate(df.columns)]).first().asDict()
    g=games_normalized(df)
    quality=g.agg(F.min('release_date').alias('min'),F.max('release_date').alias('max'),F.sum(F.col('release_date').isNull().cast('int')).alias('invalid_date'),F.avg(F.when(F.col('snapshot_positive')+F.col('snapshot_negative')==0,1.0).when(F.col('snapshot_positive')+F.col('snapshot_negative')>0,0.0)).alias('zero_review_share')).first().asDict()
    release=g.select('app_id','release_date').filter('app_id > 0 AND release_date IS NOT NULL').distinct()
    conflicts=release.groupBy('app_id').count().filter('count > 1').limit(1).count()
    if conflicts: raise ValueError('Conflicting release dates for same AppID. Inspect metadata before joining.')
    release=release.dropDuplicates(['app_id']).persist(StorageLevel.MEMORY_AND_DISK)
    release.count()
    return {'rows':counts['rows'],'schema':df.schema.jsonValue(),'null_counts':{c:counts[f'n{i}'] for i,c in enumerate(df.columns)},'dates':quality},release


def inspect_chunk(s, path, mapping, release, main, destination):
    from pyspark import StorageLevel
    from pyspark.sql import functions as F
    df=s.read.parquet(str(path)).persist(StorageLevel.MEMORY_AND_DISK)
    normalized=None
    try:
        # Every field is read and profiled; no source-column projection before this step.
        expr=[F.count('*').alias('rows')]
        for i,col in enumerate(df.columns):
            expr.extend([F.sum(F.when(q(col).isNull(),1).otherwise(0)).alias(f'n{i}'),F.sum(F.coalesce(F.length(q(col)),F.lit(0)).cast('long')).alias(f'l{i}'),F.max(F.length(q(col))).alias(f'm{i}')])
        a=df.agg(*expr).first().asDict()
        report={'rows':a['rows'],'null_counts':{c:a[f'n{i}'] or 0 for i,c in enumerate(df.columns)},'total_chars':{c:a[f'l{i}'] or 0 for i,c in enumerate(df.columns)},'max_chars':{c:a[f'm{i}'] or 0 for i,c in enumerate(df.columns)}}
        normalized=review_normalized(df,mapping).persist(StorageLevel.MEMORY_AND_DISK)
        stat=normalized.agg(F.min('created').alias('min'),F.max('created').alias('max'),*[F.sum(F.col(k).isNull().cast('long')).alias(k) for k in ALIASES],F.sum(F.when(F.col('positive')==1,1).otherwise(0)).alias('positive_rows'),F.sum(F.when(F.col('positive')==0,1).otherwise(0)).alias('negative_rows')).first().asDict()
        report['review_stats']=stat
        report['years']={str(row['year']):row['count'] for row in normalized.groupBy(F.year('created').alias('year')).count().collect() if row['year'] is not None}
        if main:
            # Keep all potentially usable records (up to 365 days); dedup globally later.
            # No sample filtering and no dependency on the still-unverified collection cutoff.
            joined=normalized.filter('app_id > 0 AND review_id IS NOT NULL AND length(review_id)>0 AND created IS NOT NULL AND positive IS NOT NULL').join(F.broadcast(release),'app_id')
            window=joined.filter((F.col('created')>=F.col('release_date')) & (F.col('created')<F.date_add('release_date',365))).select('app_id','review_id','created','positive').withColumn('bucket',F.pmod('app_id',F.lit(BUCKETS)).cast('int'))
            # Small fixed partitions, bounded disk use; exact same game always lands in same bucket.
            guard(256*MIB)
            window.repartition(4,'bucket').write.partitionBy('bucket').mode('errorifexists').option('compression','zstd').parquet(str(destination))
            report['projected_rows']=sum(pq.ParquetFile(p).metadata.num_rows for p in destination.rglob('*.parquet'))
        else: report['projected_rows']=0
        return report
    finally:
        if normalized is not None: normalized.unpersist()
        df.unpersist()


def merge_profiles(parts, columns):
    out={'rows':0,'projected_rows':0,'null_counts':dict.fromkeys(columns,0),'total_chars':dict.fromkeys(columns,0),'max_chars':dict.fromkeys(columns,0),'years':{},'review_stats':{}}
    years=Counter(); lo=[]; hi=[]
    for p in parts:
        for k in ('rows','projected_rows'): out[k]+=p[k]
        for k in columns:
            out['null_counts'][k]+=p['null_counts'][k]; out['total_chars'][k]+=p['total_chars'][k]; out['max_chars'][k]=max(out['max_chars'][k],p['max_chars'][k])
        years.update(p['years']); stats=p['review_stats']
        if stats['min'] is not None: lo.append(str(stats['min']))
        if stats['max'] is not None: hi.append(str(stats['max']))
        for k,v in stats.items():
            if k not in ('min','max'): out['review_stats'][k]=out['review_stats'].get(k,0)+(v or 0)
    out['years']=dict(sorted(years.items())); out['review_stats'].update(min=min(lo) if lo else None,max=max(hi) if hi else None)
    return out


def scan_member(s, archive, info, remote, dataset, release, games_revision):
    main=dataset==PRIMARY and info.filename==PRIMARY_MEMBER
    print(f'PHASE: Streaming {dataset}/{info.filename}',flush=True)
    key=hashlib.sha256(f'{dataset}/{info.filename}'.encode()).hexdigest()[:20]
    base=STREAM/'members'/key; base.mkdir(parents=True,exist_ok=True)
    with archive.open(info) as raw, io.TextIOWrapper(raw,encoding='utf-8-sig',newline='') as text:
        columns=next(csv.reader(text))
    if not columns or len({c.lower() for c in columns})!=len(columns): raise ValueError(f'Ambiguous CSV header: {columns}')
    mapping={k:resolve(columns,v) for k,v in ALIASES.items()}
    print(f'Actual schema {dataset}/{info.filename}: {columns}; review mapping: {mapping}',flush=True)
    if main and not all(mapping.values()): raise ValueError('Primary schema incompatible: inspect actual fields above.')
    identity={'version':SCAN_VERSION,'dataset':dataset,'member':info.filename,'crc32':f'{info.CRC:08x}','csv_bytes':info.file_size,'compressed_bytes':info.compress_size,'games_revision':games_revision,'columns':columns,'mapping':mapping,'block':BLOCK,'batches_per_chunk':BATCHES_PER_CHUNK,'buckets':BUCKETS}
    idfile=base/'identity.json'
    if idfile.exists() and json.loads(idfile.read_text())!=identity: raise RuntimeError(f'Source or chunk policy changed for {info.filename}; existing checkpoints not reused. Move data/processed/stream after reviewing.')
    atomic_json(idfile,identity)
    done=base/'complete.json'
    if done.exists():
        result=json.loads(done.read_text())
        if result['identity']!=identity: raise RuntimeError('Completed identity mismatch')
        for i in range(result['chunks']):
            p=base/f'chunk-{i:06d}'
            if not (p/'stats.json').is_file() or (main and not (p/'projected'/'_SUCCESS').exists()): raise RuntimeError(f'Missing committed chunk {p.name}')
        print(f'PHASE: Verified completed member: {info.filename}; {result["rows"]:,} rows',flush=True)
        return result
    # An interrupted ZIP member must replay the decompression from its start. Existing
    # chunks are skipped after verifying Arrow row counts, so results never double-count.
    partial=base/'pending'
    if partial.exists(): shutil.rmtree(partial)
    started=time.monotonic(); raw_bytes=0; row_total=0; index=0; stats=[]; last=0.0; network0=remote.bytes_received
    old_callback=remote.callback
    def progress(force=False):
        nonlocal last
        free=guard(); now=time.monotonic()
        if not force and now-last<2: return
        last=now; sec=max(now-started,.001); speed=raw_bytes/sec
        eta=(info.file_size-raw_bytes)/speed/60 if speed else None
        percent=100*raw_bytes/info.file_size if info.file_size else 100
        print(f'PROGRESS: {info.filename} | CSV {raw_bytes/GIB:.3f}/{info.file_size/GIB:.3f} GiB ({percent:.2f}%) | committed rows {row_total:,} | chunks {index} | network {(remote.bytes_received-network0)/GIB:.3f} GiB | scan {speed/MIB:.2f} MiB/s | ETA {f"{eta:.1f} min" if eta is not None else "unknown"} | free {free/GIB:.2f} GiB',flush=True)
    remote.callback=progress
    class Counted(io.RawIOBase):
        def __init__(self,src): self.src=src
        def readable(self): return True
        def readinto(self,b):
            nonlocal raw_bytes
            data=self.src.read(len(b)); b[:len(data)]=data; raw_bytes+=len(data); progress(); return len(data)
    def commit(batches):
        nonlocal row_total,index
        n=sum(b.num_rows for b in batches); target=base/f'chunk-{index:06d}'
        if target.exists():
            p=json.loads((target/'stats.json').read_text())
            if p['rows']!=n or (main and not (target/'projected'/'_SUCCESS').exists()): raise RuntimeError('Checkpoint mismatch, refusing to double-count')
        else:
            guard(768*MIB)
            partial.mkdir()
            try:
                path=partial/'full.parquet'
                # Preserve all source columns and rows temporarily; not just label fields.
                with pq.ParquetWriter(path,batches[0].schema,compression='zstd',compression_level=3) as writer:
                    for batch in batches: writer.write_batch(batch)
                if pq.ParquetFile(path).metadata.num_rows!=n: raise RuntimeError('Parquet row mismatch')
                print(f'Spark processing chunk {index+1}: {n:,} full-column rows; transient Parquet {path.stat().st_size/MIB:.1f} MiB',flush=True)
                p=inspect_chunk(s,path,mapping,release,main,partial/'projected')
                if p['rows']!=n: raise RuntimeError('Spark row mismatch')
                path.unlink()
                atomic_json(partial/'stats.json',p)
                guard(); partial.rename(target)
            finally:
                if partial.exists(): shutil.rmtree(partial)
        stats.append(p); row_total+=n; index+=1; progress(True)
    try:
        with archive.open(info) as raw, io.BufferedReader(Counted(raw),buffer_size=MIB) as reader:
            with pa.PythonFile(reader,mode='r') as source:
                stream=pacsv.open_csv(source,read_options=pacsv.ReadOptions(block_size=BLOCK,use_threads=False),parse_options=pacsv.ParseOptions(newlines_in_values=True),convert_options=pacsv.ConvertOptions(column_types={c:pa.string() for c in columns},strings_can_be_null=True,null_values=[''],quoted_strings_can_be_null=True))
                if stream.schema.names!=columns: raise ValueError(f'Arrow header mismatch: {stream.schema.names}')
                batches=[]
                for batch in stream:
                    batches.append(batch)
                    if len(batches)==BATCHES_PER_CHUNK: commit(batches); batches=[]
                if batches: commit(batches)
                stream.close()
        if raw_bytes!=info.file_size or not row_total or len(list(base.glob('chunk-*')))!=index: raise RuntimeError('Incomplete member or unexpected checkpoint count')
        result=merge_profiles(stats,columns); result.update(identity=identity,key=key,chunks=index,crc_verified=True,all_rows_scanned=True)
        if result['rows']!=row_total: raise RuntimeError('Profile row mismatch')
        atomic_json(done,result); progress(True)
        return result
    finally: remote.callback=old_callback



@telemetry.measured('source_scan','Сканирование и профилирование источников','source')
def main():
    import requests
    c=config()
    if c['review_dataset']!=PRIMARY: raise ValueError('Primary training source must be kieranpoc/steam-reviews; other sources are profiled separately.')
    STREAM.mkdir(parents=True,exist_ok=True); REPORT.mkdir(parents=True,exist_ok=True)
    guard(768*MIB)
    # Do not silently include old incomplete full downloads; they are not used in this workflow.
    old=RAW/'reviews'
    if old.exists() and any(p.is_file() and p.suffix in ('.csv','.zip','.parquet','.gz') for p in old.rglob('*')):
        print('NOTICE: Old data/raw/reviews files are ignored, not deleted. If disk is low inspect them in Jupyter.',flush=True)
    games=fetch_games(); s=spark_session('Steam full source scan'); release=None
    try:
        game_profile,release=profile_games(s,games); results=[]
        for dataset in (PRIMARY,FALLBACK):
            print(f'PHASE: Requesting archive: {dataset}',flush=True)
            with ipv4_requests(), requests.Session() as session:
                with RemoteZip(signed_archive_url(dataset),session,callback=guard) as remote, zipfile.ZipFile(remote) as archive:
                    infos=[i for i in archive.infolist() if not i.is_dir() and i.filename.lower().endswith('.csv')]
                    if not infos or (dataset==PRIMARY and sum(i.filename==PRIMARY_MEMBER for i in infos)!=1): raise RuntimeError(f'Unexpected archive members: {archive.namelist()}')
                    if len({i.filename for i in infos})!=len(infos): raise RuntimeError('Duplicate CSV member names')
                    print(f'{dataset}: {len(infos)} CSV files; {sum(i.file_size for i in infos)/GIB:.3f} GiB uncompressed; ZIP {remote.total/GIB:.3f} GiB. Non-CSV members: {[i.filename for i in archive.infolist() if not i.is_dir() and i not in infos]}',flush=True)
                    for info in infos: results.append(scan_member(s,archive,info,remote,dataset,release,games['games_revision']))
        primary=next(p for p in results if p['identity']['dataset']==PRIMARY and p['identity']['member']==PRIMARY_MEMBER)
        profile={'games':game_profile,'games_dates':game_profile['dates'],'reviews':{'rows':primary['rows'],'schema':primary['identity']['columns'],'null_counts':primary['null_counts']},'review_dates':{'min':primary['review_stats']['min'],'max':primary['review_stats']['max']},'members':results,'scope':'Every CSV member of both sources; only main unfiltered CSV used for labels; totals across sources are not unique reviews. Empty CSV fields counted as null; all source columns read as strings.'}
        telemetry.rows(sum(x['rows'] for x in results),'строк профиля (включая ранее сохранённые; с пересечениями)')
        atomic_json(REPORT/'profile.json',profile)
        atomic_json(MANIFEST,{**games,'review_dataset':PRIMARY,'main_key':primary['key'],'members':[{'identity':r['identity'],'key':r['key'],'rows':r['rows'],'chunks':r['chunks']} for r in results],'complete':True})
        print(f'PHASE: All CSV members verified. Primary rows: {primary["rows"]:,}; all source rows (including overlap): {sum(x["rows"] for x in results):,}',flush=True)
    finally:
        if release is not None: release.unpersist()
        s.stop()

if __name__=='__main__': main()

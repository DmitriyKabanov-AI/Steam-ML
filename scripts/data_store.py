"""Steam Launch Radar — data_store. Consolidated from: search(1), load_clickhouse(1), publish(1)."""
from __future__ import annotations

import hashlib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import shutil
from scripts.common import CORE, ART, client, ROOT, REPORT, guard, MIB
from functools import lru_cache
import pyarrow.dataset as ds
from scripts import telemetry

# --- search ---

@lru_cache(maxsize=1)
def _encoder_cached(published, stamp):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(published), device="cpu", local_files_only=True)

def encoder():
    published = ART / "encoder"
    marker = published / "modules.json"
    if not marker.is_file():
        raise RuntimeError("Published local encoder missing")
    return _encoder_cached(published, max(marker.stat().st_mtime_ns, published.stat().st_mtime_ns))

def _encoder_id(path):
    # Reuse only vectors produced by exactly these weights and tokenizer files.
    digest = hashlib.sha256(b"normalized-v1")
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest.update(str(item.relative_to(path)).encode())
            with item.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def _load_cpu_encoder(path, threads):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(threads)
    return SentenceTransformer(str(path), device="cpu", local_files_only=True)


def _init_worker(path, threads):
    global _worker_encoder
    _worker_encoder = _load_cpu_encoder(path, threads)


def _encode_chunk(item):
    texts, batch = item
    return _worker_encoder.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)


def _encode_missing(texts, path, workers, threads, batch):
    if workers == 1:
        enc = _load_cpu_encoder(path, threads)
        return enc.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
    # Spawn before importing PyTorch in workers. Each process owns one model and
    # a bounded intra-op pool. map preserves input order across uneven chunks.
    size = batch * 8
    chunks = [(texts[i:i + size], batch) for i in range(0, len(texts), size)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker, initargs=(path, threads)) as pool:
        parts = []
        for i, part in enumerate(pool.map(_encode_chunk, chunks), 1):
            parts.append(part)
            if i % 10 == 0 or i == len(chunks):
                print(f"Encoded {min(i * size, len(texts)):,}/{len(texts):,} descriptions", flush=True)
    return np.concatenate(parts)


def catalog_vectors(frame, path, cache, *, save=False):
    """Match by app and text, even when Parquet order or search coverage changes."""
    if frame.empty or frame.app_id.isna().any() or frame.app_id.duplicated().any():
        raise ValueError("Expected unique catalog IDs")
    if not (path / "modules.json").is_file():
        raise RuntimeError("Trained text encoder is missing")
    texts = frame.description.fillna("").astype(str).tolist()
    keys = [hashlib.sha256(f"{int(app)}:{text}".encode()).hexdigest()
            for app, text in zip(frame.app_id, texts)]
    signature = _encoder_id(path)
    positions = {}
    if cache.is_file():
        try:
            with np.load(cache, allow_pickle=False) as data:
                if data["encoder"].item() == signature:
                    old = data["vectors"]
                    ids = data["keys"].tolist()
                    if (old.ndim == 2 and old.shape[0] == len(ids) and old.shape[1]
                            and np.isfinite(old).all() and len(set(ids)) == len(ids)):
                        positions = {key: i for i, key in enumerate(ids)}
        except (BadZipFile, ValueError, KeyError, OSError, EOFError, TypeError):
            print("Embedding cache unreadable, recomputing", flush=True)
    missing = [i for i, key in enumerate(keys) if key not in positions]
    reused = len(keys) - len(missing)
    budget = telemetry.ml_threads()
    batch = max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "64")))
    workers = min(budget, max(1, int(os.getenv("EMBEDDING_WORKERS", "1"))),
                  max(1, len(missing) // (8 * batch)))
    limit = telemetry.Resources().limit
    if limit:
        workers = min(workers, max(1, int(limit / (3 * 1024**3)) - 1))
    threads = budget // workers
    print(f"Vectors: {reused:,} reused, {len(missing):,} missing", flush=True)
    telemetry.encoding_stats(reused, len(missing), workers if missing else 0, threads if missing else 0, batch)
    if missing:
        fresh = np.asarray(_encode_missing([texts[i] for i in missing], path, workers, threads, batch),
                           dtype=np.float32)
        if fresh.ndim != 2 or fresh.shape[0] != len(missing) or not fresh.shape[1] or not np.isfinite(fresh).all():
            raise ValueError("Invalid encoder output")
        vectors = np.empty((len(keys), fresh.shape[1]), dtype=np.float32)
        vectors[missing] = fresh
    else:
        vectors = np.empty((len(keys), old.shape[1]), dtype=np.float32)
    if reused:
        keep = [i for i, key in enumerate(keys) if key in positions]
        vectors[keep] = old[[positions[keys[i]] for i in keep]]
    if save and missing:
        guard(vectors.nbytes + len(keys) * 256)
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, encoder=signature, keys=keys, vectors=vectors)
        tmp.replace(cache)
    return vectors


def build():
    df=pd.read_parquet(CORE/'catalog')
    staged=ART/'training/encoder'
    vectors = catalog_vectors(df, staged, staged.parent / "vectors.npz")
    ch=client()
    try:
        ch.command('DROP TABLE IF EXISTS marts.embeddings_stage'); ch.command('CREATE TABLE marts.embeddings_stage AS marts.embeddings')
        telemetry.rows(len(df),'игр в индексе')
        for start in range(0,len(df),1024):
            guard()
            b=df.iloc[start:start+1024]
            ch.insert('marts.embeddings_stage',[(int(r.app_id),str(r.name),str(r.genres) if pd.notna(r.genres) else '',r.release_date,v.tolist()) for r,v in zip(b.itertuples(index=False),vectors[start:start+1024])])
        count, unique = ch.query("SELECT count(), uniqExact(app_id) FROM marts.embeddings_stage").result_rows[0]
        if count != len(df) or unique != len(df):
            raise RuntimeError("Embedding staging count mismatch")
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
    finally:
        ch.close()


def _genre_list(genres) -> list[str]:
    """Accepts 'Action, Indie' or ['Action','Indie']; normalized lower-case tags."""
    if not genres:
        return []
    if isinstance(genres, str):
        genres = genres.split(',')
    return [str(x).strip().lower() for x in genres if str(x).strip()]


def _filters(date_from=None, date_to=None, genres=None, exclude=0):
    """Parameterized WHERE clauses for marts.embeddings (user input never interpolated)."""
    clauses = ["app_id != {exclude:UInt64}"]
    params = {"exclude": exclude}
    if date_from is not None:
        clauses.append("release_date >= {date_from:Date}")
        params["date_from"] = date_from
    if date_to is not None:
        clauses.append("release_date <= {date_to:Date}")
        params["date_to"] = date_to
    if date_from is not None and date_to is not None and date_from > date_to:
        from fastapi import HTTPException
        raise HTTPException(422, "Invalid date range")
    g = _genre_list(genres)
    if g:
        clauses.append(
            "arrayExists(x -> x IN {genres:Array(String)}, "
            "arrayMap(x -> lower(trim(x)), splitByChar(',', genres)))"
        )
        params["genres"] = g
    return clauses, params


def search(ch, vector, k=10, exclude=0, date_from=None, date_to=None, genres=None, min_similarity=None):
    """Semantic search over marts.embeddings with optional release-date/genre/similarity filters."""
    clauses, params = _filters(date_from, date_to, genres, exclude)
    params["v"] = list(map(float, vector))
    params["k"] = k
    if min_similarity is not None:
        clauses.append("(1 - cosineDistance(embedding, {v:Array(Float32)})) >= {min_sim:Float32}")
        params["min_sim"] = float(min_similarity)
    sql = (
        "SELECT app_id, name, genres, release_date, 1-cosineDistance(embedding,{v:Array(Float32)}) AS similarity "
        "FROM marts.embeddings WHERE " + " AND ".join(clauses) +
        " ORDER BY similarity DESC LIMIT {k:UInt32}"
    )
    return list(ch.query(sql, parameters=params).named_results())


def lookup_query(ch, q, k=10, date_from=None, date_to=None, genres=None):
    """Title lookup with the same optional filters as semantic search."""
    clauses, params = _filters(date_from, date_to, genres)
    clauses.append("positionCaseInsensitive(name, {q:String}) > 0")
    params["q"] = q
    params["k"] = k
    sql = (
        "SELECT app_id, name, genres, release_date FROM marts.embeddings WHERE " + " AND ".join(clauses) +
        " ORDER BY release_date DESC LIMIT {k:UInt32}"
    )
    return list(ch.query(sql, parameters=params).named_results())


def examples(ch, date_from=None, date_to=None, genres=None, seed=0, n=3):
    """Try-chips for the search page, derived from the currently filtered catalog.

    Returns genre-based query templates (top genres inside the selected date/genre
    range) plus a seeded sample of game names, so the UI refresh button gets new
    suggestions on every click. `seed` changes -> `cityHash64(name, seed)` reshuffles.
    """
    clauses, params = _filters(date_from, date_to, genres)
    params["seed"] = int(seed)
    params["n"] = int(n)
    where = " AND ".join(clauses)
    games = list(ch.query(
        "SELECT app_id, name, genres, release_date FROM marts.embeddings WHERE " + where +
        " ORDER BY cityHash64(name, {seed:UInt64}) LIMIT {n:UInt32}",
        parameters=params,
    ).named_results())
    top = list(ch.query(
        "SELECT g AS genre, count() AS c FROM (SELECT arrayJoin(arrayMap(x -> lower(trim(x)), splitByChar(',', genres))) AS g "
        "FROM marts.embeddings WHERE " + where + ") WHERE g != '' GROUP BY genre ORDER BY c DESC LIMIT {n:UInt32}",
        parameters=params,
    ).named_results())
    queries = [f"{str(t['genre']).capitalize()} game with crafting and exploration" for t in top]
    return {"queries": queries, "names": [g["name"] for g in games], "games": games}

# --- load_clickhouse ---

@telemetry.measured('load','Загрузка игр в ClickHouse','storage')
def load_clickhouse():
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
        count, unique = ch.query(f'SELECT count(), uniqExact(app_id) FROM {stage}').result_rows[0]
        if not n or count != n or unique != n: raise ValueError('Cannot publish empty or non-unique core.games')
        ch.command(f'EXCHANGE TABLES {table} AND {stage}'); ch.command(f'DROP TABLE {stage}')
        telemetry.rows(n,'игр')
        print(f'Published {n:,} game-level rows. Raw reviews are not copied.',flush=True)
    finally: ch.close()

# --- publish ---

@telemetry.measured('index','Векторный индекс и публикация','storage')
def publish_index():
    build()
    marker = REPORT / "steam_update.json"
    if marker.is_file():
        import json
        import joblib
        candidate = json.loads(marker.read_text(encoding="utf-8"))
        published = joblib.load(ART / "bundle.joblib")["config"]
        if published.get("review_snapshot") != candidate.get("asof"):
            marker.unlink()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("load", "publish"))
    {"load": load_clickhouse, "publish": publish_index}[parser.parse_args().stage]()

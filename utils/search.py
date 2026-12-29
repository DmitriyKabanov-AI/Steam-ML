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

"""Small persistent state for recurring Steam collection (not research datasets)."""
from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from utils.common import ROOT
from utils.streaming import MIB, guard, atomic_json

STATE = ROOT / 'data/steam_update_state'
BASELINE = STATE / 'legacy_baseline'
HORIZON_SECONDS = 90 * 86400
# Change this key if the API filters, time window or vote semantics change.
POLICY = 'steam_getappreviews_v1_all_languages_all_purchases_offtopic_included_90d_v1'


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def retain_baseline(work: Path) -> None:
    """Keep the original legacy labels and their metadata across research cleanup."""
    m = read_json(work / 'manifest.json')
    if m['full_rescan']:
        return
    if BASELINE.exists():
        saved = read_json(BASELINE / 'manifest.json')
        if saved['legacy_cutoff'] != m['legacy_cutoff'] or saved['horizon_days'] != m['horizon_days']:
            raise RuntimeError('Persistent legacy baseline has a different policy')
        if not all((BASELINE / x).exists() for x in ('labels', 'catalog')):
            raise RuntimeError('Persistent legacy baseline is incomplete')
        return
    labels = work / 'legacy_labels'
    catalog = work / 'all_catalog'
    if not labels.is_dir() or not catalog.is_dir():
        raise RuntimeError('Legacy baseline source missing; do not clean this workspace')
    guard(sum(p.stat().st_size for root in (labels,catalog) for p in root.rglob('*') if p.is_file()) + 64*MIB)
    STATE.mkdir(parents=True, exist_ok=True)
    tmp = STATE / 'legacy_baseline.tmp'
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(labels,tmp/'labels')
    shutil.copytree(catalog,tmp/'catalog')
    atomic_json(tmp/'manifest.json',{'legacy_cutoff':m['legacy_cutoff'],'horizon_days':m['horizon_days'],'saved_from':work.name})
    tmp.rename(BASELINE)
    print('Persistent compact legacy baseline saved.',flush=True)


def _cache():
    STATE.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(STATE/'closed_windows.sqlite',timeout=30)
    db.execute('PRAGMA synchronous=FULL')
    db.execute('''CREATE TABLE IF NOT EXISTS closed_windows(
        policy TEXT NOT NULL, app_id INTEGER NOT NULL, start_ts INTEGER NOT NULL,
        end_ts INTEGER NOT NULL, n_reviews INTEGER NOT NULL, n_positive INTEGER NOT NULL,
        observed_at TEXT NOT NULL, PRIMARY KEY(policy,app_id,start_ts,end_ts))''')
    db.commit()
    return db


def save_counts(work: Path) -> int:
    """Cache only successful, complete 90-day windows, never partial or failed ones."""
    if not (work/'counts.sqlite').is_file() or not (work/'probe.json').is_file():
        return 0
    if len(read_json(work/'probe.json').get('verified',[]))<2:
        return 0
    guard(16*MIB)
    with closing(_cache()) as db:
        db.execute('ATTACH DATABASE ? AS source', (str(work/'counts.sqlite'),))
        before = db.total_changes
        db.execute('''INSERT OR IGNORE INTO closed_windows
            SELECT ?,app_id,start_ts,end_ts,n_reviews,n_positive,observed_at
            FROM source.queue WHERE observed_at IS NOT NULL AND error IS NULL
            AND n_reviews>=0 AND n_positive BETWEEN 0 AND n_reviews
            AND end_ts-start_ts=?''', (POLICY,HORIZON_SECONDS))
        added = db.total_changes-before
        db.commit()
    return added


def reuse_counts(work: Path) -> int:
    """Use the same app/window/policy only. New and extended windows remain queued."""
    with closing(_cache()) as cache:
        cache.execute('ATTACH DATABASE ? AS target', (str(work/'counts.sqlite'),))
        before=cache.total_changes
        cache.execute('''UPDATE target.queue AS q SET
            (n_reviews,n_positive,observed_at,error) = (
                SELECT c.n_reviews,c.n_positive,c.observed_at,NULL
                FROM closed_windows c WHERE c.policy=? AND c.app_id=q.app_id
                AND c.start_ts=q.start_ts AND c.end_ts=q.end_ts)
            WHERE q.observed_at IS NULL AND q.end_ts-q.start_ts=? AND EXISTS (
                SELECT 1 FROM closed_windows c WHERE c.policy=? AND c.app_id=q.app_id
                AND c.start_ts=q.start_ts AND c.end_ts=q.end_ts)''', (POLICY,HORIZON_SECONDS,POLICY))
        changed=cache.total_changes-before
        cache.commit()
    return changed


def record_complete(work: Path) -> None:
    """A durable completion marker that survives notebook 11 cleanup."""
    m=read_json(work/'manifest.json')
    if not (work/'probe.json').is_file() or len(read_json(work/'probe.json').get('verified',[]))<2:
        return
    with closing(sqlite3.connect(work/'counts.sqlite')) as db:
        n,done=db.execute('SELECT count(*),count(observed_at) FROM queue').fetchone()
    if not n or n!=m['queue_games'] or done!=n:
        return
    dest=STATE/'last_collection.json'
    if dest.exists() and read_json(dest)['asof']>work.name:
        return
    atomic_json(dest,{'asof':work.name,'full_rescan':m['full_rescan'],'apps':n,
                      'completed_at':datetime.now(timezone.utc).isoformat()})

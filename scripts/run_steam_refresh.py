"""Steam Launch Radar — run_steam_refresh. Consolidated from: run_steam_refresh(1)."""
from __future__ import annotations

import argparse
import math
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from scripts import sync_steam_reviews as sync
from scripts.notebook_workflow import _lock
from scripts.steam_client import STATE, retain_baseline, save_counts, record_complete
from scripts.common import atomic_json, guard, MIB

# --- run_steam_refresh ---

SKIP = 99  # BashOperator skip_on_exit_code


def pending_workspaces():
    if not sync.BASE.exists():
        return []
    result=[]
    for path in sync.BASE.iterdir():
        if not path.is_dir():
            continue
        try:
            if date.fromisoformat(path.name).isoformat()!=path.name:
                continue
        except ValueError:
            continue
        if path.is_symlink():
            raise RuntimeError(f'Unsafe workspace: {path}')
        result.append(path)
    return sorted(result)


def queue_progress(work):
    with closing(sync.connect(work)) as db:
        return db.execute('SELECT count(*),count(observed_at) FROM queue').fetchone()


def refresh(asof='', *, scheduled_cutoff='', interval=1.2, full_rescan=False, force=False, min_age_days=45):
    if not math.isfinite(interval) or interval<1 or min_age_days<0:
        raise ValueError('Invalid refresh settings')
    yesterday=datetime.now(timezone.utc).date()-timedelta(days=1)
    requested=date.fromisoformat(asof or scheduled_cutoff or yesterday.isoformat())
    sync.paths(requested.isoformat())  # reject today and future
    with _lock():  # Same shared filesystem lock as notebooks 00–04, held for all stages.
        guard(128*MIB)
        last_path=STATE/'last_collection.json'
        last=sync.read(last_path) if last_path.exists() else {}
        pending=pending_workspaces()
        if len(pending)>1:
            raise RuntimeError('Several Steam workspaces exist. Finish/review them manually before scheduling another: '+', '.join(p.name for p in pending))
        if pending:
            work=pending[0]
            sync.paths(work.name)
            if asof and work.name!=asof:
                raise RuntimeError(f'Existing workspace {work.name}; finish it before starting {asof}.')
            if (work/'promotion.json').exists():
                journal=sync.read(work/'promotion.json')
                if journal['state']!='published':
                    raise RuntimeError(f'Publication recovery required: {work}/promotion.json')
                retain_baseline(work); save_counts(work); record_complete(work)
                print(f'Published {work.name}; verify publication and finish candidate cleanup before opening another workspace.',flush=True)
                return SKIP
            if (work/'manifest.json').exists():
                mode=sync.manifest(work)['full_rescan']
            elif (work/'schedule_request.json').exists():
                mode=sync.read(work/'schedule_request.json')['full_rescan']
            else:
                mode=full_rescan or bool(last.get('full_rescan'))
            if full_rescan and not mode:
                # A failed preflight may have only created the request marker. No data to mix.
                if not any((work/x).exists() for x in ('manifest.json','counts.sqlite','all_catalog','legacy_labels')):
                    mode=True
                    atomic_json(work/'schedule_request.json',{'asof':work.name,'full_rescan':mode})
                else:
                    raise RuntimeError('Existing workspace uses legacy labels; cannot change its source policy.')
            print(f'Resuming existing cutoff {work.name}; requested cutoff {requested}.',flush=True)
        else:
            if (sync.BASE/'stage_owner.json').exists():
                raise RuntimeError('Orphaned staging owner; resolve the earlier publication before collecting.')
            if last:
                age=(requested-date.fromisoformat(last['asof'])).days
                if age<=0 or (age<min_age_days and not force):
                    print(f'Data cutoff {last["asof"]} already current for this run (age {age} days).',flush=True)
                    return SKIP
            work=sync.paths(requested.isoformat())
            mode=full_rescan or bool(last.get('full_rescan'))
            atomic_json(work/'schedule_request.json',{'asof':work.name,'full_rescan':mode})
        print(f'Cutoff: {work.name}; full rescan policy: {mode}',flush=True)
        sync.prepare(work, mode)
        n,done=queue_progress(work)
        if not n or n!=sync.manifest(work)['queue_games']:
            raise RuntimeError('Queue count mismatch')
        if done==n and (work/'probe.json').exists():
            record_complete(work)
            print(f'Collection {work.name}: {n:,}/{n:,} already complete. Review candidate status with scripts.sync_steam_reviews; no new workspace created.',flush=True)
            return SKIP
        sync.probe(work, interval)  # real live checks; never bypass source semantics
        sync.collect(work, interval)
        n,done=queue_progress(work)
        if n!=done:
            raise RuntimeError(f'Collection incomplete: {done}/{n}')
        record_complete(work)
        sync.status(work)
        print(f'Data refresh complete. Use --asof {work.name} with scripts.sync_steam_reviews. Live models and tables are unchanged.',flush=True)
        return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asof',default='')
    parser.add_argument('--scheduled-cutoff',default='')
    parser.add_argument('--interval',type=float,default=1.2)
    parser.add_argument('--full-rescan',action='store_true')
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--min-age-days',type=int,default=45)
    args=parser.parse_args()
    return refresh(args.asof,scheduled_cutoff=args.scheduled_cutoff,interval=args.interval,
                   full_rescan=args.full_rescan,force=args.force,min_age_days=args.min_age_days)


if __name__=='__main__':
    raise SystemExit(main())

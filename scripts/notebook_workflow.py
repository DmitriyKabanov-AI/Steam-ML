"""Steam Launch Radar — notebook_workflow. Consolidated from: notebook_workflow(1)."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from contextlib import contextmanager
from datetime import date, datetime, timezone
from getpass import getpass
from pathlib import Path
from scripts.common import ART, CORE, RAW, REPORT, ROOT, client
from scripts import telemetry

# --- notebook_workflow ---

STATE = ROOT / 'spark-state' / 'notebook-run.json'
LOCK = STATE.with_suffix('.lock')
TELEMETRY = ROOT / 'spark-state' / 'compute-telemetry.json'
STAGES = ('ingest', 'profile', 'transform', 'load', 'genres', 'hit', 'rating', 'evaluate', 'publish', 'cleanup')


def configure_resources(*, spark=False, require_disk=True):
    """Apply CPU limits from this container, validate Spark heap and disk headroom.

    Model hyperparameters, source filters and split boundaries are not changed.
    RAM preflight is conservative; actual peaks depend on data and other kernels.
    """
    import math
    import re
    import shlex
    from scripts.common import GIB, MIB, guard, RESERVE

    resource = telemetry.Resources()
    _, _, used, free = resource.snapshot()
    cores = max(1, math.floor(resource.cores or os.cpu_count() or 1))
    limits = {}
    for key, default in (("ML_THREADS", 4), ("OMP_NUM_THREADS", 2),
                         ("OPENBLAS_NUM_THREADS", 2), ("MKL_NUM_THREADS", 2),
                         ("NUMEXPR_NUM_THREADS", 2)):
        configured = int(os.getenv(key, str(default)))
        if configured < 1:
            raise ValueError(f"{key} must be positive")
        limits[key] = str(min(configured, cores))
        os.environ[key] = limits[key]
    master = os.getenv("SPARK_MASTER", "local[4]")
    match = re.fullmatch(r"local\[(\*|\d+)(,\d+)?\]", master)
    if master == "local":
        master = "local[1]"
    elif match:
        workers = cores if match[1] == "*" else min(int(match[1]), cores)
        if workers < 1:
            raise ValueError("Spark needs at least one local worker")
        master = f"local[{workers}{match[2] or ''}]"
    os.environ["SPARK_MASTER"] = master
    if spark and resource.limit is not None:
        tokens = shlex.split(os.getenv("PYSPARK_SUBMIT_ARGS", ""))
        heap = None
        for i, token in enumerate(tokens):
            if token == "--driver-memory" and i + 1 < len(tokens):
                heap = tokens[i + 1]
            elif token.startswith("--driver-memory="):
                heap = token.split("=", 1)[1]
        if heap is not None:
            m = re.fullmatch(r"(\d+)([kKmMgGtT])", heap)
            if not m:
                raise ValueError(f"Cannot safely parse configured Spark driver memory: {heap}")
            units = {"k": 1024, "m": MIB, "g": GIB, "t": 1024 * GIB}
            driver = int(m[1]) * units[m[2].lower()]
            if driver + int(1.5 * GIB) > resource.limit:
                raise RuntimeError(
                    f"Spark driver {heap} leaves less than 1.5 GiB for Python/JVM/container overhead. "
                    "Adjust SPARK_DRIVER_MEMORY to fit the current notebook limit."
                )
    if require_disk:
        free = guard(128 * MIB)
    def gib(value):
        return round(value / GIB, 2) if value is not None else None
    facts = dict(cpu_quota=resource.cores, cpu_workers=cores,
                 ram_limit_gib=gib(resource.limit), ram_used_gib=gib(used),
                 disk_free_gib=gib(free), disk_reserve_gib=gib(RESERVE),
                 spark_master=master, ml_threads=int(limits["ML_THREADS"]))
    print(facts)
    return facts


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read():
    if not STATE.exists():
        raise RuntimeError('Open 00_download_data.ipynb and start a run first.')
    return json.loads(STATE.read_text())


def _write(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temp = STATE.with_suffix('.tmp')
    temp.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    temp.replace(STATE)


@contextmanager
def _lock():
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another notebook stage is running. Stop it or wait for completion.') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def status():
    """Return non-secret settings and status for the current notebook run."""
    return _read()


def start(mode='sample'):
    if mode not in ('sample', 'full'):
        raise ValueError('Mode must be sample or full')
    with _lock():
        _write({'created': _now(), 'mode': mode, 'snapshot': None, 'coverage': False, 'completed': [], 'last_error': None})
    print(f'New notebook run: {mode}. Existing serving models are not removed.')


def set_review_policy(snapshot, coverage=False, train_end=None, valid_end=None):
    """Explicitly record a verified collection cutoff, not the latest review date."""
    snapshot = date.fromisoformat(snapshot).isoformat()
    if date.fromisoformat(snapshot) > date.today():
        raise ValueError('Snapshot cannot be in the future')
    if train_end is not None: train_end=date.fromisoformat(train_end).isoformat()
    if valid_end is not None: valid_end=date.fromisoformat(valid_end).isoformat()
    if train_end and valid_end and train_end>=valid_end: raise ValueError('Invalid split order')
    if not isinstance(coverage, bool):
        raise TypeError('Coverage must be a boolean')
    with _lock():
        state = _read()
        if 'profile' not in state['completed']:
            raise RuntimeError('Profile the sources first.')
        if (state['snapshot'], state['coverage'],state.get('train_end'),state.get('valid_end')) != (snapshot, coverage,train_end,valid_end):
            state.update(snapshot=snapshot, coverage=coverage, train_end=train_end,valid_end=valid_end,completed=state['completed'][:2])
            _write(state)
    print(f'Cutoff: {snapshot}; complete review coverage: {coverage}')


def _env(state):
    env = os.environ.copy()
    env.update(RADAR_MODE=state['mode'], REVIEW_SNAPSHOT=state['snapshot'] or '',
               COMPLETE_REVIEW_COVERAGE=str(state['coverage']).lower(), PYTHONUNBUFFERED='1')
    for key in ('train_end','valid_end'):
        if state.get(key): env['RADAR_'+key.upper()]=state[key]
    scratch = ROOT / 'spark-state' / 'notebook-tmp'
    scratch.mkdir(parents=True, exist_ok=True)
    env['SPARK_LOCAL_DIRS'] = str(scratch)
    return env


def _effective_config_hash(state):
    from scripts.common import config
    c = config()
    c.update(mode=state["mode"], review_snapshot=state["snapshot"] or "",
             complete_review_coverage=state["coverage"])
    for key in ("train_end", "valid_end"):
        if state.get(key):
            c[key] = state[key]
    return hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()


def _config_hash():
    path = Path(os.getenv('RADAR_CONFIG', str(ROOT/'config/default.yaml')))
    if not path.is_absolute():
        path = ROOT/path
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stream_download(proc):
    """Keep a single live output panel for carriage-return progress bars.

    Also report local file sizes during silent network waits or extraction.
    Disk size includes existing files and partial/cache files; it is not a
    measure of network transfer. No fabricated total or ETA is calculated.
    """
    import codecs
    import html
    import queue
    import re
    import threading
    import time

    from IPython.display import HTML, display

    messages = queue.Queue()
    end = object()

    def read_output():
        decoder = codecs.getincrementaldecoder(proc.stdout.encoding or 'utf-8')(errors='replace')
        pending = ''
        try:
            # TextIO universal-newline handling waits after a bare CR. Read
            # bytes directly so progress refreshes even during silent periods.
            while chunk := proc.stdout.buffer.read1(65536):
                parts = re.split(r'[\r\n]', pending + decoder.decode(chunk))
                pending = parts.pop()
                for line in parts:
                    if line:
                        messages.put(line)
            pending += decoder.decode(b'', final=True)
            if pending:
                messages.put(pending)
        finally:
            messages.put(end)

    threading.Thread(target=read_output, daemon=True).start()
    started = time.monotonic()
    last_update = 0.0
    phase = 'Connecting to the data sources...'
    progress = ''
    note = ''
    last_output = started
    panel = display(HTML('<pre>Starting download...</pre>'), display_id=True)

    def local_bytes(path):
        total = 0
        for folder, _, names in os.walk(path):
            for name in names:
                try:
                    total += (Path(folder) / name).stat().st_size
                except OSError:
                    # A temporary file may disappear during rename or extraction.
                    pass
        return total

    def refresh():
        elapsed = int(time.monotonic() - started)
        quiet = int(time.monotonic() - last_output)
        games = local_bytes(RAW / 'games') / 1024**3
        reviews = local_bytes(RAW / 'reviews') / 1024**3
        stream = local_bytes(CORE / 'stream') / 1024**3
        free = shutil.disk_usage(ROOT).free / 1024**3
        lines = [phase, progress or 'Transfer total / speed / ETA: waiting for source output',
                 note, '', f'Local games: {games:.3f} GiB | old reviews: {reviews:.3f} GiB | stream checkpoints/Parquet: {stream:.3f} GiB',
                 f'Free disk: {free:.2f} GiB | elapsed: {elapsed}s | last source output: {quiet}s ago',
                 'Local sizes include existing and partial files, not just network bytes.',
                 'During Spark processing, decompression or network waits the byte counter may not change.']
        panel.update(HTML('<pre style="white-space:pre-wrap">' + html.escape('\n'.join(lines)) + '</pre>'))

    refresh()
    last_update = time.monotonic()
    while True:
        try:
            item = messages.get(timeout=0.5)
        except queue.Empty:
            item = None
        if item is end:
            break
        if item:
            last_output = time.monotonic()
            if item.startswith('PHASE:'):
                phase = item.removeprefix('PHASE:').strip()
                progress = ''
                note = ''
                print(item, flush=True)
            elif item.startswith('PROGRESS:'):
                progress=item.removeprefix('PROGRESS:').strip()
            elif re.search(r'\d{1,3}%\s*\|', item) or ('it/s' in item and '|' in item):
                progress = item
                if re.search(r'100%\s*\|', item):
                    print(item, flush=True)
            else:
                note = item
                print(item, flush=True)
        if time.monotonic() - last_update >= 1.0:
            refresh()
            last_update = time.monotonic()
    refresh()


def _call(module, args, env):
    # Each stage gets its own process. Spark JVM and ML memory are released on exit.
    command = [sys.executable, '-u', '-m', module, *args]
    proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors='replace',
                            bufsize=1, start_new_session=True)
    import threading
    from scripts.common import RESERVE, MIB
    stopped=threading.Event(); disk_error=[]
    def monitor():
        while not stopped.wait(.5):
            if shutil.disk_usage(ROOT).free < RESERVE + 128*MIB:
                disk_error.append(True)
                try: os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError: pass
                if not stopped.wait(5):
                    try: os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                return
    watcher=threading.Thread(target=monitor,daemon=True); watcher.start()
    try:
        if module == 'scripts.ingest':
            from IPython import get_ipython
            shell = get_ipython()
            if shell is not None and getattr(shell, 'kernel', None) is not None:
                _stream_download(proc)
            else:
                for line in proc.stdout:
                    print(line, end='', flush=True)
        else:
            for line in proc.stdout:
                print(line, end='', flush=True)
        code = proc.wait()
        if disk_error:
            raise RuntimeError('Disk safety guard stopped the stage near the 5 GiB reserve. Committed chunks retained; rerun after freeing space.')
        if code:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        raise
    finally:
        stopped.set(); watcher.join(timeout=1)
        proc.stdout.close()


def run(stage):
    if stage not in STAGES[:-1]:
        raise ValueError('Unknown stage; cleanup is a separate explicit operation')
    index = STAGES.index(stage)
    with _lock():
        state = _read()
        if 'cleanup' in state['completed'] and stage != 'ingest':
            raise RuntimeError('Datasets were cleaned. Start again from notebook 00.')
        if not all(s in state['completed'] for s in STAGES[:index]):
            raise RuntimeError(f'Complete previous stages first: {STAGES[:index]}')
        if index >= 2 and not state['snapshot']:
            raise ValueError('Verify the review collection cutoff in 01_data_preparation.ipynb first.')
        if index > STAGES.index('transform') and (state.get('config_sha256') != _config_hash() or
                (state.get('effective_config_sha256') is not None and state['effective_config_sha256'] != _effective_config_hash(state))):
            raise RuntimeError('Configuration changed after transform. Repeat 01_data_preparation.ipynb before training.')
        state['completed'] = [s for s in state['completed'] if STAGES.index(s) < index]
        state['last_error'] = None
        _write(state)
        env = _env(state)
        run_id = hashlib.sha256(state['created'].encode()).hexdigest()[:12]
        telemetry.reset(TELEMETRY, run_id, (*STAGES[index:], "analytics"))
        env.update(RADAR_TELEMETRY_FILE=str(TELEMETRY), RADAR_TELEMETRY_RUN=run_id, RADAR_TELEMETRY_GROUP=stage)
        if stage == 'ingest':
            if not env.get('KAGGLE_USERNAME'):
                env['KAGGLE_USERNAME'] = input('Kaggle username: ').strip()
            if not env.get('KAGGLE_KEY'):
                env['KAGGLE_KEY'] = getpass('Kaggle API key (hidden): ').strip()
            if not env['KAGGLE_USERNAME'] or not env['KAGGLE_KEY']:
                raise ValueError('Supply Kaggle credentials.')
        commands = {
            'ingest': [('scripts.ingest', [])],
            'profile': [('scripts.transform', ['--profile-only'])],
            'transform': [('scripts.transform', ['--skip-profile'])],
            'load': [('scripts.data_store', ['load'])],
            'genres': [('scripts.train', ['--task','genres'])],
            'hit': [('scripts.train', ['--task','hit'])],
            'rating': [('scripts.train', ['--task','rating'])],
            'evaluate': [('scripts.train', ['--task','finalize']), ('scripts.train', ['--task','evaluate'])],
            'publish': [('scripts.data_store', ['publish'])],
        }
        try:
            if stage == "genres":
                # Notebook 02 can resume a prepared dataset from before the row counter existed.
                # Remeasure the actual verification in place, without rerunning Spark or ingest.
                from scripts.common import MANIFEST
                if MANIFEST.is_file():
                    profile_env = dict(env, RADAR_TELEMETRY_GROUP="profile")
                    _call("scripts.transform", ["--profile-only"], profile_env)
            for module, args in commands[stage]:
                _call(module, args, env)
        except BaseException as exc:
            state['last_error'] = {'stage': stage, 'type': type(exc).__name__, 'at': _now()}
            _write(state)
            raise
        if stage == 'publish':
            telemetry.publish(REPORT/'metrics.json', TELEMETRY, run_id, STAGES[:-1])
        if stage == 'transform':
            state['config_sha256'] = _config_hash()
            state['effective_config_sha256'] = _effective_config_hash(state)
        state['completed'].append(stage)
        state['updated'] = _now()
        _write(state)
    print(f'Completed: {stage}')


def _size(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink()) if path.exists() else 0


def _cleanup_paths():
    paths=[RAW, CORE, ROOT/'data/cache', ROOT/'spark-state/notebook-tmp', ART/'training', ART/'encoder_next', ART/'encoder_previous']
    # Legacy Spark spill folders from the earlier project version, never state/lock files.
    for pattern in ('blockmgr-*','spark-*'):
        paths.extend(p for p in (ROOT/'spark-state').glob(pattern) if p.is_dir())
    return paths


def cleanup_preview():
    sizes = {str(p.relative_to(ROOT)): _size(p) for p in _cleanup_paths()}
    return {name: {'bytes': n, 'GiB': round(n / 1024**3, 3)} for name,n in sizes.items()}


def serving_check():
    import requests
    base=os.getenv('RADAR_API_URL','http://api:8000').rstrip('/')
    health=requests.get(base+'/health',timeout=30); health.raise_for_status()
    if not all(health.json().get(k) for k in ('model_ready','prediction_history_ready','local_encoder_ready')):
        raise RuntimeError('Restart API with updated code and publish all artifacts first.')
    response=requests.post(base+'/predict',json={'description':'Exploration and crafting game','genres':'Adventure','price':19.99,'release_date':date.today().isoformat()},timeout=180); response.raise_for_status()
    response=requests.get(base+'/search',params={'q':'crafting exploration','k':1},timeout=180); response.raise_for_status()
    if not response.json(): raise RuntimeError('Empty search results')
    for endpoint in ('/trends','/developers'):
        response=requests.get(base+endpoint,timeout=60); response.raise_for_status()
    return health.json()


def cleanup(confirm='', *, require_analytics=False, allow_future_full_rescan=False):
    """Keep only serving weights, compact history, reports and ClickHouse serving tables."""
    if confirm != 'DELETE DATASETS': raise ValueError('Explicit confirmation required.')
    with _lock():
        state=_read()
        if 'cleanup' in state['completed']:
            print('Already cleaned.'); return
        if not all(s in state['completed'] for s in STAGES[:-1]):
            raise RuntimeError('Complete the entire workflow before deleting datasets.')
        if require_analytics:
            from scripts.analytics import require_notebooks_complete
            from scripts.run_steam_refresh import pending_workspaces
            from scripts.steam_client import BASELINE
            require_notebooks_complete()
            for workspace in pending_workspaces():
                journal = workspace / 'promotion.json'
                if not journal.is_file() or json.loads(journal.read_text(encoding='utf-8')).get('state') != 'published':
                    raise RuntimeError(f'Finish/review the Steam candidate {workspace.name} before historical cleanup.')
            baseline_ready = (BASELINE / "manifest.json").is_file() and all(
                (BASELINE / name).is_dir() for name in ("labels", "catalog"))
            if not baseline_ready and not allow_future_full_rescan:
                raise RuntimeError(
                    'Persistent legacy baseline is missing. Cleanup would require a future explicit '
                    'Steam full rescan. Keep the datasets, finish the Steam refresh, or explicitly '
                    'allow_future_full_rescan=True after reviewing this consequence.'
                )
        for path in (ART/'bundle.joblib',ART/'prediction_history.parquet',ART/'encoder/modules.json',REPORT/'metrics.json',REPORT/'metrics.md',REPORT/'profile.json',REPORT/'review_dedup.json'):
            if not path.is_file() or path.stat().st_size==0: raise RuntimeError(f'Missing artifact: {path}')
        import pyarrow.parquet as pq
        if pq.ParquetFile(ART/'prediction_history.parquet').metadata.num_rows==0: raise RuntimeError('Empty prediction history')
        ch=client()
        try:
            for table in ('core.games','marts.embeddings'):
                if not ch.query(f'SELECT count() FROM {table}').result_rows[0][0]: raise RuntimeError(f'Empty serving table: {table}')
            serving_check()
            paths=_cleanup_paths()
            for p in paths:
                if p.is_symlink() or p.resolve()!=p.absolute() or not p.resolve().is_relative_to(ROOT.resolve()): raise RuntimeError(f'Unsafe cleanup path: {p}')
            before=cleanup_preview(); before_free=shutil.disk_usage(ROOT).free
            # Only legacy raw review rows and stage tables are redundant; keep core/marts serving tables.
            ch.command('TRUNCATE TABLE IF EXISTS raw.reviews SYNC')
            for table in ('raw.reviews_stage','core.games_stage','marts.embeddings_stage'):
                ch.command(f'DROP TABLE IF EXISTS {table} SYNC')
            for p in paths:
                if p.exists(): shutil.rmtree(p)
            for p in (RAW, CORE):
                p.mkdir(parents=True,exist_ok=True); (p/'.gitkeep').touch()
            serving_check()
            state['completed'].append('cleanup')
            state['cleanup']={'at':_now(),'removed':before,'free_before':before_free,'free_after':shutil.disk_usage(ROOT).free,'raw_reviews_remaining':ch.query('SELECT count() FROM raw.reviews').result_rows[0][0]}
            _write(state)
        finally: ch.close()
    print('Research data and raw ClickHouse rows removed. Serving checks passed before and after cleanup.')
    return state['cleanup']


def settings():
    """Effective research settings even when Jupyter's inherited .env is sample."""
    from scripts.common import config
    state=_read(); c=config(); c.update(mode=state['mode'],review_snapshot=state['snapshot'],complete_review_coverage=state['coverage'])
    for key in ('train_end','valid_end'):
        if state.get(key): c[key]=state[key]
    return c


def ensure_run(mode='full'):
    """Resume the current source checkpoints; only reset downstream stages on a new run."""
    if not STATE.exists(): start(mode); return
    state=status()
    if state.get('mode')!=mode or 'cleanup' in state.get('completed',[]): start(mode)
    else: print(f'Resuming {mode}; committed source chunks are reused.')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=STAGES[:-1]); args=p.parse_args()
    if args.stage=='ingest':
        start(os.getenv('RADAR_MODE','sample'))
    if args.stage=='transform':
        cutoff=os.getenv('REVIEW_SNAPSHOT')
        if not cutoff: raise ValueError('Airflow requires explicitly verified REVIEW_SNAPSHOT; otherwise use 01_data_preparation.ipynb.')
        set_review_policy(cutoff,os.getenv('COMPLETE_REVIEW_COVERAGE','false').lower()=='true',os.getenv('RADAR_TRAIN_END') or None,os.getenv('RADAR_VALID_END') or None)
    run(args.stage)

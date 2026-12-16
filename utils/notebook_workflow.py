"""Run the existing pipeline from Jupyter with persistent stage status and safe cleanup."""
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

from utils.common import ART, CORE, RAW, REPORT, ROOT, client

STATE = ROOT / 'spark-state' / 'notebook-run.json'
LOCK = STATE.with_suffix('.lock')
STAGES = ('ingest', 'profile', 'transform', 'load', 'genres', 'hit', 'rating', 'evaluate', 'publish', 'cleanup')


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


def set_review_policy(snapshot, coverage=False):
    """Explicitly record a verified collection cutoff, not the latest review date."""
    snapshot = date.fromisoformat(snapshot).isoformat()
    if date.fromisoformat(snapshot) > date.today():
        raise ValueError('Snapshot cannot be in the future')
    if not isinstance(coverage, bool):
        raise TypeError('Coverage must be a boolean')
    with _lock():
        state = _read()
        if 'profile' not in state['completed']:
            raise RuntimeError('Profile the sources first.')
        if (state['snapshot'], state['coverage']) != (snapshot, coverage):
            state.update(snapshot=snapshot, coverage=coverage, completed=state['completed'][:2])
            _write(state)
    print(f'Cutoff: {snapshot}; complete review coverage: {coverage}')


def _env(state):
    env = os.environ.copy()
    env.update(RADAR_MODE=state['mode'], REVIEW_SNAPSHOT=state['snapshot'] or '',
               COMPLETE_REVIEW_COVERAGE=str(state['coverage']).lower(), PYTHONUNBUFFERED='1')
    scratch = ROOT / 'spark-state' / 'notebook-tmp'
    scratch.mkdir(parents=True, exist_ok=True)
    env['SPARK_LOCAL_DIRS'] = str(scratch)
    return env


def _config_hash():
    path = Path(os.getenv('RADAR_CONFIG', str(ROOT/'utils/default.yaml')))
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
        free = shutil.disk_usage(ROOT).free / 1024**3
        lines = [phase, progress or 'Transfer total / speed / ETA: waiting for source output',
                 note, '', f'Local games: {games:.3f} GiB | local reviews: {reviews:.3f} GiB',
                 f'Free disk: {free:.2f} GiB | elapsed: {elapsed}s | last source output: {quiet}s ago',
                 'Local sizes include existing and partial files, not just network bytes.',
                 'During extraction or network waits the native transfer bar may not change.']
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
            raise ValueError('Verify the review collection cutoff in notebook 02 first.')
        if index > STAGES.index('transform') and state.get('config_sha256') != _config_hash():
            raise RuntimeError('Configuration changed after transform. Repeat notebook 02 before training.')
        state['completed'] = [s for s in state['completed'] if STAGES.index(s) < index]
        state['last_error'] = None
        _write(state)
        env = _env(state)
        if stage == 'ingest':
            reviews = RAW / 'reviews'
            existing = any(p.is_file() and p.name.endswith(('.csv','.csv.gz','.parquet')) for p in reviews.rglob('*'))
            if not existing:
                if not env.get('KAGGLE_USERNAME'):
                    env['KAGGLE_USERNAME'] = input('Kaggle username: ').strip()
                if not env.get('KAGGLE_KEY'):
                    env['KAGGLE_KEY'] = getpass('Kaggle API key (hidden): ').strip()
                if not env['KAGGLE_USERNAME'] or not env['KAGGLE_KEY']:
                    raise ValueError('Supply Kaggle credentials or put the real review files in data/raw/reviews.')
        commands = {
            'ingest': [('scripts.ingest', [])],
            'profile': [('scripts.transform', ['--profile-only'])],
            'transform': [('scripts.transform', ['--skip-profile'])],
            'load': [('scripts.load_clickhouse', [])],
            'genres': [('scripts.train', ['--task','genres'])],
            'hit': [('scripts.train', ['--task','hit'])],
            'rating': [('scripts.train', ['--task','rating'])],
            'evaluate': [('scripts.train', ['--task','finalize']), ('scripts.evaluate', [])],
            'publish': [('scripts.publish', [])],
        }
        try:
            for module, args in commands[stage]:
                _call(module, args, env)
        except BaseException as exc:
            state['last_error'] = {'stage': stage, 'type': type(exc).__name__, 'at': _now()}
            _write(state)
            raise
        if stage == 'transform':
            state['config_sha256'] = _config_hash()
        state['completed'].append(stage)
        state['updated'] = _now()
        _write(state)
    print(f'Completed: {stage}')


def _size(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink()) if path.exists() else 0


def cleanup_preview():
    sizes = {str(p.relative_to(ROOT)): _size(p) for p in (RAW, CORE, ROOT/'spark-state/notebook-tmp', ART/'training')}
    return {name: {'bytes': n, 'GiB': round(n / 1024**3, 3)} for name,n in sizes.items()}


def cleanup(confirm=''):
    """Remove local research datasets, not published models, ClickHouse or encoder cache."""
    if confirm != 'DELETE DATASETS':
        raise ValueError('Preview first and explicitly set DELETE DATASETS to confirm.')
    with _lock():
        state = _read()
        if 'cleanup' in state['completed']:
            print('Already cleaned.'); return
        if not all(s in state['completed'] for s in STAGES[:-1]):
            raise RuntimeError('Finish all notebooks, including publication, before cleanup.')
        for path in (ART/'bundle.joblib', ART/'prediction_history.parquet', REPORT/'metrics.json', REPORT/'metrics.md'):
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f'Publication is incomplete: {path.name}')
        import pyarrow.parquet as pq
        if pq.ParquetFile(ART/'prediction_history.parquet').metadata.num_rows == 0:
            raise RuntimeError('Prediction history is empty.')
        ch = client()
        try:
            for table in ('core.games','marts.embeddings'):
                if ch.query(f'SELECT count() FROM {table}').result_rows[0][0] == 0:
                    raise RuntimeError(f'Published table is empty: {table}')
        finally:
            ch.close()
        # Refuse to remove research files unless serving works before deletion.
        import requests
        health = requests.get('http://api:8000/health', timeout=30)
        health.raise_for_status()
        if not health.json().get('prediction_history_ready'):
            raise RuntimeError('API must be restarted with the updated code and published history before cleanup.')
        response = requests.post('http://api:8000/predict', json={
            'description': 'Exploration and crafting game', 'genres': 'Adventure',
            'price': 19.99, 'release_date': date.today().isoformat()}, timeout=180)
        response.raise_for_status()
        response = requests.get('http://api:8000/search', params={'q':'crafting exploration','k':1}, timeout=180)
        response.raise_for_status()
        if not response.json():
            raise RuntimeError('Search returned no games; cleanup cancelled.')
        paths = (RAW, CORE, ROOT/'spark-state/notebook-tmp', ART/'training')
        for p in paths:
            if p.is_symlink() or p.resolve() != p.absolute() or not p.resolve().is_relative_to(ROOT.resolve()):
                raise RuntimeError(f'Unsafe cleanup path: {p}')
        before = cleanup_preview()
        for p in paths:
            if p.exists():
                shutil.rmtree(p)
        for p in (RAW, CORE):
            p.mkdir(parents=True, exist_ok=True)
            (p/'.gitkeep').touch()
        state['completed'].append('cleanup')
        state['cleanup'] = {'at': _now(), 'removed': before}
        _write(state)
    print('Local research data removed. Published models, history, reports, encoder cache and ClickHouse remain.')
    return before

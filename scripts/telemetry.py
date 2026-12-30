"""Steam Launch Radar — telemetry. Consolidated from: telemetry."""
from __future__ import annotations

import contextvars
import functools
import json
import math
import os
import shutil
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from scripts.common import ROOT

# --- telemetry ---

GIB = 1024**3
_SCOPE = contextvars.ContextVar('telemetry_scope', default=None)
_CURRENT = contextvars.ContextVar('telemetry_stage', default=None)
_SUSPENDED = contextvars.ContextVar('telemetry_suspended', default=False)


def _warn(exc):
    print(f'Telemetry unavailable: {type(exc).__name__}: {exc}', flush=True)


def _read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}


def _write(path, value):
    from scripts.common import atomic_json
    atomic_json(path, value)


def _journal(path, run_id):
    j = _read(path)
    return j if j.get('run_id') == run_id else {'run_id': run_id, 'stages': []}


def reset(path, run_id, groups):
    """Discard invalidated measurements only, never touch serving reports."""
    try:
        j = _journal(Path(path), run_id)
        j['stages'] = [r for r in j['stages'] if r['group'] not in groups]
        _write(Path(path), j)
    except (OSError, ValueError, KeyError) as exc:
        _warn(exc)


@contextmanager
def scope(path, run_id, group):
    token = _SCOPE.set((Path(path), run_id, group))
    try:
        yield
    finally:
        _SCOPE.reset(token)


def _target():
    if _SUSPENDED.get():
        return None
    if _SCOPE.get():
        return _SCOPE.get()
    path = os.getenv('RADAR_TELEMETRY_FILE')
    run = os.getenv('RADAR_TELEMETRY_RUN')
    group = os.getenv('RADAR_TELEMETRY_GROUP')
    return (Path(path), run, group) if path and run and group else None


@contextmanager
def suspend():
    """Temporarily suppress nested telemetry without losing the outer sampler."""
    token = _SUSPENDED.set(True)
    current = _CURRENT.set(None)
    try:
        yield
    finally:
        _CURRENT.reset(current)
        _SUSPENDED.reset(token)


def _text(p):
    try:
        return p.read_text().strip()
    except OSError:
        return ''


def _number(p):
    try:
        return int(_text(p))
    except ValueError:
        return None


class Resources:
    """Linux cgroup v2/v1 with unavailable values represented by None."""
    def __init__(self):
        root = Path('/sys/fs/cgroup')
        self.cpu = root
        self.mem = root
        self.v2 = (root/'cgroup.controllers').exists()
        entries = [line.split(':', 2) for line in _text(Path('/proc/self/cgroup')).splitlines()]
        for entry in entries:
            if len(entry) != 3:
                continue
            _, controllers, rel = entry
            if self.v2 and not controllers:
                candidate = root/rel.lstrip('/')
                if (candidate/'cpu.stat').exists():
                    self.cpu = self.mem = candidate
            elif not self.v2:
                for names, attr, marker in [('cpu,cpuacct', 'cpu', 'cpuacct.usage'), ('memory', 'mem', 'memory.usage_in_bytes')]:
                    if not set(names.split(',')) & set(controllers.split(',')):
                        continue
                    for base in (root/names, root/controllers, root/names.split(',')[0]):
                        for candidate in (base/rel.lstrip('/'), base):
                            if (candidate/marker).exists():
                                setattr(self, attr, candidate)
                                break
        try:
            self.cores = float(len(os.sched_getaffinity(0)))
        except (AttributeError, OSError):
            self.cores = float(os.cpu_count() or 1)
        if self.v2:
            q = _text(self.cpu/'cpu.max').split()
            try:
                if len(q)==2 and q[0]!='max':
                    self.cores = min(self.cores, int(q[0])/int(q[1]))
            except (ValueError, ZeroDivisionError):
                pass
            limit = _number(self.mem/'memory.max')
        else:
            quota = _number(self.cpu/'cpu.cfs_quota_us')
            period = _number(self.cpu/'cpu.cfs_period_us')
            if quota and quota>0 and period and period>0:
                self.cores = min(self.cores, quota/period)
            limit = _number(self.mem/'memory.limit_in_bytes')
        self.cores = self.cores if self.cores>0 else None
        self.limit = limit if limit and 0<limit<2**60 else None

    def snapshot(self):
        if self.v2:
            usage = None
            for line in _text(self.cpu/'cpu.stat').splitlines():
                if line.startswith('usage_usec '):
                    try: usage = int(line.split()[1])/1e6
                    except ValueError: pass
            ram = _number(self.mem/'memory.current')
        else:
            cpu = _number(self.cpu/'cpuacct.usage')
            usage = cpu/1e9 if cpu is not None else None
            ram = _number(self.mem/'memory.usage_in_bytes')
        try: free = shutil.disk_usage(ROOT).free
        except OSError: free = None
        return (time.monotonic(), usage, ram, free)


def ml_threads():
    """Cap explicit model parallelism for CLI, notebooks and Airflow alike."""
    available = int(Resources().cores or os.cpu_count() or 1)
    return max(1, min(int(os.getenv('ML_THREADS', '4')), available))


def encoding_stats(reused, encoded, workers, threads, batch):
    sampler = _CURRENT.get()
    if sampler is not None:
        sampler.facts.update(vectors_reused=reused, vectors_encoded=encoded,
                             encoder_workers=workers, threads_per_worker=threads, batch_size=batch)


class Sampler:
    def __init__(self):
        self.resources = Resources()
        self.start = self.last = self.resources.snapshot()
        self.stop = threading.Event()
        self.cpu_peak = None
        self.ram_peak = self.start[2]
        self.disk_min = self.start[3]
        self.samples = 0
        self.facts = {}
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _sample(self):
        cur = self.resources.snapshot()
        elapsed = cur[0]-self.last[0]
        if elapsed>=.1 and self.resources.cores and cur[1] is not None and self.last[1] is not None and cur[1]>=self.last[1]:
            pct = 100*(cur[1]-self.last[1])/elapsed/self.resources.cores
            self.cpu_peak = pct if self.cpu_peak is None else max(pct,self.cpu_peak)
        if cur[2] is not None: self.ram_peak = cur[2] if self.ram_peak is None else max(cur[2],self.ram_peak)
        if cur[3] is not None: self.disk_min = cur[3] if self.disk_min is None else min(cur[3],self.disk_min)
        self.last = cur
        self.samples += 1

    def _loop(self):
        while not self.stop.wait(1):
            try: self._sample()
            except Exception: return

    def finish(self):
        self.stop.set()
        self.thread.join()
        self._sample()
        duration = self.last[0]-self.start[0]
        avg = None
        if duration>0 and self.resources.cores and self.start[1] is not None and self.last[1] is not None and self.last[1]>=self.start[1]:
            avg = 100*(self.last[1]-self.start[1])/duration/self.resources.cores
        def gib(v): return v/GIB if v is not None else None
        disk_delta = max(0,self.start[3]-self.disk_min) if self.start[3] is not None and self.disk_min is not None else None
        return dict(seconds=duration, cpu_avg_pct=avg, cpu_peak_pct=self.cpu_peak if self.cpu_peak is not None else avg, ram_peak_gib=gib(self.ram_peak), ram_end_gib=gib(self.last[2]),
                    ram_limit_gib=gib(self.resources.limit), disk_peak_delta_gib=gib(disk_delta), disk_min_free_gib=gib(self.disk_min),
                    disk_end_free_gib=gib(self.last[3]), cpu_available=self.resources.cores, samples=self.samples, **self.facts)


@contextmanager
def measure(stage_id, name, kind):
    target = _target()
    if not target:
        yield
        return
    try:
        sampler = Sampler()
    except Exception as exc:
        _warn(exc)
        yield
        return
    token = _CURRENT.set(sampler)
    success = False
    try:
        yield
        success = True
    finally:
        _CURRENT.reset(token)
        try:
            data = sampler.finish()
            if success:
                path, run_id, group = target
                j = _journal(path, run_id)
                j['stages'] = [s for s in j['stages'] if (s['group'],s['id']) != (group,stage_id)]
                j['stages'].append(dict(id=stage_id, group=group, name=name, kind=kind, execution='in_process' if _SCOPE.get() else 'subprocess', **data))
                _write(path,j)
        except Exception as exc:
            _warn(exc)


def measured(stage_id, name, kind, auto_publish=None):
    """Decorate a stage function with telemetry.

    auto_publish: optional path to metrics.json. If provided, after a
    successful stage the journal (from env-configured target) is attached
    to that metrics.json via publish_self(). Useful for standalone scripts
    like evaluate.py.
    """
    def decor(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with measure(stage_id, name, kind):
                result = fn(*args, **kwargs)
            if auto_publish is not None:
                publish_self(auto_publish)
            return result
        return wrapper
    return decor


def rows(n, unit):
    sampler = _CURRENT.get()
    if sampler is not None and n is not None:
        sampler.facts.update(rows=int(n), row_unit=unit)


def data_counts(before, after, scope_text):
    sampler = _CURRENT.get()
    if sampler is not None:
        sampler.facts['counts'] = {'rows_before': int(before) if before is not None else None,
                                   'rows_after': int(after) if after is not None else None, 'row_scope': scope_text}


def spark_session(session):
    sampler = _CURRENT.get()
    if sampler is None:
        return
    try:
        sc = session.sparkContext
        conf = dict(sc.getConf().getAll())
        sampler.facts['spark'] = {
            'version': session.version, 'master': sc.master, 'app_id': sc.applicationId,
            'driver_memory': conf.get('spark.driver.memory', None), 'executor_memory': ('В JVM драйвера' if sc.master.startswith('local') else conf.get('spark.executor.memory', None)),
            'parallelism': sc.defaultParallelism, 'shuffle_partitions': int(session.conf.get('spark.sql.shuffle.partitions')),
        }
    except Exception as exc:
        _warn(exc)


def _host_cpus():
    try:
        count = int(os.getenv('RADAR_HOST_CPUS', '0'))
    except ValueError:
        return None
    return count if count > 0 else None


def publish(metrics_path, journal_path, run_id, expected_groups):
    """Attach the measured successful stages to the corresponding report."""
    try:
        j = _journal(Path(journal_path),run_id)
        stages = j['stages']
        if not stages:
            return
        metrics = _read(Path(metrics_path))
        if not metrics:
            return
        groups = list(dict.fromkeys(r['group'] for r in stages))
        order = {g:i for i,g in enumerate(expected_groups)}
        stages.sort(key=lambda r: order.get(r['group'],len(order)))
        sessions = [r['spark'] for r in stages if r.get('spark')]
        configs = dict(sessions[-1]) if sessions else {}
        if str(configs.get('master', '')).startswith('local'):
            configs['executor_memory'] = 'В JVM драйвера'
        counts = next((r['counts'] for r in reversed(stages) if r.get('counts')), {})
        def aggregate(key, fn):
            vals=[r[key] for r in stages if isinstance(r.get(key),(int,float)) and math.isfinite(r[key])]
            return fn(vals) if vals else None
        # Short stages without CPU counters contribute neither usage nor duration.
        sampled = [r for r in stages if r.get('cpu_avg_pct') is not None and r.get('cpu_available')]
        seconds = sum(r['seconds'] for r in sampled)
        cpu_seconds = sum(r['seconds'] * r['cpu_available'] * r['cpu_avg_pct'] / 100 for r in sampled)
        capacity = sum(r['seconds'] * r['cpu_available'] for r in sampled)
        host = _host_cpus()
        metrics['spark'] = {
            'cpu_avg_pct': 100 * cpu_seconds / capacity if capacity else None,
            'cpu_avg_cores': cpu_seconds / seconds if seconds else None,
            'cpu_measured_seconds': seconds, 'host_cpus': host,
            'cpu_host_pct': 100 * cpu_seconds / seconds / host if seconds and host else None,
            'vectors_encoded': sum(r.get('vectors_encoded', 0) for r in stages) if any('vectors_encoded' in r for r in stages) else None,
            'vectors_reused': sum(r.get('vectors_reused', 0) for r in stages) if any('vectors_reused' in r for r in stages) else None,
            **configs, **counts, 'run_id':run_id,
            'recorded_at':datetime.now(timezone.utc).isoformat(),
            'stage_seconds':{r['name']:r['seconds'] for r in stages}, 'stages':stages,
            'groups_recorded':groups, 'groups_expected':list(expected_groups),
            'missing_groups':[g for g in expected_groups if g not in groups],
            'spark_sessions':sessions, 'total_seconds':sum(r['seconds'] for r in stages),
            'ml_mode': ('В одном процессе' if any(r.get('execution')=='in_process' for r in stages if r['kind']=='ml') else 'Отдельные процессы' if any(r.get('execution')=='subprocess' for r in stages if r['kind']=='ml') else None),
            'cpu_peak_pct':aggregate('cpu_peak_pct',max), 'ram_peak_gib':aggregate('ram_peak_gib',max),
            'ram_limit_gib':aggregate('ram_limit_gib',max), 'disk_min_free_gib':aggregate('disk_min_free_gib',min),
            'ram_end_gib':stages[-1].get('ram_end_gib'), 'disk_end_free_gib':stages[-1].get('disk_end_free_gib'),
            'cpu_available':aggregate('cpu_available',max), 'sample_interval_seconds':1,
        }
        # Existing metric exports may contain NaN. API already treats it as missing;
        # use JSON null rather than rejecting the entire telemetry publication.
        def clean(v):
            if isinstance(v,float) and not math.isfinite(v): return None
            if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
            if isinstance(v,list): return [clean(x) for x in v]
            return v
        _write(Path(metrics_path), clean(metrics))
    except Exception as exc:
        _warn(exc)


# --- standalone helpers (added for evaluate.py integration) ---

def configure_standalone(metrics_path=None, run_id='standalone', group='storage'):
    """Set env vars for telemetry when a script runs as __main__ (no scope).

    evaluate.py runs via `python evaluate.py` and does not create a scope.
    Without env vars, measured() is a no-op. Call this at the top of main()
    (or before main) to enable stage recording and later publish_self().
    """
    if not os.getenv('RADAR_TELEMETRY_FILE'):
        base = Path(metrics_path).parent if metrics_path else ROOT
        os.environ['RADAR_TELEMETRY_FILE'] = str(base / 'telemetry.json')
    if not os.getenv('RADAR_TELEMETRY_RUN'):
        os.environ['RADAR_TELEMETRY_RUN'] = run_id
    if not os.getenv('RADAR_TELEMETRY_GROUP'):
        os.environ['RADAR_TELEMETRY_GROUP'] = group


def publish_self(metrics_path, expected_groups=None):
    """Attach the current env-configured journal to metrics.json.

    Intended for standalone scripts after their stage completes. If telemetry
    is not configured (no env vars), this is a silent no-op.
    """
    target = _target()
    if not target:
        return
    path, run_id, _group = target
    expected = list(expected_groups) if expected_groups else ['storage']
    publish(metrics_path, path, run_id, expected)

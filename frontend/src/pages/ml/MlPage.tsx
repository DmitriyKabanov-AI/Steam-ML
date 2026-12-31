import { useEffect, useMemo, useRef } from 'react';
import { createPortal } from 'react-dom';
import './mlNavigation.css';
import { useSearchParams } from 'react-router-dom';
import { Icon } from '../../components/ui';
import { LoadState, useLoad } from '../Analytics';
import Analysis, { useSnapshot } from './analysis/Analysis';
import DataSection from './DataSection';
import MarketSection from './MarketSection';
import TaskTabs from './TaskTabs';
import TaskView from './TaskView';
import { isNum } from './format';
import { taskStatus } from './logic';
import { TASKS, isTabId, taskById } from './tasks';
import type { Report, TabId, TaskStatus } from './types';

const DATE_KEYS = ['generated_at', 'created_at', 'report_date', 'updated_at', 'published_at'];
const VERSION_KEYS = ['report_version', 'model_version', 'version'];

function reportDate(r: Report | undefined): string | undefined {
  for (const k of DATE_KEYS) {
    const v = r?.[k];
    if (typeof v === 'string' && v.trim()) {
      const t = Date.parse(v);
      return Number.isNaN(t) ? v.trim() : new Date(t).toLocaleDateString('ru-RU', { day: 'numeric', month: 'long', year: 'numeric' });
    }
    if (isNum(v) && v > 1e9) return new Date(v > 1e12 ? v : v * 1000).toLocaleDateString('ru-RU', { day: 'numeric', month: 'long', year: 'numeric' });
  }
  return undefined;
}

function reportVersion(r: Report | undefined): string | undefined {
  for (const k of VERSION_KEYS) {
    const v = r?.[k];
    if (typeof v === 'string' && v.trim()) return v.trim();
    if (isNum(v)) return String(v);
  }
  return undefined;
}

export default function MlPage({ reportTarget }: { reportTarget: HTMLElement | null }) {
  const report = useLoad<Report>('/dashboard/metrics');
  const [params, setParams] = useSearchParams();
  const runId = params.get('run') ?? '';
  const snapshot = useSnapshot(runId);
  const run = snapshot.data;
  const refresh = () => { report.reload(); snapshot.reload(); };
  const requested = params.get('tab');
  const active: TabId = isTabId(requested) ? requested : 'hit';
  const section = active === 'data' ? 'data' : 'market';
  const lastAnalyticsTab = useRef<Exclude<TabId, 'data'>>(active === 'data' ? 'hit' : active);
  useEffect(() => {
    if (active !== 'data') lastAnalyticsTab.current = active;
  }, [active]);
  const navigate = (id: TabId) => {
    const next = new URLSearchParams(params);
    next.set('tab',id);
    next.delete('view');
    next.delete('segment');
    setParams(next);
  };
  const data = report.data;
  const metrics = useMemo(() => run ? {
    ...run.models, splits: run.splits,
    hit_distribution: { ...run.models.hit_distribution, hit_min_reviews: run.config.hit_min_reviews },
  }
    : runId ? {} : data?.metrics ?? {}, [data, run, runId]);
  const busy = !data && !report.error;

  const statuses = useMemo(() => {
    const out: Partial<Record<TabId, TaskStatus>> = {};
    if (run || (!runId && data)) for (const t of TASKS) out[t.id] = taskStatus(t, metrics);
    if (run?.research.probe_count && !run.research.query_count) out.retrieval = 'research';
    return out;
  }, [data, metrics, run, runId]);

  const selectedReport = active === 'data'
    ? runId ? run : run ? { ...(run.source === 'project' ? data : {}), evaluation_snapshot: run, created_at: run.finished_at } : data
    : run ?? (!runId && snapshot.error ? data : undefined);
  const date = reportDate(active === 'data' || !run ? selectedReport : { created_at: run.finished_at });
  const version = run && active !== 'data' ? undefined : reportVersion(selectedReport);
  const task = taskById(active);

  const download = () => {
    if (!selectedReport) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(selectedReport, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url; a.download = 'Report.json'; a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div className="ml">
      {reportTarget && createPortal(<button type="button" disabled={!selectedReport} onClick={download}><Icon name="download" size={16} />Report.json</button>, reportTarget)}
      <header className="page-head ml-head">
        <div>
          <h1>Качество моделей</h1>
          <p>Результаты на отложенных играх, сравнение моделей и динамика рынка Steam.</p>
          {(date || version) && <p className="ml-meta">Отчёт{date ? ` от ${date}` : ''}{version ? `, версия ${version}` : ''}</p>}
        </div>
        <div className="page-actions">
          <button type="button" className={'ghost' + (busy ? ' is-busy' : '')} onClick={refresh}><Icon name="refresh" size={16} className="spin-on-busy" />Обновить отчёт</button>
        </div>
      </header>

      <TaskTabs scope="sections" active={section} onChange={id => {
        if (id !== section) navigate(id === 'data' ? 'data' : lastAnalyticsTab.current);
      }} />

      <div role="tabpanel" id="ml-panel" aria-labelledby={`ml-tab-${section}`} tabIndex={-1} className="ml-panel-wrap">
        {active !== 'data' && (
          <>
            <TaskTabs scope="analytics" active={active} statuses={statuses} onChange={navigate} />
            <div role="tabpanel" id="ml-analytics-panel" aria-labelledby={`ml-analytics-tab-${active}`} tabIndex={-1} className="ml-panel-wrap">
              <Analysis task={active} snapshot={snapshot}>
              {task && (
                <>
                  {!run && <LoadState error={report.error} loading={busy} reload={report.reload} />}
                  {!run && data && !data.metrics && <div className="notice">Отчёт не содержит метрик, поэтому значения не показаны.</div>}
                  {(run || data) && !(run && task.id === 'retrieval' && !run.research.query_count) &&
                    <TaskView key={task.id + (run?.run_id ?? '')} task={task} metrics={metrics}
                      detailed={!!run} shap={run ? undefined : data?.shap} />}
                </>
              )}
              {active === 'market' && !runId && run?.source !== 'synthetic' && <>
                {run && <h2>Текущий каталог ClickHouse</h2>}
                <MarketSection key={data ? 'ready' : 'loading'} />
              </>}
              </Analysis>
            </div>
          </>
        )}
        {active === 'data' && (
          <>
            {runId && <div className="notice compact">Выбран отдельный расчёт аналитики. <button type="button" className="sm" onClick={() => {
              const next = new URLSearchParams(params); next.delete('run'); setParams(next);
            }}>К текущему отчёту</button></div>}
            {!runId && report.error && <LoadState error={report.error} loading={false} reload={report.reload} />}
            <DataSection published={data?.metrics} snapshot={run} historical={!!runId}
              loading={(!run && !snapshot.error) || (!runId && busy)}
              snapshotError={snapshot.error} reload={refresh} />
          </>
        )}
      </div>
    </div>
  );
}

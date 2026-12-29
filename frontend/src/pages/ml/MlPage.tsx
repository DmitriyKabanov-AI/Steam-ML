import { useEffect, useMemo, useRef } from 'react';
import './mlNavigation.css';
import { useSearchParams } from 'react-router-dom';
import { Icon } from '../../components/ui';
import { LoadState, useLoad } from '../Analytics';
import Analysis from './analysis/Analysis';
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

export default function MlPage() {
  const report = useLoad<Report>('/dashboard/metrics');
  const [params, setParams] = useSearchParams();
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
    setParams(next);
  };
  const data = report.data;
  const metrics = useMemo(() => data?.metrics ?? {}, [data]);
  const busy = !data && !report.error;

  const statuses = useMemo(() => {
    const out: Partial<Record<TabId, TaskStatus>> = {};
    if (data) for (const t of TASKS) out[t.id] = taskStatus(t, metrics);
    return out;
  }, [data, metrics]);

  const date = reportDate(data), version = reportVersion(data);
  const task = taskById(active);

  const download = () => {
    if (!data?.metrics) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url; a.download = 'Report.json'; a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div className="ml">
      <header className="page-head ml-head">
        <div>
          <h1>Качество моделей</h1>
          <p>Как точно модели работают на отложенной выборке, какая из них лучшая и где её пределы.</p>
          {(date || version) && <p className="ml-meta">Отчёт{date ? ` от ${date}` : ''}{version ? `, версия ${version}` : ''}</p>}
        </div>
        <div className="page-actions">
          <button type="button" className={'ghost' + (busy ? ' is-busy' : '')} onClick={report.reload}><Icon name="refresh" size={16} className="spin-on-busy" />Обновить отчёт</button>
          <button type="button" disabled={!data?.metrics} onClick={download}><Icon name="download" size={16} />Report.json</button>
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
              <Analysis task={active} refresh={data}>
              {task && (
                <>
                  <LoadState error={report.error} loading={busy} reload={report.reload} />
                  {data && !data.metrics && <div className="notice">Отчёт не содержит метрик, поэтому значения не показаны.</div>}
                  {data && <TaskView key={task.id} task={task} metrics={metrics} shap={data.shap} />}
                </>
              )}
              {active === 'market' && <MarketSection />}
              </Analysis>
            </div>
          </>
        )}
        {active === 'data' && (
          <>
            {report.error && <LoadState error={report.error} loading={false} reload={report.reload} />}
            <DataSection metrics={metrics} />
          </>
        )}
      </div>
    </div>
  );
}

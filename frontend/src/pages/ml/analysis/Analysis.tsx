import { useEffect, useState, type ReactNode } from 'react';
import { useSearchParams } from 'react-router-dom';
import { LoadState } from '../../Analytics';
import { fmt, fmtInt } from '../format';
import { metricName, metricInfo } from '../metricsDictionary';
import { TASKS } from '../tasks';
import type { TabId } from '../types';
import SummaryCards from '../SummaryCards';
import { ChartPanel, type Spec } from './Plot';
import DataTable, { type Row } from './DataTable';
import { names } from './labels';
import './analysis.css';

type Task = Exclude<TabId, 'data'>;
type Section = 'overview' | 'models' | 'folds' | 'features' | 'quality' | 'cost' | 'forecast' | 'runs';
const sections: Record<Section, string> = {
  overview: 'Обзор',
  models: 'Модели и метрики',
  folds: 'Бэктест',
  features: 'Признаки и дрейф',
  quality: 'Качество данных',
  cost: 'Стоимость ошибок',
  forecast: 'Прогноз и факт',
  runs: 'Запуски',
};
const available: Record<Task, Section[]> = {
  hit: ['overview', 'models', 'folds', 'features', 'quality', 'cost', 'forecast', 'runs'],
  rating: ['overview', 'models', 'folds', 'features', 'quality', 'forecast', 'runs'],
  genre: ['overview', 'models', 'folds', 'quality', 'runs'],
  retrieval: ['overview', 'models', 'runs'],
  clustering: ['overview', 'models', 'runs'],
  market: ['overview', 'models', 'quality', 'runs'],
};
const fields: Record<string, string> = {
  cost: 'Затраты',
  savings: 'Экономия',
  threshold: 'Порог',
  log_loss: 'LogLoss',
  ece: 'ECE',
  f2: 'F2',
  smape: 'sMAPE, %',
  mape: 'MAPE, %',
  wape: 'WAPE, %',
  bias: 'Смещение',
  map_at_k: 'MAP@K',
  micro_precision: 'Precision · micro',
  micro_recall: 'Recall · micro',
  micro_f2: 'F2 · micro',
  mape_excluded: 'Без MAPE',
  shap_n: 'N SHAP',
  validation_cost: 'Затраты на валидации',
};
const nameOf = (key: string) => fields[key] ?? metricName(key);
type RunInfo = {
  source: 'synthetic' | 'project';
  run_id: string;
  dataset_version: string;
  started_at: string;
  finished_at: string;
};
type Run = RunInfo & {
  charts: Spec[];
  models: Record<string, Record<string, unknown>>;
  config: Record<string, unknown> & { costs: [number, number] | null };
  events: { stage: string; at: string; elapsed_seconds: number }[];
  splits: Record<string, number>;
  dq: Record<string, number>;
  drift: { feature: string; psi: number; train_missing: number; test_missing: number }[];
  research: { k: number; query_count: number; candidates: number };
  forecast: Record<
    string,
    { app_id: number; name: string; month: string; forecast: number; actual: number; error: number }[]
  >;
  backtest: {
    summary: Record<string, Record<string, { mean: number; std: number | null; n: number }>>;
    folds: { test_start: string; error?: string; test: number; train: number; validation: number }[];
  };
};
const time = (s: string) => new Date(s).toLocaleString('ru-RU');
const eventNames: Record<string, string> = {
  cohorts_validated: 'Проверка выборок',
  holdout_scored: 'Оценка на test',
  backtest_scored: 'Бэктест',
  snapshot_ready: 'Подготовка отчёта',
};

function useSnapshot(id: string, refresh: unknown, enabled: boolean) {
  const [state, set] = useState<{ data?: Run; error?: string; history?: RunInfo[] }>({});
  const [version, bump] = useState(0);
  useEffect(() => {
    if (!enabled) {
      set({});
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 15000);
    let live = true;
    set({});
    async function fetchJSON(url: string) {
      const r = await fetch(url, { signal: controller.signal });
      const json = await r.json();
      if (!r.ok) throw new Error(json.detail || 'Нет снимка аналитики');
      return json;
    }
    Promise.all([
      fetchJSON('/api/v1/metrics' + (id ? '/' + encodeURIComponent(id) : '')),
      fetchJSON('/api/v1/runs?limit=50'),
    ])
      .then(([data, history]) => {
        if (data.schema_version !== 1 || !Array.isArray(data.charts) || !data.models)
          throw new Error('Неизвестная версия отчёта');
        if (live) set({ data, history: history.items });
      })
      .catch((e) => {
        if (live) set({ error: controller.signal.aborted ? 'Сервер не ответил за 15 секунд' : e.message });
      })
      .finally(() => window.clearTimeout(timer));
    return () => {
      live = false;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [id, refresh, version, enabled]);
  return { ...state, reload: () => bump((v) => v + 1) };
}

function ModelReport({ run, task }: { run: Run; task: Task }) {
  const def = TASKS.find((t) => t.id === task);
  if (!def) return null;
  const keys = Object.keys(run.models).filter(
    (k) => k.startsWith(task + '_') && typeof run.models[k][def.primary] === 'number',
  );
  const metrics = [def.primary, ...def.tiebreak];
  keys.sort((a, b) => {
    for (const k of metrics) {
      const x = run.models[a][k],
        y = run.models[b][k];
      if (typeof x === 'number' && typeof y === 'number' && Math.abs(x - y) > 1e-12)
        return (x - y) * (metricInfo(k).lower ? 1 : -1);
    }
    return 0;
  });
  const rows = keys.map((k, i) => {
    const row: Row = {
      Место: i + 1,
      Модель: names[k] ?? k,
      [nameOf(def.primary)]: run.models[k][def.primary] as number,
    };
    Object.entries(run.models[k]).forEach(([field, v]) => {
      if (typeof v === 'number') row[nameOf(field)] = v;
    });
    return row;
  });
  if (!rows.length)
    return (
      <section className="ml-panel">
        <h2>Оценка пока недоступна</h2>
        <p>
          {task === 'retrieval'
            ? 'Нужна разметка релевантных игр для отложенных запросов. Задайте RADAR_QRELS перед расчётом.'
            : 'Не хватает наблюдений для оценки сегментов.'}
        </p>
      </section>
    );
  return (
    <>
      <SummaryCards
        label="Лидер на test"
        items={[
          {
            label: 'Первое место на test',
            value: String(rows[0]['Модель']),
            hint: 'По метрике ' + nameOf(def.primary),
          },
          {
            label: nameOf(def.primary),
            value: fmt(rows[0][nameOf(def.primary)]),
            hint: metricInfo(def.primary).lower ? 'Меньше — лучше' : 'Больше — лучше',
          },
          { label: 'Моделей в сравнении', value: fmtInt(rows.length) },
        ]}
      />
      <DataTable
        title="Метрики расчёта"
        rows={rows}
        note={
          task === 'retrieval'
            ? 'Запросов — ' +
              run.research.query_count +
              ', кандидатов — ' +
              run.research.candidates +
              ', K = ' +
              run.research.k +
              (run.source === 'synthetic'
                ? '. Тестовая релевантность определяется пересечением жанров.'
                : '. Использована разметка запросов.')
            : task === 'clustering'
              ? 'Исследование по векторам описаний. Сегменты не используются для прогноза.'
              : 'Выборка test. Сортировка таблицы не меняет место модели.'
        }
      />
    </>
  );
}

function Detail({
  task,
  run,
  view,
  segment,
  change,
}: {
  task: Task;
  run: Run;
  view: Section;
  segment: string;
  change: (k: string, v: string) => void;
}) {
  const filters = run.charts.filter((c) => c.view === view && (c.task === task || c.task === 'shared'));
  const segments = filters.flatMap((c) => (c.segment ? [c.segment] : []));
  const group = segments.includes(segment) ? segment : segments[0];
  const specs = filters.filter((c) => !c.segment || c.segment === group);
  const folds = Object.entries(run.backtest.summary)
    .filter(([k]) => k.startsWith(task + '_'))
    .flatMap(([k, values]) =>
      Object.entries(values).map(([m, v]) => ({
        Модель: names[k] ?? k,
        Метрика: nameOf(m),
        Среднее: v.mean,
        'Станд. отклонение': v.std,
        Фолдов: v.n,
      })),
    );
  const comparison = run.models.hit_calibrated;
  const costs = run.config.costs;
  return (
    <>
      {view === 'models' && <ModelReport run={run} task={task} />}
      {view === 'features' && segments.length > 0 && (
        <div className="lab-tools">
          <label>
            Сегмент по первому жанру
            <select value={group} onChange={(e) => change('segment', e.target.value)}>
              {segments.map((v) => (
                <option key={v}>{v}</option>
              ))}
            </select>
          </label>
          <p>SHAP показывает вклад признаков. PSI сравнивает train и test целиком.</p>
        </div>
      )}
      {view === 'quality' && (
        <SummaryCards
          label="Качество данных"
          items={[
            { label: 'Игр в каталоге', value: fmtInt(run.dq.catalog) },
            { label: 'Игр с метками', value: fmtInt(run.dq.labeled) },
            { label: 'Дубликаты отзывов', value: fmtInt(run.dq.label_window_duplicate_rows) },
            { label: 'Проверки истории', value: fmtInt(run.dq.history_checks) },
          ]}
        />
      )}
      {view === 'cost' &&
        (costs ? (
          <>
            <SummaryCards
              label="Стоимость решения"
              items={[
                { label: 'Порог на валидации', value: fmt(comparison.threshold, 4) },
                { label: 'Стоимость на test', value: fmt(comparison.cost, 2), hint: 'Условные единицы' },
                { label: 'Экономия к baseline', value: fmt(comparison.savings, 2), hint: 'Условные единицы' },
              ]}
            />
            <p>
              Ложный хит стоит {fmt(costs[0], 2)}, пропущенный — {fmt(costs[1], 2)}. Порог выбран на валидации
              для калиброванного CatBoost.
            </p>
          </>
        ) : (
          <p className="notice">
            Стоимость не задана. Укажите RADAR_COST_FP и RADAR_COST_FN перед расчётом. Без них действует порог
            0,5.
          </p>
        ))}
      {specs.length > 0 && (
        <div className={specs.length === 1 ? 'lab-single' : 'ml-grid-2'}>
          {specs.map((s) => (
            <ChartPanel key={s.id} spec={s} />
          ))}
        </div>
      )}
      {view === 'folds' && (
        <>
          <DataTable
            title="Результаты по фолдам"
            rows={folds}
            note="Среднее и выборочное стандартное отклонение по доступным фолдам. Для одного фолда разброс не определён."
          />
          <DataTable
            title="Состав выборок"
            rows={run.backtest.folds.map((f) => ({
              'Начало test': f.test_start,
              Train: f.train,
              Валидация: f.validation,
              Test: f.test,
              Статус: f.error ? 'Недостаточно данных' : 'Рассчитан',
            }))}
          />
        </>
      )}
      {view === 'forecast' && (
        <DataTable
          title="Крупнейшие ошибки на test"
          note="До 20 релизов с максимальным абсолютным отклонением. Прогноз рассчитан по доступным на дату релиза признакам."
          rows={run.forecast[task].map((r) => ({
            Игра: r.name,
            'App ID': r.app_id,
            Месяц: r.month,
            Факт: r.actual,
            Прогноз: r.forecast,
            'Модуль ошибки': r.error,
          }))}
        />
      )}
      {view === 'features' && (
        <DataTable
          title="Стабильность признаков"
          rows={run.drift.map((r) => ({
            Признак: r.feature,
            PSI: r.psi,
            'Пропуски train, %': r.train_missing * 100,
            'Пропуски test, %': r.test_missing * 100,
          }))}
        />
      )}
      {view === 'runs' && (
        <>
          <DataTable
            title="Этапы расчёта"
            rows={run.events.map((e) => ({
              Этап: eventNames[e.stage] ?? e.stage,
              Отметка: time(e.at),
              'От начала, с': e.elapsed_seconds,
            }))}
          />
          <DataTable
            title="Параметры запуска"
            rows={Object.entries({
              ...run.config,
              ...run.splits,
              dataset_version: run.dataset_version,
              run_id: run.run_id,
            }).map(([k, v]) => ({
              Параметр: k,
              Значение: Array.isArray(v) ? v.join(' / ') : String(v ?? '—'),
            }))}
          />
        </>
      )}
    </>
  );
}

export default function Analysis({
  task,
  children,
  refresh,
}: {
  task: Task;
  children: ReactNode;
  refresh: unknown;
}) {
  const [params, setParams] = useSearchParams();
  const pages = available[task],
    view = pages.find((k) => k === params.get('view')) ?? 'overview';
  const id = params.get('run') ?? '';
  const { data, error, history, reload } = useSnapshot(id, refresh, view !== 'overview');
  function change(key: string, value: string) {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    if (key === 'view' && value === 'overview') next.delete('view');
    setParams(next, { replace: key !== 'view' });
  }
  return (
    <div className="ml-panel-wrap lab-scope">
      <nav className="lab-nav" aria-label="Содержание аналитики">
        {pages.map((k) => (
          <button
            type="button"
            className="ghost sm"
            key={k}
            aria-current={k === view ? 'page' : undefined}
            onClick={() => change('view', k)}
          >
            {k === 'models' && task === 'market' ? 'Релизы и хиты' : sections[k]}
          </button>
        ))}
      </nav>
      {view === 'overview' ? (
        children
      ) : (
        <>
          <LoadState error={error ?? ''} loading={!data} reload={reload} />
          {error && id && (
            <div>
              <button className="ghost sm" type="button" onClick={() => change('run', '')}>
                Открыть последний расчёт
              </button>
            </div>
          )}
          {data && (
            <>
              <div className="ml-row lab-context">
                <p>
                  <b>{data.source === 'synthetic' ? 'Синтетические данные' : 'Исторические данные'}</b> ·{' '}
                  {time(data.finished_at)} · {data.run_id.slice(0, 8)}
                </p>
                <label>
                  Расчёт
                  <select value={id} onChange={(e) => change('run', e.target.value)}>
                    <option value="">Последний</option>
                    {history?.map((r) => (
                      <option value={r.run_id} key={r.run_id}>
                        {time(r.finished_at)} · {r.run_id.slice(0, 8)}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <Detail
                key={task + view + data.run_id}
                run={data}
                task={task}
                view={view}
                segment={params.get('segment') ?? ''}
                change={change}
              />
            </>
          )}
        </>
      )}
    </div>
  );
}

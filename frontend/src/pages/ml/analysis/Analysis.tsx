import { useEffect, useState, type ReactNode } from 'react';
import { useSearchParams } from 'react-router-dom';
import { LoadState, genreLabel, useLoad } from '../../Analytics';
import { fmt, fmtInt, fmtPct, isNum } from '../format';
import { metricName } from '../metricsDictionary';
import type { Metrics, TabId } from '../types';
import SummaryCards from '../SummaryCards';
import { ChartPanel, type Spec } from './Plot';
import DataTable from './DataTable';
import { names } from './labels';
import './analysis.css';

type Task = Exclude<TabId, 'data'>;
type RunInfo = {
  source: 'synthetic' | 'project';
  run_id: string;
  dataset_version: string;
  finished_at: string;
};
type Profile = { segment: number; games: number; genres: string[]; examples: string[] };
type Run = RunInfo & {
  charts: Spec[];
  models: Metrics;
  config: Record<string, unknown> & { costs: [number, number] | null };
  events: { stage: string; at: string; elapsed_seconds: number }[];
  splits: Record<string, number>;
  dq: Record<string, number>;
  drift: { feature: string; psi: number; train_missing: number; test_missing: number }[];
  research: {
    k: number; query_count: number; candidates: number; probe_count?: number;
    unknown_genre_assignments?: number; genre_test?: number; genre_support?: Record<string, number>;
    cluster_profiles?: Record<string, Profile[]>;
  };
  market: { year: number; releases: number; hits: number; rating: number | null }[];
  forecast: Record<string, { app_id: number; name: string; month: string; forecast: number; actual: number; error: number }[]>;
  backtest: {
    summary: Record<string, Record<string, { mean: number; std: number | null; n: number }>>;
    folds: { test_start: string; error?: string; test: number; train: number; validation: number }[];
  };
};
const time = (s: string) => new Date(s).toLocaleString('ru-RU');
const eventNames: Record<string, string> = {
  cohorts_validated: 'Проверка выборок', holdout_scored: 'Оценка на тесте',
  backtest_scored: 'Бэктест', snapshot_ready: 'Подготовка отчёта',
};

type Snapshot = { id: string; version: number; data?: Run; error?: string; history?: RunInfo[] };
export function useSnapshot(id: string) {
  const [state, set] = useState<Snapshot>();
  const [version, bump] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 15000);
    let live = true;
    async function fetchJSON(url: string) {
      const r = await fetch(url, { signal: controller.signal });
      const json = await r.json();
      if (!r.ok) throw new Error(json.detail || 'Нет снимка аналитики');
      return json;
    }
    // A slow or unavailable run list must not block a valid snapshot.
    set({ id, version });
    fetchJSON('/api/v1/metrics' + (id ? '/' + encodeURIComponent(id) : ''))
      .then(data => {
        if (data.schema_version !== 1 || !Array.isArray(data.charts) || !data.models ||
            (id && data.run_id !== id)) throw new Error('Неизвестная версия отчёта');
        if (live) set(prev => ({ ...prev, id, version, data }));
      })
      .catch(e => {
        if (live) set(prev => ({ ...prev, id, version, error: controller.signal.aborted ? 'Сервер не ответил за 15 секунд' : e.message }));
      });
    fetchJSON('/api/v1/runs?limit=50')
      .then(result => {
        if (live) set(prev => ({ ...prev, id, version, history: result.items }));
      })
      .catch(() => undefined);
    return () => {
      live = false;
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [id, version]);
  const current = state?.id === id && state.version === version ? state : undefined;
  return { ...current, id, reload: () => bump(v => v + 1) };
}

function Plots({ specs }: { specs: Spec[] }) {
  const charts = specs.filter(s => s.series.some(l => l.points.length));
  if (!charts.length) return null;
  return <div className={charts.length === 1 ? 'lab-single' : 'ml-grid-2'}>
    {charts.map(s => <ChartPanel key={s.id} spec={s} />)}
  </div>;
}

function LiveIndex() {
  const index = useLoad<{ annual: { year: number; games: number }[] }>('/dashboard/search-index');
  const rows = index.data?.annual ?? [];
  if (index.error || !rows.length) return null;
  return <ChartPanel spec={{
    id: 'search_index', task: 'retrieval', view: 'models', kind: 'bar',
    title: 'Игры в действующем поисковом индексе по годам выпуска', x: 'Год выпуска', y: 'Игр',
    series: [{ name: 'В индексе', points: rows.map(r => [String(r.year), r.games]) }],
  }} />;
}

function Lead({ run, task }: { run: Run; task: Task }) {
  const research = run.research;
  const plots = (...ids: string[]) => <Plots specs={ids.flatMap(id => run.charts.filter(s => s.id === id))} />;
  switch (task) {
    case 'hit': {
      const hit = run.models.hit_calibrated;
      return <>
        <SummaryCards label="Хиты на тестовой выборке" items={[
          { label: 'Игр на тесте', value: fmtInt(run.splits.test),
            hint: isNum(run.config.hit_min_reviews) && isNum(run.config.hit_min_positive) && isNum(run.config.horizon_days)
              ? `Хит от ${fmtInt(run.config.hit_min_reviews)} отзывов и ${fmtPct(run.config.hit_min_positive, 0)} положительных за ${fmtInt(run.config.horizon_days)} дн.` : undefined },
          { label: 'Доля хитов', value: fmtPct(run.models.hit_distribution?.test_prevalence ?? run.models.hit_baseline?.pr_auc), hint: 'На тестовой выборке' },
          { label: 'Порог вероятности', value: fmt(hit?.threshold, 3), hint: 'CatBoost после калибровки' },
          { label: 'Найдено хитов', value: fmtPct(hit?.recall), hint: 'Полнота при этом пороге' },
        ]} />
        {plots('pr_curve', 'calibration_curve')}
      </>;
    }
    case 'rating': {
      const rating = run.models.rating_model;
      return <>
        <SummaryCards label="Прогноз рейтинга CatBoost" items={[
          { label: 'MAE', value: fmt(rating?.mae), hint: 'Средняя абсолютная ошибка' },
          { label: 'RMSE', value: fmt(rating?.rmse), hint: 'Чувствительна к крупным ошибкам' },
          { label: 'Смещение', value: fmt(rating?.bias), hint: 'Прогноз минус факт' },
          { label: 'R²', value: fmt(rating?.r2), hint: 'Коэффициент детерминации' },
        ]} />
        {plots('prediction', 'time_rating')}
      </>;
    }
    case 'genre':
      return <>
        <SummaryCards label="Жанровые метки" items={[
          { label: 'Описаний на тесте', value: fmtInt(research.genre_test) },
          { label: 'Жанров в обучении', value: fmtInt(Object.keys(research.genre_support ?? run.models.genre_tfidf?.per_genre_f1 ?? {}).length) },
          { label: 'Новых меток на тесте', value: fmtInt(research.unknown_genre_assignments), hint: 'Вне словаря обучения' },
        ]} />
        {plots('genres_f1', 'genre_support')}
      </>;
    case 'retrieval':
      return <>
        <SummaryCards label="Условия сравнения поиска" items={[
          { label: 'Кандидатов из обучения', value: fmtInt(research.candidates) },
          { label: 'Размер выдачи K', value: fmtInt(research.k) },
          { label: 'Запросов для охвата', value: fmtInt(research.probe_count ?? research.query_count) },
          { label: 'Размеченных запросов', value: fmtInt(research.query_count) },
        ]} />
        {!research.query_count ? <div className="notice">Для оценки релевантности укажите файл RADAR_QRELS и пересчитайте аналитику. Охват показывает число уникальных игр в выдаче по всем запросам.</div>
          : <p className="ml-note">{run.source === 'synthetic' ? 'В демонстрации релевантность определяет пересечение жанров.' : 'Релевантность определена разметкой RADAR_QRELS.'} Охват показывает, сколько разных игр попало в первые K позиций.</p>}
        {plots('ranking', 'retrieval_coverage')}
      </>;
    case 'clustering': {
      const profiles = Object.entries(research.cluster_profiles ?? {}).flatMap(([name, groups]) =>
        groups.map(group => ({
          Метод: names[name] ?? name, Сегмент: group.segment, Игр: group.games,
          'Частые жанры': group.genres.map(genreLabel).join(', ') || '—',
          Примеры: group.examples.join(' · ') || '—',
        })));
      return <>
        <p className="ml-note">Сегменты построены по векторам описаний. Номера групп у каждого алгоритма свои. Жанры приведены для интерпретации групп.</p>
        {plots('clusters', 'clusters_clustering_gmm')}
        {!!profiles.length && <DataTable title="Профили сегментов" rows={profiles} />}
      </>;
    }
    case 'market': {
      const rows = run.market ?? [];
      const games = rows.reduce((n, r) => n + r.releases, 0);
      const hits = rows.reduce((n, r) => n + r.hits, 0);
      return <>
        <SummaryCards label="Рынок в выбранном расчёте" items={[
          { label: 'Релизов с метками', value: fmtInt(games) },
          { label: 'Хитов', value: fmtInt(hits) },
          { label: 'Доля хитов', value: fmtPct(games ? hits / games : undefined) },
          { label: 'Игр в каталоге', value: fmtInt(run.dq.catalog) },
        ]} />
        {plots('market_trend', 'market_share')}
        <DataTable title="Итоги по годам выпуска" rows={rows.map(r => ({
          Год: String(r.year), Релизы: r.releases, Хиты: r.hits,
          'Доля хитов, %': r.releases ? 100 * r.hits / r.releases : null, 'Рейтинг Вилсона': r.rating,
        }))} />
      </>;
    }
  }
}

function Details({ run, task }: { run: Run; task: Task }) {
  const [segment, select] = useState('');
  const charts = run.charts.filter(s => s.task === task);
  const groups = charts.filter(s => s.view === 'features' && s.segment);
  const group = groups.find(s => s.segment === segment) ?? groups[0];
  const forecasts = run.forecast[task] ?? [];
  const folds = Object.entries(run.backtest.summary)
    .filter(([k]) => k.startsWith(task + '_'))
    .flatMap(([k, values]) => Object.entries(values).map(([m, v]) => ({
      Модель: names[k] ?? k, Метрика: metricName(m), Среднее: v.mean,
      'Станд. отклонение': v.std, Фолдов: v.n,
    })));
  const hit = run.models.hit_calibrated;
  const costs = run.config.costs;
  return <>
    {task === 'genre' && run.research.genre_support && (
      <DataTable title="Качество по жанрам" note="Одна игра может относиться к нескольким жанрам. В столбцах моделей указан F1."
        rows={Object.entries(run.research.genre_support).map(([genre, count]) => {
          const values: Record<string, number> = {};
          for (const [key, row] of Object.entries(run.models)) {
            const score = (row.per_genre_f1 as Record<string, unknown> | undefined)?.[genre];
            if (isNum(score)) values[names[key] ?? key] = score;
          }
          return { Жанр: genreLabel(genre), Игр: count, ...values };
        })} />
    )}
    {task === 'hit' && <>
      <Plots specs={charts.filter(c => ['time_hit', 'review_hist'].includes(c.id))} />
      {costs && hit && <>
        <SummaryCards label="Стоимость ошибок CatBoost" items={[
          { label: 'Цена ложного хита', value: fmt(costs[0], 2) },
          { label: 'Цена пропуска', value: fmt(costs[1], 2) },
          { label: 'Затраты на тесте', value: fmt(hit.cost, 2), hint: 'Условные единицы' },
          { label: 'Экономия к базовой модели', value: fmt(hit.savings, 2) },
        ]} />
        <Plots specs={charts.filter(c => c.view === 'cost')} />
      </>}
    </>}
    {task === 'rating' && <Plots specs={charts.filter(c => ['wilson_hist', 'rating_residuals'].includes(c.id))} />}
    {!!forecasts.length && <DataTable title="Крупнейшие ошибки CatBoost на тесте"
      note="До 20 релизов с наибольшим абсолютным отклонением."
      rows={forecasts.map(r => ({
        Игра: r.name, 'App ID': r.app_id, Месяц: r.month, Факт: r.actual, Прогноз: r.forecast, 'Модуль ошибки': r.error,
      }))} />}
    {!!folds.length && <>
      <Plots specs={charts.filter(c => c.view === 'folds')} />
      <details className="ml-details">
        <summary>Бэктест по годам и состав выборок</summary>
        <DataTable title="Результаты по фолдам" rows={folds} />
        {task !== 'genre' && <DataTable title="Состав выборок" rows={run.backtest.folds.map(f => ({
          'Начало теста': f.test_start, Обучение: f.train, Валидация: f.validation,
          Тест: f.test, Статус: f.error ? 'Недостаточно данных' : 'Рассчитан',
        }))} />}
      </details>
    </>}
    {group && <>
      <div className="lab-tools"><label>Вклад признаков CatBoost по первому жанру
        <select value={group.segment} onChange={e => select(e.target.value)}>
          {groups.map(s => <option key={s.id} value={s.segment}>{genreLabel(s.segment!)}</option>)}
        </select>
      </label></div>
      <Plots specs={[group, ...run.charts.filter(s => s.id === 'drift')]} />
      <details className="ml-details"><summary>Стабильность признаков и пропуски</summary>
        <DataTable title="Стабильность признаков" rows={run.drift.map(r => ({
          Признак: r.feature, PSI: r.psi, 'Пропуски train, %': r.train_missing * 100, 'Пропуски test, %': r.test_missing * 100,
        }))} />
      </details>
    </>}
    <details className="ml-details">
      <summary>Параметры и этапы расчёта</summary>
      <DataTable title="Этапы расчёта" rows={run.events.map(e => ({
        Этап: eventNames[e.stage] ?? e.stage, Отметка: time(e.at), 'От начала, с': e.elapsed_seconds,
      }))} />
      <DataTable title="Параметры запуска" rows={Object.entries({
        ...run.config, dataset_version: run.dataset_version, run_id: run.run_id,
      }).map(([k, v]) => ({ Параметр: k, Значение: Array.isArray(v) ? v.join(' / ') : String(v ?? '—') }))} />
    </details>
  </>;
}

export default function Analysis({ task, snapshot, children }: {
  task: Task; snapshot: ReturnType<typeof useSnapshot>; children: ReactNode;
}) {
  const [params, setParams] = useSearchParams();
  const { data, error, id, history, reload } = snapshot;
  function changeRun(value: string) {
    const next = new URLSearchParams(params);
    if (value) next.set('run', value);
    else next.delete('run');
    next.delete('view');
    next.delete('segment');
    setParams(next);
  }
  return <div className="ml-panel-wrap lab-scope" data-task={task}>
    {((history?.length ?? 0) > 0 || data) && <div className="ml-row lab-context">
      <p>{data && <><b>{data.source === 'synthetic' ? 'Синтетические данные' : 'Исторические данные'}</b> · {time(data.finished_at)} · {data.run_id.slice(0, 8)}</>}</p>
      <label>Расчёт
        <select value={id} onChange={e => changeRun(e.target.value)}>
          <option value="">Последний</option>
          {id && !history?.some(r => r.run_id === id) && <option value={id}>{id.slice(0, 8)}</option>}
          {history?.map(r => <option value={r.run_id} key={r.run_id}>{time(r.finished_at)} · {r.run_id.slice(0, 8)}</option>)}
        </select>
      </label>
    </div>}
    {error && !id && <div className="notice lab-tools">
      <span>Расширенная аналитика недоступна. {error}</span>
      <button type="button" className="ghost sm" onClick={reload}>Повторить</button>
    </div>}
    {error && id && <>
      <LoadState error={error} loading={false} reload={reload} />
      <div><button className="ghost sm" type="button" onClick={() => changeRun('')}>Открыть последний расчёт</button></div>
    </>}
    {!data && !error && <LoadState error="" loading reload={reload} />}
    {data && <Lead task={task} run={data} />}
    {task === 'retrieval' && !id && data?.source !== 'synthetic' && (data || error) && <LiveIndex />}
    {(data || (error && !id)) && children}
    {data && <Details key={task + data.run_id} task={task} run={data} />}
  </div>;
}

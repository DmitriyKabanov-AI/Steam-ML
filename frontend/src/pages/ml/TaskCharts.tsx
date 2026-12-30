import { useMemo, useState } from 'react';
import type { ReactNode } from 'react';
import Chart from './analysis/Plot';
import { Segmented } from '../../components/ui';
import { genreLabel } from '../Analytics';
import { horizontalOption, hitScoresOption, regressionOption, thresholdOption } from './chartOptions';
import type { RegressionRow, ScoreRow } from './chartOptions';
import { useChartTokens } from './chartTokens';
import { fmt, fmtPct, isNum } from './format';
import { asRec, hasReport, metricValue, rankModels } from './logic';
import { directionArrow, fmtMetric, metricName } from './metricsDictionary';
import type { Metrics, ModelDef, TaskDef } from './types';

type Props = { task: TaskDef; metrics: Metrics; models: ModelDef[] };

function ChartPanel({ id, title, note, children }: { id: string; title: string; note?: ReactNode; children: ReactNode }) {
  return (
    <section className="ml-panel" aria-labelledby={id}>
      <div className="ml-block-head">
        <h2 id={id}>{title}</h2>
        {note && <p>{note}</p>}
      </div>
      {children}
    </section>
  );
}

function HitCharts({ task, metrics, models }: Props) {
  const t = useChartTokens();
  const dist = asRec(metrics.hit_distribution);
  const prevalence = metricValue(metrics, 'hit_baseline', 'pr_auc');
  const rows = useMemo<ScoreRow[]>(() => models
    .filter(r => hasReport(metrics, task, r.id) && (metricValue(metrics, r.id, 'pr_auc') !== undefined || metricValue(metrics, r.id, 'roc_auc') !== undefined))
    .map(r => ({ name: r.name, baseline: !!r.baseline, pr: metricValue(metrics, r.id, 'pr_auc'), roc: metricValue(metrics, r.id, 'roc_auc') })), [metrics, models, task]);
  const thresholds = useMemo(() => Object.entries(asRec(dist.threshold_sensitivity)).filter((e): e is [string, number] => isNum(e[1])).sort((a, b) => Number(a[0]) - Number(b[0])), [dist]);
  const scoreOption = useMemo(() => hitScoresOption(rows, prevalence, t), [rows, prevalence, t]);
  const current = isNum(dist.hit_min_reviews) ? String(dist.hit_min_reviews) : '';
  const thresholdOpt = useMemo(() => thresholdOption(thresholds, current, t), [thresholds, current, t]);

  return (
    <div className={thresholds.length ? 'ml-grid-2' : ''}>
      {rows.length > 0 && (
        <ChartPanel id="ml-chart-scores" title="PR-AUC и ROC-AUC против baseline" note={<>Пунктир — доля хитов на тесте{prevalence !== undefined ? ` (${fmtPct(prevalence, 1)})` : ''}: PR-AUC случайного угадывания. ROC-AUC случайной модели равен 0,5.</>}>
          <Chart exportable label="PR-AUC и ROC-AUC по моделям" height={320} option={scoreOption} />
          <p className="sr-only">{rows.map(r => `${r.name}: PR-AUC ${fmt(r.pr, 4)}, ROC-AUC ${fmt(r.roc, 4)}`).join('; ')}.</p>
        </ChartPanel>
      )}
      {thresholds.length > 0 && (
        <ChartPanel id="ml-chart-threshold" title="Как порог отзывов меняет долю хитов" note="Доля хитов в train при другом минимуме отзывов. Это свойство определения хита, а не порог вероятности модели.">
          <Chart exportable label="Доля хитов при разных порогах отзывов" height={320} option={thresholdOpt} />
          <p className="sr-only">{thresholds.map(([k, v]) => `от ${k} отзывов: ${fmtPct(v, 2)}`).join('; ')}.</p>
        </ChartPanel>
      )}
    </div>
  );
}

function RatingCharts({ task, metrics, models }: Props) {
  const t = useChartTokens();
  const keys = ['mae', 'rmse', 'r2'].filter(k => models.some(r => metricValue(metrics, r.id, k) !== undefined));
  const rows = useMemo<RegressionRow[]>(() => models
    .filter(r => hasReport(metrics, task, r.id))
    .map(r => ({ name: r.name, baseline: !!r.baseline, values: keys.map(k => metricValue(metrics, r.id, k)) })), [metrics, models, task, keys.join('|')]);
  const option = useMemo(() => regressionOption(keys.map(k => `${metricName(k)} ${directionArrow(k)}`), rows, t), [keys.join('|'), rows, t]);
  if (!rows.length || !keys.length) return null;
  return (
    <ChartPanel id="ml-chart-rating" title="MAE, RMSE и R² против baseline" note="Для MAE и RMSE меньше — лучше, для R² больше — лучше. Все значения на одной шкале.">
      <Chart exportable label="MAE, RMSE и R² по моделям" height={320} option={option} />
      <p className="sr-only">{rows.map(r => `${r.name}: ${keys.map((k, i) => `${metricName(k)} ${fmt(r.values[i], 4)}`).join(', ')}`).join('; ')}.</p>
    </ChartPanel>
  );
}

function GenreCharts({ metrics, models }: Props) {
  const t = useChartTokens();
  const withGenres = models.filter(r => Object.values(asRec(asRec(metrics[r.id]).per_genre_f1)).some(isNum));
  const [pick, setPick] = useState('');
  const current = withGenres.find(r => r.id === pick) ?? withGenres[0];
  const scored = models.filter(r => metricValue(metrics, r.id, 'micro_f1') !== undefined || metricValue(metrics, r.id, 'macro_f1') !== undefined);

  const rows = useMemo<[string, number][]>(() => current
    ? Object.entries(asRec(asRec(metrics[current.id]).per_genre_f1)).filter((e): e is [string, number] => isNum(e[1])).sort((a, b) => b[1] - a[1]).map(([g, v]) => [genreLabel(g), v])
    : [], [metrics, current]);
  const color = current ? [t.s2, t.s1, t.s3, t.s4][withGenres.indexOf(current) % 4] : t.s1;
  const option = useMemo(() => horizontalOption(rows, color, t, { max: 1, tipName: 'F1 жанра' }), [rows, color, t]);

  const allGenres = useMemo(() => [...new Set(withGenres.flatMap(r => Object.keys(asRec(asRec(metrics[r.id]).per_genre_f1))))], [metrics, withGenres]);

  return (
    <>
      <ChartPanel id="ml-chart-genre" title="F1 по каждому жанру" note="Чем длиннее столбец, тем лучше модель угадывает жанр. Жанры отсортированы от лучшего к худшему.">
        {current ? (
          <>
            {withGenres.length > 1 && <Segmented label="Модель для графика жанров" value={current.id} onChange={setPick} options={withGenres.map(r => ({ value: r.id, label: r.name }))} />}
            <Chart exportable label={`F1 по жанрам: ${current.name}`} height={Math.min(900, Math.max(280, rows.length * 26 + 50))} option={option} />
            <p className="sr-only">{rows.map(([g, v]) => `${g}: ${fmt(v, 3)}`).join('; ')}.</p>
          </>
        ) : <p className="ml-note">В отчёте нет значений F1 по отдельным жанрам.</p>}
      </ChartPanel>
      {scored.length > 0 && (
        <ChartPanel id="ml-micro-macro" title="Почему Micro-F1 и Macro-F1 различаются">
          <div className="ml-grid-2 tight">
            <p>Micro-F1 считает все решения «игра — жанр» вместе, поэтому его определяют частые жанры. Macro-F1 усредняет F1 по жанрам: редкий жанр весит столько же, сколько частый. Если Macro заметно ниже Micro, модель хуже справляется с редкими жанрами.</p>
            <dl className="ml-facts">
              {scored.map(r => (
                <div key={r.id}>
                  <dt>{r.name}</dt>
                  <dd>Micro {fmtMetric('micro_f1', metricValue(metrics, r.id, 'micro_f1'))}<span aria-hidden="true"> / </span><span className="sr-only">, </span>Macro {fmtMetric('macro_f1', metricValue(metrics, r.id, 'macro_f1'))}</dd>
                </div>
              ))}
            </dl>
          </div>
        </ChartPanel>
      )}
      {withGenres.length > 0 && (
        <section className="ml-panel" aria-labelledby="ml-genre-table-title">
          <details className="ml-details">
            <summary id="ml-genre-table-title">Таблица F1 по жанрам ({allGenres.length})</summary>
            <div className="ml-scroll" tabIndex={0} role="region" aria-label="Таблица F1 по жанрам, прокручивается по горизонтали">
              <table className="ml-table plain">
                <caption className="sr-only">F1 по жанрам для каждой модели</caption>
                <thead><tr><th scope="col" className="c-model">Жанр</th>{withGenres.map(r => <th key={r.id} scope="col">{r.name}</th>)}</tr></thead>
                <tbody>
                  {allGenres.map(g => (
                    <tr key={g}>
                      <th scope="row" className="c-model">{genreLabel(g)}</th>
                      {withGenres.map(r => <td key={r.id}>{fmt(asRec(asRec(metrics[r.id]).per_genre_f1)[g], 3)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </section>
      )}
    </>
  );
}

/** Generic fallback for tasks without a dedicated chart: the primary metric per model. */
function PrimaryBars({ task, metrics, models }: Props) {
  const t = useChartTokens();
  const rows = useMemo<[string, number][]>(() => rankModels(task, metrics, models).map(r => [r.name, metricValue(metrics, r.id, task.primary)!]), [task, metrics, models]);
  const option = useMemo(() => horizontalOption(rows, t.s1, t, { tipName: metricName(task.primary), digits: 4 }), [rows, t, task.primary]);
  if (!rows.length) return null;
  return (
    <ChartPanel id="ml-chart-primary" title={`${metricName(task.primary)} по моделям`}>
      <Chart exportable label={`${metricName(task.primary)} по моделям`} height={Math.max(200, rows.length * 44 + 50)} option={option} />
      <p className="sr-only">{rows.map(([n, v]) => `${n}: ${fmtMetric(task.primary, v)}`).join('; ')}.</p>
    </ChartPanel>
  );
}

export default function TaskCharts(props: Props) {
  switch (props.task.id) {
    case 'hit': return <HitCharts {...props} />;
    case 'rating': return <RatingCharts {...props} />;
    case 'genre': return <GenreCharts {...props} />;
    default: return <PrimaryBars {...props} />;
  }
}

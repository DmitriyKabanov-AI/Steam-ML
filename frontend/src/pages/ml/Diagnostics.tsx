import { useMemo, useState } from 'react';
import type { EChartsOption, SeriesOption } from 'echarts';
import Chart from '../../components/Chart';
import { Icon } from '../../components/ui';
import { useChartTokens } from './chartTokens';
import type { ChartTokens } from './chartTokens';
import { fmt, isNum } from './format';
import { asRec } from './logic';
import type { Rec, TaskId } from './types';

type Pt = [number, number];
const isPt = (p: unknown): p is Pt => Array.isArray(p) && p.length === 2 && p.every(isNum);

const CURVES: Record<string, [string, string, string, string][]> = {
  hit: [['roc_curve', 'ROC-кривая', 'Доля ложных срабатываний', 'Доля найденных хитов'], ['pr_curve', 'Precision и Recall', 'Recall', 'Precision'], ['calibration_curve', 'Калибровка вероятностей', 'Предсказанная вероятность', 'Фактическая доля']],
  rating: [['actual_vs_predicted', 'Факт и прогноз рейтинга', 'Фактический рейтинг', 'Прогноз']],
};

function curveOption(key: string, title: string, x: string, y: string, points: Pt[], t: ChartTokens): EChartsOption {
  const series: SeriesOption[] = [
    key === 'actual_vs_predicted'
      ? { type: 'scatter', name: title, data: points, symbolSize: 5, itemStyle: { color: t.s1, opacity: 0.6 } }
      : { type: 'line', name: title, data: points, showSymbol: points.length < 20, lineStyle: { width: 2.5, color: t.s1 }, itemStyle: { color: t.s1 } },
  ];
  if (['roc_curve', 'calibration_curve', 'actual_vs_predicted'].includes(key)) {
    series.push({ type: 'line', name: 'Идеал или случайность', data: [[0, 0], [1, 1]], symbol: 'none', silent: true, lineStyle: { type: 'dashed', width: 1.5, color: t.muted } });
  }
  return {
    grid: { left: 8, right: 16, top: 16, bottom: 40, containLabel: true },
    tooltip: { trigger: 'item', valueFormatter: (v: unknown) => fmt(isNum(v) ? v : Number(v), 3) },
    xAxis: { type: 'value', name: x, nameLocation: 'middle', nameGap: 28, min: 0, max: 1, splitLine: { lineStyle: { color: t.line } } },
    yAxis: { type: 'value', name: y, min: 0, max: 1, splitLine: { lineStyle: { color: t.line } } },
    series,
  };
}

/** Optional diagnostics: only real published points are drawn; a curve is never reconstructed from a single score. */
export default function Diagnostics({ entry, taskId }: { entry: Rec; taskId: TaskId }) {
  const t = useChartTokens();
  const [open, setOpen] = useState(true);
  const curves = useMemo(() => (CURVES[taskId] ?? [])
    .map(([key, title, x, y]) => ({ key, title, x, y, points: (Array.isArray(entry[key]) ? (entry[key] as unknown[]) : []).filter(isPt) }))
    .filter(c => c.points.length > 0), [entry, taskId]);
  const cm = entry.confusion_matrix;
  const matrix = taskId === 'hit' && Array.isArray(cm) && cm.length === 2 && cm.every(r => Array.isArray(r) && r.length === 2 && r.every(v => isNum(v) && v >= 0)) ? (cm as number[][]) : undefined;
  const importance = useMemo(() => Object.entries(asRec(entry.feature_importance)).filter((e): e is [string, number] => isNum(e[1])).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 20), [entry]);
  if (!curves.length && !matrix && !importance.length) return null;

  return (
    <section className="ml-panel" aria-labelledby="ml-diag-title">
      <div className="ml-block-head ml-row">
        <div>
          <h2 id="ml-diag-title">Диагностика выбранной модели</h2>
          <p>Кривые, матрица ошибок и важность признаков из отчёта. Показаны только опубликованные точки.</p>
        </div>
        <button type="button" className="ghost sm" aria-expanded={open} onClick={() => setOpen(o => !o)}>
          <Icon name="chevron" size={14} className={open ? '' : 'flip-x'} />{open ? 'Свернуть' : 'Развернуть'}
        </button>
      </div>
      {open && (
        <div className="ml-grid-2">
          {curves.map(c => (
            <div key={c.key} className="ml-subpanel">
              <h3>{c.title}</h3>
              <Chart exportable label={c.title} height={300} option={curveOption(c.key, c.title, c.x, c.y, c.points, t)} />
            </div>
          ))}
          {matrix && (
            <div className="ml-subpanel">
              <h3>Матрица ошибок</h3>
              <p className="ml-note">Строки — факт, столбцы — прогноз.</p>
              <Chart exportable label="Матрица ошибок" height={280} option={{
                grid: { left: 8, right: 8, top: 10, bottom: 25, containLabel: true },
                tooltip: { position: 'top' },
                xAxis: { type: 'category', data: ['Не хит', 'Хит'], name: 'Прогноз', nameLocation: 'middle', nameGap: 30 },
                yAxis: { type: 'category', inverse: true, data: ['Не хит', 'Хит'], name: 'Факт' },
                visualMap: { min: 0, max: Math.max(1, ...matrix.flat()), show: false, inRange: { color: [t.dark ? '#2a2018' : '#f6e6dc', t.s1] } },
                series: [{ type: 'heatmap', data: matrix.flatMap((r, i) => r.map((v, j) => [j, i, v])), label: { show: true, color: t.ink, formatter: (p: { value?: unknown }) => fmt(Array.isArray(p.value) ? p.value[2] : undefined, 0) } }],
              }} />
            </div>
          )}
          {importance.length > 0 && (
            <div className="ml-subpanel">
              <h3>Важность признаков</h3>
              <p className="ml-note">Метод расчёта зависит от модели.</p>
              <Chart exportable label="Важность признаков" height={Math.max(260, importance.length * 26 + 60)} option={{
                grid: { left: 8, right: 24, top: 10, bottom: 10, containLabel: true },
                tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
                xAxis: { type: 'value', splitLine: { lineStyle: { color: t.line } } },
                yAxis: { type: 'category', inverse: true, data: importance.map(([k]) => k), axisLabel: { width: 140, overflow: 'truncate' } },
                series: [{ type: 'bar', barMaxWidth: 16, itemStyle: { color: t.s2, borderRadius: [0, 4, 4, 0] }, data: importance.map(([, v]) => v) }],
              }} />
            </div>
          )}
        </div>
      )}
    </section>
  );
}

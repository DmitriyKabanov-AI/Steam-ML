import { Component, useMemo, type ComponentProps, type ReactNode } from 'react';
import type { EChartsOption, SeriesOption } from 'echarts';
import Chart from '../../../components/Chart';
import { useChartTokens } from '../chartTokens';
import { downloadCSV } from './DataTable';
import theme from './theme.json';
import { genreLabel } from '../../Analytics';
import { caption } from './labels';

type Pair = [string | number, number] | [number, number, number];
export type Spec = {
  id: string;
  task: string;
  view: string;
  kind: string;
  title: string;
  x: string;
  y: string;
  series: { name: string; points: Pair[] }[];
  optimum?: [number, number];
  segment?: string;
};
type Axis = { data?: unknown[]; type?: string; name?: string };
type Layer = { name?: string; data?: unknown[] };
const unwrap = (v: unknown) => (typeof v === 'object' && v !== null && 'value' in v ? v.value : v);
function csv(option: EChartsOption) {
  const axis = (a: unknown) => (Array.isArray(a) ? a[0] : a) as Axis | undefined;
  const x = axis(option.xAxis),
    y = axis(option.yAxis);
  const layers = (Array.isArray(option.series) ? option.series : [option.series]) as Layer[];
  const heat = layers.some((layer) => layer?.data?.some((p) => Array.isArray(p) && p.length === 3));
  const rows: unknown[][] = [['Серия', x?.name || 'X', y?.name || 'Y', ...(heat ? ['Значение'] : [])]];
  layers.forEach((s) =>
    s?.data?.forEach((raw, i) => {
      const value = unwrap(raw);
      const coords = Array.isArray(value)
        ? [...value]
        : y?.data
          ? [value, y.data[i]]
          : [x?.data?.[i] ?? i, value];
      if (heat && coords.length === 3) {
        coords[0] = x?.data?.[coords[0]] ?? coords[0];
        coords[1] = y?.data?.[coords[1]] ?? coords[1];
      }
      rows.push([s.name ?? '', ...coords]);
    }),
  );
  return rows;
}

class Guard extends Component<{ children: ReactNode }, { error: boolean }> {
  state = { error: false };
  static getDerivedStateFromError() {
    return { error: true };
  }
  render() {
    return this.state.error ? (
      <p role="alert">Не удалось построить график. Проверьте данные расчёта.</p>
    ) : (
      this.props.children
    );
  }
}

export default function Plot({ source, ...props }: ComponentProps<typeof Chart> & { source?: Spec }) {
  const rows = useMemo(
    () =>
      source && source.kind !== 'heatmap'
        ? [
            ['Серия', source.x, source.y],
            ...source.series.flatMap((s) => s.points.map((p) => [caption(s.name), ...p])),
          ]
        : csv(props.option),
    [source, props.option],
  );
  if (rows.length < 2) return <p role="status">Нет наблюдений для графика</p>;
  return (
    <div className="lab-plot">
      {props.exportable && (
        <button
          type="button"
          className="ghost sm lab-csv"
          aria-label={'Сохранить CSV: ' + props.label}
          onClick={() => downloadCSV(props.label, rows)}
        >
          CSV
        </button>
      )}
      <Guard key={props.label}>
        <Chart {...props} />
      </Guard>
    </div>
  );
}

const translated: Record<string, string> = {
  review_hist: 'Распределение числа отзывов в обучении',
  clusters: 'Размеры сегментов · K-Means',
  time_rating: 'Рейтинг Вилсона по месяцам · CatBoost',
  time_hit: 'Доля хитов по месяцам · CatBoost после калибровки',
  prediction: 'Факт и прогноз рейтинга · CatBoost',
  wilson_hist: 'Распределение рейтинга Вилсона',
  genres_f1: 'F1 по каждому жанру',
  hit_prevalence: 'Доля хитов при разных порогах отзывов',
  rating_error: 'Ошибка прогноза рейтинга',
};
export function ChartPanel({ spec: s }: { spec: Spec }) {
  const t = useChartTokens();
  const colors = theme[t.dark ? 'dark' : 'light'];
  const horizontal = s.kind === 'horizontal',
    heat = s.kind === 'heatmap';
  const categorical = ['bar', 'time', 'hist'].includes(s.kind) || horizontal;
  const title =
    translated[s.id] ?? (s.id.startsWith('fold_') ? 'Проверка по годам · ' + caption(s.y) : s.title);
  const options = useMemo<EChartsOption>(() => {
    const names =
      s.series[0]?.points.map((p) =>
        s.kind === 'hist'
          ? Number(p[0]).toLocaleString('ru-RU', { maximumFractionDigits: 3 })
          : s.task === 'genre' ? genreLabel(String(p[0])) : caption(String(p[0])),
      ) ?? [];
    if (s.kind === 'time') {
      const categories = new Set(s.series.flatMap(l => l.points.map(p => caption(String(p[0])))));
      names.splice(0, names.length, ...Array.from(categories).sort());
    }
    const category = {
      type: 'category' as const,
      data: names,
      axisLabel: { hideOverlap: true, width: 138, overflow: 'truncate' as const },
    };
    const value = { type: 'value' as const, splitLine: { lineStyle: { color: t.line } } };
    const binary = { type: 'category' as const, data: ['Не хит', 'Хит'] };
    const series: SeriesOption[] = s.series.map((l) => {
      if (heat)
        return {
          name: caption(l.name),
          type: 'heatmap',
          data: l.points,
          label: { show: true, color: t.ink },
        };
      if (s.kind === 'scatter')
        return {
          name: caption(l.name),
          type: 'scatter',
          symbolSize: 6,
          data: l.points,
          itemStyle: { opacity: 0.64 },
        };
      if (s.kind === 'time' || s.kind === 'line')
        return {
          name: caption(l.name),
          type: 'line',
          showSymbol: l.points.length < 24,
          lineStyle: { width: 2, type: ['Идеал', 'Случайная модель', 'hit_baseline'].includes(l.name) ? 'dashed' : 'solid' },
          data: categorical ? names.map(name => l.points.find(p => caption(String(p[0])) === name)?.[1] ?? null) : l.points,
          markPoint: s.optimum
            ? {
                data: [{ name: 'Оптимум', coord: s.optimum, value: s.optimum[0].toFixed(3) }],
                symbolSize: 60,
              }
            : undefined,
        };
      return {
        name: caption(l.name),
        type: 'bar',
        barMaxWidth: 28,
        data: l.points.map((p) => p[1]),
        itemStyle: { borderRadius: 3 },
      };
    });
    return {
      color: [colors['series-1'], colors['series-2'], colors['series-3'], colors['series-4'], colors.up, colors.muted],
      textStyle: { fontFamily: colors.font },
      legend: { type: 'scroll', top: 0, left: 0, right: 0, textStyle: { color: t.muted } },
      grid: { left: 6, right: 18, top: 65, bottom: 40, containLabel: true },
      tooltip: {
        trigger: heat || s.kind === 'scatter' ? 'item' : 'axis',
        confine: true,
        renderMode: 'richText',
      },
      xAxis: {
        ...(heat ? binary : categorical && !horizontal ? category : value),
        name: horizontal ? s.y : s.x,
        nameLocation: 'middle',
        nameGap: 30,
      },
      yAxis: {
        ...(heat ? binary : horizontal ? category : value),
        inverse: horizontal || heat,
        name: caption(horizontal ? s.x : s.y),
        nameGap: 10,
        nameTextStyle: { align: 'left' },
      },
      visualMap: heat
        ? {
            min: 0,
            max: Math.max(1, ...s.series.flatMap((l) => l.points.map((p) => p[2] ?? 0))),
            show: false,
            inRange: { color: [t.surface, t.s1] },
          }
        : undefined,
      series,
    };
  }, [s, t, colors, horizontal, heat, categorical]);
  return (
    <section className="ml-panel" data-chart={s.id}>
      <h2>{title}</h2>
      <Plot
        label={title}
        option={options}
        source={s}
        exportable
        height={horizontal ? Math.max(310, 32 * s.series[0].points.length + 120) : 335}
      />
    </section>
  );
}

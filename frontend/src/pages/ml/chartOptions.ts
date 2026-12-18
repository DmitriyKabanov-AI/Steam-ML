import type { EChartsOption } from 'echarts';
import type { ChartTokens } from './chartTokens';
import { fmt, fmtPct, isNum } from './format';

type LabelParam = { value?: unknown };
const label3 = (p: LabelParam) => fmt(p.value, 3);
const tipValue = (digits: number) => (v: unknown) => fmt(isNum(v) ? v : Number(v), digits);

const axisName = { fontSize: 12 };

export type ScoreRow = { name: string; baseline: boolean; pr?: number; roc?: number };

/** PR-AUC and ROC-AUC per model; the dashed line is the share of hits, i.e. the PR-AUC of random guessing. */
export function hitScoresOption(rows: ScoreRow[], prevalence: number | undefined, t: ChartTokens): EChartsOption {
  const bar = (key: 'pr' | 'roc', name: string, color: string) => ({
    name, type: 'bar' as const, barMaxWidth: 30, barGap: '12%',
    data: rows.map(r => ({ value: r[key] ?? null, itemStyle: { color, opacity: r.baseline ? 0.5 : 1, borderRadius: [4, 4, 0, 0] } })),
    label: { show: true, position: 'top' as const, formatter: label3, fontSize: 11, color: t.ink },
  });
  const series: NonNullable<EChartsOption['series']> = [bar('pr', 'PR-AUC', t.s1), bar('roc', 'ROC-AUC', t.s2)];
  if (isNum(prevalence)) {
    (series as unknown[]).push({
      name: `Доля хитов в train, ${fmtPct(prevalence, 1)}`, type: 'line', data: [], symbol: 'none',
      lineStyle: { type: 'dashed', width: 1.5, color: t.ink }, itemStyle: { color: t.ink },
      markLine: { silent: true, symbol: 'none', animation: false, label: { show: false }, lineStyle: { type: 'dashed', width: 1.5, color: t.ink }, data: [{ yAxis: prevalence }] },
    });
  }
  return {
    grid: { left: 8, right: 12, top: 48, bottom: 6, containLabel: true },
    legend: { top: 0, left: 0, itemWidth: 14, itemHeight: 10, textStyle: { color: t.ink, fontSize: 12 } },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: tipValue(4) },
    xAxis: { type: 'category', data: rows.map(r => r.name), axisLabel: { interval: 0, width: 92, overflow: 'break', lineHeight: 15, fontSize: 12 }, axisTick: { show: false } },
    yAxis: { type: 'value', min: 0, max: 1, splitNumber: 5, axisLabel: { formatter: (v: number) => fmt(v, 1) }, splitLine: { lineStyle: { color: t.line } } },
    series,
  };
}

/** Share of hits if the review threshold of the hit definition were different. */
export function thresholdOption(rows: [string, number][], current: string, t: ChartTokens): EChartsOption {
  return {
    grid: { left: 8, right: 12, top: 28, bottom: 6, containLabel: true },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: (v: unknown) => fmtPct(isNum(v) ? v / 100 : Number(v) / 100, 2) },
    xAxis: { type: 'category', name: 'Минимум отзывов за 90 дней', nameLocation: 'middle', nameGap: 32, nameTextStyle: axisName, data: rows.map(([k]) => (k === current ? `${k} (принято)` : k)), axisTick: { show: false } },
    yAxis: { type: 'value', min: 0, axisLabel: { formatter: (v: number) => `${fmt(v, 0)}%` }, splitLine: { lineStyle: { color: t.line } } },
    series: [{
      name: 'Доля хитов', type: 'bar', barMaxWidth: 46,
      data: rows.map(([k, v]) => ({ value: v * 100, itemStyle: { color: k === current ? t.s1 : t.muted, borderRadius: [4, 4, 0, 0] } })),
      label: { show: true, position: 'top', formatter: (p: LabelParam) => `${fmt(p.value, 1)}%`, fontSize: 12, color: t.ink },
    }],
  };
}

export type RegressionRow = { name: string; baseline: boolean; values: (number | undefined)[] };

/** One group of bars per metric, one bar per model, so each metric reads as model versus baseline. */
export function regressionOption(metricLabels: string[], rows: RegressionRow[], t: ChartTokens): EChartsOption {
  const palette = [t.s1, t.s2, t.s3, t.s4];
  let next = 0;
  return {
    grid: { left: 8, right: 12, top: 48, bottom: 6, containLabel: true },
    legend: { top: 0, left: 0, itemWidth: 14, itemHeight: 10, textStyle: { color: t.ink, fontSize: 12 } },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: tipValue(4) },
    xAxis: { type: 'category', data: metricLabels, axisTick: { show: false }, axisLabel: { fontSize: 13 } },
    yAxis: { type: 'value', min: (v: { min: number }) => Math.min(0, v.min), splitLine: { lineStyle: { color: t.line } }, axisLabel: { formatter: (v: number) => fmt(v, 2) } },
    series: rows.map(r => {
      const color = r.baseline ? t.muted : palette[next++ % palette.length];
      return {
        name: r.baseline ? `${r.name} (точка отсчёта)` : r.name, type: 'bar' as const, barMaxWidth: 40,
        itemStyle: { color, borderRadius: [4, 4, 0, 0] },
        data: r.values.map(v => v ?? null),
        label: { show: true, position: 'top' as const, formatter: label3, fontSize: 11, color: t.ink },
      };
    }),
  };
}

/** Horizontal bars; used for per-genre F1 and as the generic fallback for other tasks. */
export function horizontalOption(rows: [string, number][], color: string, t: ChartTokens, opts: { max?: number; digits?: number; tipName: string }): EChartsOption {
  const digits = opts.digits ?? 3;
  return {
    grid: { left: 8, right: 44, top: 8, bottom: 8, containLabel: true },
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: tipValue(4) },
    xAxis: { type: 'value', min: 0, ...(opts.max !== undefined ? { max: opts.max } : {}), axisLabel: { formatter: (v: number) => fmt(v, 1) }, splitLine: { lineStyle: { color: t.line } } },
    yAxis: { type: 'category', inverse: true, data: rows.map(([k]) => k), axisTick: { show: false }, axisLabel: { width: 130, overflow: 'truncate', fontSize: 12 } },
    series: [{
      name: opts.tipName, type: 'bar', barMaxWidth: 16, itemStyle: { color, borderRadius: [0, 4, 4, 0] },
      data: rows.map(([, v]) => v),
      label: { show: true, position: 'right', formatter: (p: LabelParam) => fmt(p.value, digits), fontSize: 11, color: t.ink },
    }],
  };
}

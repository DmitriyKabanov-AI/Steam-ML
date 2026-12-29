import { useMemo } from 'react';
import { useSearchParams } from 'react-router-dom';
import Chart from './analysis/Plot';
import { Icon, Rank } from '../../components/ui';
import { LoadState, genreLabel, useLoad } from '../Analytics';
import type { MarketData } from '../Analytics';
import { horizontalOption } from './chartOptions';
import { useChartTokens } from './chartTokens';
import type { ChartTokens } from './chartTokens';
import { fmt, fmtInt, isNum } from './format';
import SummaryCards from './SummaryCards';
import type { EChartsOption } from 'echarts';

type Annual = MarketData['annual'][number];

const releasesOption = (rows: Annual[], t: ChartTokens): EChartsOption => ({
  grid: { left: 8, right: 16, top: 24, bottom: rows.length > 15 ? 58 : 8, containLabel: true },
  tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: (v: unknown) => fmtInt(isNum(v) ? v : Number(v)) },
  xAxis: { type: 'category', data: rows.map(r => String(r.year)), axisLabel: { hideOverlap: true }, axisTick: { show: false } },
  yAxis: { type: 'value', minInterval: 1, axisLabel: { formatter: (v: number) => fmtInt(v) }, splitLine: { lineStyle: { color: t.line } } },
  dataZoom: rows.length > 15 ? [{ type: 'inside' }, { type: 'slider', height: 18, bottom: 4 }] : [],
  series: [{ name: 'Релизы', type: 'bar', barMaxWidth: 34, data: rows.map(r => r.releases), itemStyle: { color: t.s1, borderRadius: [4, 4, 0, 0] } }],
});

const ratingOption = (rows: Annual[], t: ChartTokens): EChartsOption => ({
  grid: { left: 8, right: 20, top: 24, bottom: 8, containLabel: true },
  tooltip: { trigger: 'axis', valueFormatter: (v: unknown) => fmt(isNum(v) ? v : Number(v), 3) },
  xAxis: { type: 'category', data: rows.map(r => String(r.year)), boundaryGap: false, axisLabel: { hideOverlap: true } },
  yAxis: { type: 'value', min: 0, max: 1, axisLabel: { formatter: (v: number) => fmt(v, 2) }, splitLine: { lineStyle: { color: t.line } } },
  series: [{ name: 'Рейтинг Вилсона', type: 'line', data: rows.map(r => r.rating), symbolSize: 6, lineStyle: { width: 3, color: t.s2 }, itemStyle: { color: t.s2 } }],
});

export default function MarketSection() {
  const t = useChartTokens();
  const load = useLoad<MarketData>('/dashboard/market');
  const d = load.data;
  const [params, setParams] = useSearchParams();
  const update = (patch: Record<string,string>) => {
    const next = new URLSearchParams(params);
    for (const [k,v] of Object.entries(patch)) {
      if (v === 'all') next.delete(k); else next.set(k,v);
    }
    setParams(next, {replace:true});
  };
  const years = useMemo(() => [...new Set((d?.annual ?? []).map(r => r.year))].sort((a, b) => b - a), [d]);
  const genres = useMemo(() => [...new Set((d?.genres ?? []).map(r => r.genre))].sort((a, b) => genreLabel(a).localeCompare(genreLabel(b), 'ru')), [d]);
  const year = years.some(y=>String(y)===params.get('year')) ? params.get('year')! : 'all';
  const genre = genres.find(g=>g===params.get('genre')) ?? 'all';
  const annual = useMemo(() => genre === 'all' ? (d?.annual ?? []) : (d?.genres ?? []).filter(r => r.genre === genre).sort((a, b) => a.year - b.year), [d, genre]);
  const selected = annual.filter(r => year === 'all' || String(r.year) === year);
  const byYear = useMemo(() => [...selected].filter(r => Number.isFinite(r.releases)).sort((a, b) => a.year - b.year), [selected]);
  const rated = useMemo(() => byYear.filter(r => isNum(r.rating)), [byYear]);
  const ranking = useMemo<[string, number][]>(() => {
    const totals = new Map<string, number>();
    for (const r of d?.genres ?? []) if (year === 'all' || String(r.year) === year) totals.set(r.genre, (totals.get(r.genre) ?? 0) + r.releases);
    return [...totals].sort((a, b) => b[1] - a[1]).slice(0, 12).map(([g, v]) => [genreLabel(g), v]);
  }, [d, year]);
  const saturation = useMemo<[string, number][]>(() => (d?.saturation ?? []).slice(0, 12).map(r => [genreLabel(r.genre), r.releases]), [d]);

  const releasesOpt = useMemo(() => releasesOption(byYear, t), [byYear, t]);
  const ratingOpt = useMemo(() => ratingOption(rated, t), [rated, t]);
  const rankingOpt = useMemo(() => horizontalOption(ranking, t.s1, t, { tipName: 'Релизы', digits: 0 }), [ranking, t]);
  const saturationOpt = useMemo(() => horizontalOption(saturation, t.s2, t, { tipName: 'Релизы', digits: 0 }), [saturation, t]);

  return (
    <div className="ml-body">
      <LoadState error={load.error} loading={!d} reload={load.reload} />
      {d && (
        <>
          <section className="ml-panel ml-filters" aria-label="Фильтры рынка">
            <label>Год релиза
              <select value={year} onChange={e => update({year:e.target.value})}>
                <option value="all">Все годы</option>
                {years.map(y => <option key={y} value={y}>{y}</option>)}
              </select>
            </label>
            <label>Жанр (график релизов)
              <select value={genre} onChange={e => update({genre:e.target.value})}>
                <option value="all">Все жанры</option>
                {genres.map(g => <option key={g} value={g}>{genreLabel(g)}</option>)}
              </select>
            </label>
            <button type="button" className="ghost" disabled={year === 'all' && genre === 'all'} onClick={() => { update({year:'all',genre:'all'}); }}><Icon name="reset" size={16} />Сбросить фильтры</button>
          </section>

          <SummaryCards label="Итоги по рынку" items={[
            { label: 'Релизы по фильтрам', value: fmtInt(selected.reduce((s, r) => s + r.releases, 0)), hint: genre === 'all' ? 'Уникальные игры по годам' : 'Игры выбранного жанра' },
            { label: 'Годы в выборке', value: fmtInt(years.length), hint: 'Все опубликованные годы' },
            { label: 'Жанровые категории', value: fmtInt(genres.length), hint: 'Включая категории ПО' },
          ]} />

          <div className="ml-grid-2">
            <section className="ml-panel" aria-labelledby="ml-mk-releases">
              <div className="ml-block-head"><h2 id="ml-mk-releases">Релизы по годам</h2><p>{genre === 'all' ? 'Все жанры' : genreLabel(genre)}, {year === 'all' ? 'все годы' : year}.</p></div>
              {byYear.length ? <Chart exportable label="Количество релизов по годам" height={280} option={releasesOpt} /> : <p className="ml-note">Нет данных за выбранный период.</p>}
            </section>
            <section className="ml-panel" aria-labelledby="ml-mk-rating">
              <div className="ml-block-head"><h2 id="ml-mk-rating">Средний рейтинг Вилсона по годам</h2><p>Осторожная оценка рейтинга по шкале от 0 до 1.</p></div>
              {rated.length ? <Chart exportable label="Средний рейтинг Вилсона по годам" height={280} option={ratingOpt} /> : <p className="ml-note">Нет рейтингов за выбранный период.</p>}
            </section>
            <section className="ml-panel" aria-labelledby="ml-mk-genres">
              <div className="ml-block-head"><h2 id="ml-mk-genres">Популярные жанры</h2><p>По числу релизов, {year === 'all' ? 'все годы' : year}. Игра может относиться к нескольким жанрам.</p></div>
              {ranking.length ? <Chart exportable label="Жанры по количеству релизов" height={Math.max(240, ranking.length * 30 + 40)} option={rankingOpt} /> : <p className="ml-note">Нет данных.</p>}
            </section>
            <section className="ml-panel" aria-labelledby="ml-mk-sat">
              <div className="ml-block-head"><h2 id="ml-mk-sat">Жанры за последние 365 дней выборки</h2><p>Исторический срез, а не последние 365 дней от сегодняшней даты. Фильтры не применяются.</p></div>
              {saturation.length ? <Chart exportable label="Жанры за последние 365 дней выборки" height={Math.max(240, saturation.length * 30 + 40)} option={saturationOpt} /> : <p className="ml-note">Нет данных.</p>}
            </section>
          </div>

          <div className="ml-grid-2">
            <section className="ml-panel" aria-labelledby="ml-mk-annual">
              <div className="ml-block-head"><h2 id="ml-mk-annual">Таблица по годам</h2></div>
              <div className="ml-scroll" tabIndex={0} role="region" aria-label="Таблица релизов по годам, прокручивается по горизонтали">
                <table className="ml-table plain">
                  <caption className="sr-only">Релизы и средний рейтинг Вилсона по годам</caption>
                  <thead><tr><th scope="col" className="c-model">Год</th><th scope="col">Релизы</th><th scope="col">Рейтинг Вилсона</th></tr></thead>
                  <tbody>{selected.map(r => <tr key={r.year}><th scope="row" className="c-model">{r.year}</th><td>{fmtInt(r.releases)}</td><td>{fmt(r.rating, 3)}</td></tr>)}</tbody>
                </table>
              </div>
            </section>
            <section className="ml-panel" aria-labelledby="ml-mk-dev">
              <div className="ml-block-head"><h2 id="ml-mk-dev">Студии с высоким рейтингом</h2><p>Вся опубликованная история, минимум три релиза. Фильтры не применяются.</p></div>
              {d.developers?.length ? (
                <div className="ml-scroll" tabIndex={0} role="region" aria-label="Таблица студий, прокручивается по горизонтали">
                  <table className="ml-table plain">
                    <caption className="sr-only">Студии с высоким средним рейтингом Вилсона</caption>
                    <thead><tr><th scope="col" className="c-rank">Место</th><th scope="col" className="c-model">Студия</th><th scope="col">Релизы</th><th scope="col">Рейтинг Вилсона</th></tr></thead>
                    <tbody>{d.developers.map((r, i) => <tr key={`${r.developer}-${i}`}><td className="c-rank"><Rank n={i + 1} best={i === 0} /></td><th scope="row" className="c-model">{r.developer}</th><td>{fmtInt(r.releases)}</td><td>{fmt(r.rating, 3)}</td></tr>)}</tbody>
                  </table>
                </div>
              ) : <p className="ml-note">Нет данных о студиях.</p>}
            </section>
          </div>
          <p className="ml-note">Источник: историческая выборка, опубликованная через /dashboard/market. Показатели описывают прошлые релизы и не прогнозируют будущие.</p>
        </>
      )}
    </div>
  );
}

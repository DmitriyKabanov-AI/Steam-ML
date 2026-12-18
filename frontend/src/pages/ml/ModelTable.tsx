import { useMemo, useState } from 'react';
import { Rank, useFlip } from '../../components/ui';
import { directionArrow, directionText, fmtMetric, metricInfo, metricName } from './metricsDictionary';
import { bestPerMetric, compareModels, hasReport, keysInUse, metricValue } from './logic';
import type { Metrics, ModelDef, TaskDef } from './types';

type SortDir = 'best' | 'worst';

export default function ModelTable({ task, metrics, models, selectedId, onSelect }: { task: TaskDef; metrics: Metrics; models: ModelDef[]; selectedId: string; onSelect: (id: string) => void }) {
  const [sortKey, setSortKey] = useState(task.primary);
  const [dir, setDir] = useState<SortDir>('best');
  const [showPending, setShowPending] = useState(false);

  const keys = useMemo(() => keysInUse(task, metrics, models), [task, metrics, models]);
  const key = keys.includes(sortKey) ? sortKey : task.primary;
  const pending = models.filter(r => !hasReport(metrics, task, r.id));
  const visible = models.filter(r => showPending || hasReport(metrics, task, r.id));
  const order = key === task.primary ? [key, ...task.tiebreak] : [key];

  // Merit order decides the place; the arrow only flips how rows are listed.
  const byMerit = useMemo(() => [...visible].filter(r => metricValue(metrics, r.id, key) !== undefined).sort((a, b) => compareModels(metrics, order, a, b)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [visible.map(r => r.id).join('|'), metrics, key]);
  const measured = dir === 'best' ? byMerit : [...byMerit].reverse();
  const missing = visible.filter(r => metricValue(metrics, r.id, key) === undefined);
  const rows = [...measured, ...missing];
  const best = useMemo(() => bestPerMetric(metrics, models, keys), [metrics, models, keys]);
  const flip = useFlip<HTMLTableSectionElement>(`${key}|${dir}|${showPending}`);

  const onSort = (k: string) => {
    if (k === key) setDir(d => (d === 'best' ? 'worst' : 'best'));
    else { setSortKey(k); setDir('best'); }
  };
  const ariaSort = (k: string): 'ascending' | 'descending' | 'none' => {
    if (k !== key) return 'none';
    const lower = metricInfo(k).lower;
    return (dir === 'best') === lower ? 'ascending' : 'descending';
  };

  return (
    <section className="ml-panel" aria-labelledby="ml-table-title">
      <div className="ml-block-head">
        <h2 id="ml-table-title">Сравнение моделей на test</h2>
        <p>Нажмите на заголовок столбца, чтобы отсортировать; повторное нажатие меняет порядок. Нажмите на модель, чтобы увидеть её метрики выше.</p>
      </div>
      {pending.length > 0 && (
        <label className="ml-check">
          <input type="checkbox" checked={showPending} onChange={e => setShowPending(e.target.checked)} />
          Показывать модели без отчёта ({pending.length})
        </label>
      )}
      <div className="ml-scroll" tabIndex={0} role="region" aria-label="Таблица сравнения моделей, прокручивается по горизонтали">
        <table className="ml-table">
          <caption className="sr-only">Метрики моделей на test. Лучшее значение в каждом столбце подчёркнуто. Модель без отчёта показана прочерками.</caption>
          <thead>
            <tr>
              <th scope="col" className="c-rank">Место</th>
              <th scope="col" className="c-model">Модель</th>
              {keys.map(k => (
                <th key={k} scope="col" className={k === key ? 'is-sorted' : ''} aria-sort={ariaSort(k)}>
                  <button type="button" className="ml-sort" onClick={() => onSort(k)} title={`${metricInfo(k).hint} Нажмите, чтобы отсортировать.`}>
                    {metricName(k)}<span className="ml-dir" aria-hidden="true">{directionArrow(k)}</span>
                    <span className="sr-only">, {directionText(k)}</span>
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody ref={flip}>
            {rows.map(r => {
              const place = byMerit.findIndex(x => x.id === r.id);
              const reported = hasReport(metrics, task, r.id);
              return (
                <tr key={r.id} data-flip={r.id} className={(selectedId === r.id ? 'is-selected ' : '') + (r.baseline ? 'is-baseline ' : '') + (reported ? '' : 'is-pending')}>
                  <td className="c-rank">{place >= 0 ? <Rank n={place + 1} best={place === 0} /> : <span className="rank empty" title="Нет отчёта">{'\u2014'}</span>}</td>
                  <th scope="row" className="c-model">
                    {reported ? (
                      <button type="button" className="ml-model-btn" aria-pressed={selectedId === r.id} onClick={() => onSelect(r.id)}>
                        <b>{r.name}</b>
                        <small>{r.family}{r.baseline ? ', точка отсчёта' : ''}</small>
                      </button>
                    ) : (
                      <span className="ml-model-btn static"><b>{r.name}</b><small>Нет отчёта</small></span>
                    )}
                  </th>
                  {keys.map(k => {
                    const v = metricValue(metrics, r.id, k);
                    const isBest = v !== undefined && best[k] !== undefined && Math.abs(v - (best[k] as number)) < 1e-12;
                    return (
                      <td key={k} className={(isBest ? 'is-best ' : '') + (k === key ? 'is-sorted' : '')} title={v === undefined ? 'Метрика не опубликована' : String(v)}>
                        {fmtMetric(k, v)}
                        {isBest && <span className="sr-only"> (лучшее значение)</span>}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="ml-note">Подсветка показывает наибольшее или наименьшее значение в столбце, а не статистически доказанное превосходство. Строка «точка отсчёта» — baseline.</p>
    </section>
  );
}

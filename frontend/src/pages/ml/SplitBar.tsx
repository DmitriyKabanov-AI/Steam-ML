import type { CSSProperties } from 'react';
import { fmt, fmtInt, fmtPct, isNum } from './format';
import { asRec } from './logic';
import type { Rec } from './types';

const PARTS: [string, string, string][] = [
  ['train', 'Обучение', 'var(--series-2)'],
  ['calibration', 'Калибровка', 'var(--series-3)'],
  ['validation', 'Валидация', 'var(--series-4)'],
  ['test', 'Тест', 'var(--series-1)'],
];

const text = (v: unknown): string | undefined => (typeof v === 'string' && v.trim() ? v.trim() : typeof v === 'number' && Number.isFinite(v) ? String(v) : undefined);

function period(split: Rec, key: string): string | undefined {
  const own = asRec(asRec(split.periods)[key]);
  const from = text(split[`${key}_start`]) ?? text(split[`${key}_from`]) ?? text(own.start) ?? text(own.from);
  const to = text(split[`${key}_end`]) ?? text(split[`${key}_to`]) ?? text(own.end) ?? text(own.to);
  return from || to ? `${from ?? '\u2014'} \u2014 ${to ?? '\u2014'}` : undefined;
}

export default function SplitBar({ split, shared }: { split: Rec; shared: boolean }) {
  const parts = PARTS.filter(([k]) => isNum(split[k]) && (split[k] as number) > 0).map(([k, label, color]) => ({ k, label, color, n: split[k] as number, period: period(split, k) }));
  const total = parts.reduce((s, p) => s + p.n, 0);
  if (!total) return null;
  const summary = parts.map(p => `${p.label}: ${fmtInt(p.n)} игр, ${fmtPct(p.n / total, 1)}`).join('; ');
  return (
    <section className="ml-panel" aria-labelledby="ml-split-title">
      <div className="ml-block-head">
        <h2 id="ml-split-title">Разбиение выборки</h2>
        <p>{shared ? 'Общее для прогнозных моделей успешности и рейтинга.' : 'Разбиение, указанное в отчёте выбранной модели.'} Всего {fmtInt(total)} игр.</p>
      </div>
      <div className="ml-split-track" role="img" aria-label={`Разбиение выборки. ${summary}`}>
        {parts.map(p => <span key={p.k} style={{ width: `${(p.n / total) * 100}%`, background: p.color }} />)}
      </div>
      <dl className="ml-split-legend" style={{ '--cols': Math.min(parts.length, 4) } as CSSProperties}>
        {parts.map(p => (
          <div key={p.k}>
            <dt><i style={{ background: p.color }} aria-hidden="true" />{p.label}</dt>
            <dd><b>{fmtInt(p.n)}</b><span>{fmt((p.n / total) * 100, 1)}%</span></dd>
            {p.period && <dd className="ml-split-period">{p.period}</dd>}
          </div>
        ))}
      </dl>
      <p className="ml-note">Игры упорядочены по дате релиза: модель учится на ранних, калибруется и проверяется на более поздних. Так будущее не попадает в обучение, а оценка на test честнее случайного разбиения.</p>
    </section>
  );
}

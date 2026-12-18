import type { CSSProperties } from 'react';

export type Summary = { label: string; value: string; hint?: string };

/** Totals shown above charts in the market and data sections: same card shape as the metric cards. */
export default function SummaryCards({ items, label }: { items: Summary[]; label: string }) {
  return (
    <ul className="ml-kpis" role="list" aria-label={label}>
      {items.map((s, i) => (
        <li className="ml-kpi" key={s.label} style={{ '--i': Math.min(i, 7) } as CSSProperties}>
          <span className="ml-kpi-name">{s.label}</span>
          <strong className="ml-kpi-value" title={s.value === '\u2014' ? 'Нет данных в отчёте' : undefined}>{s.value}</strong>
          {s.hint && <span className="ml-kpi-dir">{s.hint}</span>}
        </li>
      ))}
    </ul>
  );
}

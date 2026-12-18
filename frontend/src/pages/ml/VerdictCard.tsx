import { directionArrow, directionText, fmtMetric, metricInfo, metricName } from './metricsDictionary';
import { Mark, StatusBadge, toneWord } from './parts';
import type { TaskDef, Verdict } from './types';

type BarRow = { name: string; value: number; baseline: boolean };

function Bars({ rows, metricKey }: { rows: BarRow[]; metricKey: string }) {
  const info = metricInfo(metricKey);
  const domain = info.unit01 ? 1 : Math.max(...rows.map(r => Math.abs(r.value))) * 1.15 || 1;
  return (
    <div className="ml-bars" role="group" aria-label={`${info.name} на одной шкале`}>
      {rows.map(r => (
        <div className="ml-bar-row" key={r.name}>
          <span className="ml-bar-name">{r.name}</span>
          <div className="ml-bar-track" role="img" aria-label={`${r.name}: ${fmtMetric(metricKey, r.value)}`}>
            <i className={r.baseline ? 'base' : ''} style={{ width: `${Math.min(100, Math.max(0, (r.value / domain) * 100))}%` }} />
          </div>
          <b className="ml-bar-val">{fmtMetric(metricKey, r.value)}</b>
        </div>
      ))}
      {info.unit01 && (
        <div className="ml-bar-axis" aria-hidden="true">
          <span>{info.lower ? '0, идеал' : '0'}</span>
          <span>{info.lower ? '1' : '1, идеал'}</span>
        </div>
      )}
    </div>
  );
}

export default function VerdictCard({ task, verdict }: { task: TaskDef; verdict: Verdict }) {
  const { best, bestValue, baseline, baselineValue, challenger, challengerValue, gain } = verdict;
  const key = task.primary;
  const rows: BarRow[] = [];
  if (baseline && baselineValue !== undefined) rows.push({ name: baseline.name, value: baselineValue, baseline: true });
  const other = challenger && challengerValue !== undefined ? { m: challenger, v: challengerValue } : baseline?.id !== best.id ? { m: best, v: bestValue } : undefined;
  if (other) rows.push({ name: other.m.name, value: other.v, baseline: false });
  if (!rows.length) rows.push({ name: best.name, value: bestValue, baseline: !!best.baseline });

  return (
    <section className="ml-panel ml-verdict" aria-labelledby="ml-verdict-title">
      <div className="ml-verdict-main">
        <div className="ml-tags">
          <span className="ml-chip">{task.subtitle}</span>
          <StatusBadge status="published" />
          {best.baseline && <span className="ml-chip">точка отсчёта</span>}
        </div>
        <h2 id="ml-verdict-title">{best.name}</h2>
        <p className="ml-verdict-sub">Лучшая по {metricName(key)} на test, семейство «{best.family}».</p>
        <p className="ml-headline">{verdict.headline}</p>
        {verdict.support && <p className="ml-support">{verdict.support}</p>}
        {verdict.tieNote && <p className="ml-support">{verdict.tieNote}</p>}
        {verdict.trust.length > 0 && (
          <ul className="ml-trust" role="list">
            {verdict.trust.map((t, i) => (
              <li key={i}><Mark tone={t.tone} /><span><span className="sr-only">{toneWord[t.tone]}: </span>{t.text}</span></li>
            ))}
          </ul>
        )}
      </div>
      <div className="ml-verdict-scale">
        <div className="ml-score">
          <strong>{fmtMetric(key, bestValue)}</strong>
          <span>{metricName(key)}, {directionArrow(key)} {directionText(key)}</span>
        </div>
        <Bars rows={rows} metricKey={key} />
        {gain && (
          <div className={`ml-gain ${gain.tone}`}>
            <strong>{gain.display}</strong>
            <span>{gain.caption}{challenger && challenger.id !== best.id ? `: «${challenger.name}»` : ''}</span>
          </div>
        )}
      </div>
    </section>
  );
}

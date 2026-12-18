import type { CSSProperties, ReactNode } from 'react';
import { fmtMetric, directionArrow, directionText, metricInfo, metricName } from './metricsDictionary';
import { fmtSigned } from './format';
import { InfoTip } from './parts';
import { deltaTone, keysInUse, metricValue } from './logic';
import type { Metrics, ModelDef, TaskDef } from './types';

const GLYPH = { up: '\u25b2', down: '\u25bc' } as const;

export default function MetricCards({ task, metrics, models, selected, baseline }: { task: TaskDef; metrics: Metrics; models: ModelDef[]; selected: ModelDef; baseline?: ModelDef }) {
  const keys = keysInUse(task, metrics, models);
  return (
    <section className="ml-block" aria-labelledby="ml-kpi-title">
      <div className="ml-block-head">
        <h2 id="ml-kpi-title">Метрики модели «{selected.name}»</h2>
        <p>Разница считается относительно baseline на том же test.</p>
      </div>
      <ul className="ml-kpis" role="list">
        {keys.map((k, i) => {
          const info = metricInfo(k);
          const v = metricValue(metrics, selected.id, k);
          const b = baseline ? metricValue(metrics, baseline.id, k) : undefined;
          let delta: ReactNode;
          if (v === undefined) delta = <span className="ml-delta flat">нет в отчёте</span>;
          else if (baseline && selected.id === baseline.id) delta = <span className="ml-delta flat">точка отсчёта</span>;
          else if (b === undefined) delta = <span className="ml-delta flat">baseline без значения</span>;
          else {
            const d = v - b;
            const tone = deltaTone(d, info.lower);
            delta = (
              <span className={`ml-delta ${tone}`}>
                <span aria-hidden="true">{d === 0 ? '' : d > 0 ? GLYPH.up : GLYPH.down} </span>
                {fmtSigned(d, info.digits)} к baseline
                <span className="sr-only">{tone === 'good' ? ', лучше baseline' : tone === 'bad' ? ', хуже baseline' : ', без изменений'}</span>
              </span>
            );
          }
          return (
            <li className="ml-kpi" key={k} style={{ '--i': Math.min(i, 7) } as CSSProperties}>
              <div className="ml-kpi-head">
                <span className="ml-kpi-name">{metricName(k)}</span>
                <InfoTip label={metricName(k)}>{info.hint}</InfoTip>
              </div>
              <strong className="ml-kpi-value" title={v === undefined ? 'Метрика не опубликована' : undefined}>{fmtMetric(k, v)}</strong>
              <span className="ml-kpi-dir">{directionArrow(k)} {directionText(k)}</span>
              {delta}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

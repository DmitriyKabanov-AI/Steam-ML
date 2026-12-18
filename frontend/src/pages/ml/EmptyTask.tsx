import { Icon } from '../../components/ui';
import { metricInfo } from './metricsDictionary';
import { StatusBadge } from './parts';
import type { TaskDef, TaskStatus } from './types';

/** A task with no published metrics: say what it is, how it will be judged, and draw nothing. */
export default function EmptyTask({ task, status }: { task: TaskDef; status: TaskStatus }) {
  return (
    <div className="ml-body" key={task.id}>
      <section className="ml-panel ml-empty" aria-labelledby="ml-empty-title">
        <div className="ml-empty-head">
          <Icon name={task.icon} size={24} />
          <div>
            <div className="ml-tags"><span className="ml-chip">{task.subtitle}</span><StatusBadge status={status === 'published' ? 'none' : status} /></div>
            <h2 id="ml-empty-title">{task.name}: метрик пока нет</h2>
          </div>
        </div>
        <p className="ml-lead">{task.purpose}</p>
        <p>{task.method}</p>
        <p className="ml-note">В отчёте нет измеренных значений, поэтому цифры и графики не показаны. Отсутствие метрики не означает нулевое качество.</p>
      </section>
      <div className="ml-grid-2">
        <section className="ml-panel" aria-labelledby="ml-upcoming-title">
          <div className="ml-block-head"><h2 id="ml-upcoming-title">Какие метрики появятся</h2></div>
          <dl className="ml-reading single">
            {task.upcoming.map(k => (
              <div key={k}>
                <dt>{metricInfo(k).name}</dt>
                <dd>{metricInfo(k).hint}</dd>
              </div>
            ))}
          </dl>
        </section>
        <section className="ml-panel" aria-labelledby="ml-catalog-title">
          <div className="ml-block-head"><h2 id="ml-catalog-title">Модели в каталоге</h2></div>
          <ul className="ml-catalog" role="list">
            {task.models.map(r => (
              <li key={r.id}>
                <div><b>{r.name}</b><small>{r.description}</small></div>
                <span className="ml-badge none">Ожидает отчёт</span>
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}

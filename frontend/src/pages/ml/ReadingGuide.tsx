import type { TaskDef } from './types';

export default function ReadingGuide({ task }: { task: TaskDef }) {
  if (!task.reading.length) return null;
  return (
    <section className="ml-panel" aria-labelledby="ml-reading-title">
      <div className="ml-block-head">
        <h2 id="ml-reading-title">Как читать и ограничения</h2>
        <p>{task.method}</p>
      </div>
      <dl className="ml-reading">
        {task.reading.map(r => (
          <div key={r.term}>
            <dt>{r.term}</dt>
            <dd>{r.text}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

import { useState } from 'react';
import { Icon } from '../../components/ui';

/** The SHAP figure is published as a PNG by the API; it shows influence on the model, not cause and effect. */
export default function ShapPanel({ task }: { task: 'hit' | 'rating' }) {
  const [broken, setBroken] = useState(false);
  if (broken) return null;
  const src = `/dashboard/shap/${task}`;
  return (
    <section className="ml-panel" aria-labelledby={`ml-shap-${task}`}>
      <div className="ml-block-head ml-row">
        <div>
          <h2 id={`ml-shap-${task}`}>Какие признаки двигают оценку: SHAP</h2>
          <p>Глобальная важность признаков CatBoost. Это вклад в оценку модели, а не причинная связь.</p>
        </div>
        <a className="button ghost sm" href={src} target="_blank" rel="noreferrer">Открыть PNG<Icon name="external" size={14} /></a>
      </div>
      <img className="ml-shap" src={src} alt="Столбчатая диаграмма глобальной важности признаков SHAP для выбранной модели" loading="lazy" onError={() => setBroken(true)} />
    </section>
  );
}

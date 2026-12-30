import { useMemo } from 'react';
import Chart from '../../components/Chart';
import { Icon } from '../../components/ui';
import { LoadState, useLoad } from '../Analytics';
import type { OverviewData } from '../Analytics';
import { horizontalOption } from './chartOptions';
import { useChartTokens } from './chartTokens';
import { fmt, fmtInt, fmtPct, isNum } from './format';
import SparkPanel from './SparkPanel';
import { asRec } from './logic';
import ModelDataPanel from './ModelDataPanel';
import { dataMetrics, type DataSnapshot, type ModelDataContext } from './modelData';
import SummaryCards from './SummaryCards';
import type { Metrics } from './types';

const STEPS: [string, string][] = [
  ['Исторические источники', 'Hugging Face и два датасета Kaggle. Потоковое чтение, профилирование и проверка данных.'],
  ['Сбор Steam API', 'Публичные агрегаты отзывов за первые 90 дней, контрольные точки SQLite. Airflow: раз в два месяца.'],
  ['Подготовка признаков', 'PySpark и Parquet: дедупликация, временные окна, признаки истории студий и жанров.'],
  ['Обучение и проверка', 'CatBoost, TF-IDF, Sentence Transformers, временное разбиение, калибровка и SHAP.'],
  ['Публикация', 'После проверки новой версии: ClickHouse, модели и поисковый индекс. FastAPI обслуживает текущую версию.'],
];
const STACK: [string, string][] = [['Обработка', 'Python, PySpark'], ['Хранение', 'Parquet, SQLite, ClickHouse'], ['Модели', 'CatBoost, scikit-learn'], ['Текст', 'Sentence Transformers'], ['Оркестрация', 'Airflow'], ['Интерфейс', 'React, TypeScript, FastAPI']];
// Airflow and JupyterLab are published beside the API (see docker-compose.yml).
// Engine and ClickHouse have no externally published UI/port; link to their service definitions instead.
function serviceLinks(): {label:string;href:string;detail:string}[] {
  const host = new URL(window.location.origin);
  const local = (port:string,path:string) => {
    const url = new URL(host); url.port = port; url.pathname = path; return url.href;
  };
  const compose = 'https://github.com/DmitriyKabanov-AI/Steam-ML/blob/main/docker-compose.yml';
  return [
    {label:'Frontend · Steam Launch Radar',href:new URL('/#/',host).href,detail:'Интерфейс'},
    {label:'FastAPI · Swagger',href:new URL('/docs',host).href,detail:'API'},
    {label:'Airflow',href:local('18477','/'),detail:'Оркестрация'},
    {label:'JupyterLab',href:local('18478','/lab'),detail:'Ноутбуки'},
    {label:'ClickHouse',href:compose+'#L53-L68',detail:'Внутренний сервис · конфигурация'},
    {label:'Engine · Python / Spark',href:compose+'#L69-L76',detail:'Внутренний сервис · конфигурация'},
  ];
}

export default function DataSection({ published, snapshot, historical, loading, snapshotError, reload }: {
  published?: Metrics; snapshot?: DataSnapshot; historical: boolean; loading: boolean; snapshotError?: string; reload: () => void;
}) {
  const metrics = useMemo(() => dataMetrics(published ?? {}, snapshot, historical), [published, snapshot, historical]);
  const t = useChartTokens();
  const load = useLoad<OverviewData>('/dashboard/overview');
  const d = load.data;
  const context = useLoad<ModelDataContext>('/dashboard/model-data-context');
  const spark = asRec(metrics.spark);
  const sizes = useMemo<[string, number][]>(() => (isNum(d?.core_games) && isNum(d?.indexed_games) ? [['Игры с метками', d.core_games], ['Игры в индексе', d.indexed_games]] : []), [d]);
  const sizeOpt = useMemo(() => horizontalOption(sizes, t.s1, t, { tipName: 'Игры', digits: 0 }), [sizes, t]);
  const hitShare = isNum(d?.core_games) && d.core_games > 0 && isNum(d?.hits) ? d.hits / d.core_games : undefined;
  const coverage = d?.label_summary?.complete_review_coverage;

  return (
    <div className="ml-body">
      {loading && !snapshot && !published ? <LoadState error="" loading reload={reload} /> : <>
        {snapshotError && <div className="notice compact">{historical ? snapshotError : 'Снимок аналитики недоступен. Показаны метрики опубликованной модели, если они есть.'} <button type="button" className="sm" onClick={reload}>Повторить</button></div>}
        <ModelDataPanel metrics={metrics} snapshot={snapshot} context={!historical && snapshot?.source !== 'synthetic' ? context.data : undefined} />
        {historical || snapshot?.source === 'synthetic'
          ? <div className="notice compact">Телеметрия Spark и текущие витрины не смешиваются с {historical ? 'выбранным историческим' : 'синтетическим'} расчётом.</div>
          : <SparkPanel spark={spark} overview={d} />}
      </>}
      {!historical && snapshot?.source !== 'synthetic' && <LoadState error={load.error} loading={!d} reload={load.reload} />}
      {!historical && snapshot?.source !== 'synthetic' && d && (
        <>
          <SummaryCards label="Объём опубликованных данных" items={[
            { label: 'Строки отзывов (скан)', value: fmtInt(d.review_rows), hint: 'Сумма сканов, возможны пересечения' },
            { label: 'Основной источник', value: fmtInt(d.primary_review_rows), hint: 'Строки основного архива отзывов' },
            { label: 'Игры в источнике', value: fmtInt(d.source_game_rows), hint: 'Профиль исторического каталога' },
            { label: 'Игры с метками', value: fmtInt(d.core_games), hint: 'Опубликованные записи ClickHouse' },
            { label: 'Поисковый индекс', value: fmtInt(d.indexed_games), hint: 'Опубликованные записи векторов' },
            { label: 'Отзывы в целевых окнах', value: fmtInt(d.label_reviews), hint: 'По опубликованной выборке' },
          ]} />

          <div className="ml-grid-2">
            {sizes.length > 0 && (
              <section className="ml-panel" aria-labelledby="ml-d-sizes">
                <div className="ml-block-head"><h2 id="ml-d-sizes">Размер опубликованных витрин</h2><p>Профилирование источников и витрины ClickHouse. Это не текущий статус DAG.</p></div>
                <Chart exportable label="Размер опубликованных витрин" height={200} option={sizeOpt} />
                <p className="sr-only">{sizes.map(([k, v]) => `${k}: ${fmtInt(v)}`).join('; ')}.</p>
              </section>
            )}
            <section className="ml-panel" aria-labelledby="ml-d-facts">
              <div className="ml-block-head"><h2 id="ml-d-facts">Что известно об источниках</h2></div>
              <dl className="ml-facts">
                <div><dt>Срез отзывов</dt><dd>{d.label_summary?.review_snapshot || '\u2014'}</dd></div>
                <div><dt>Даты отзывов</dt><dd>{d.review_dates?.min || '\u2014'} \u2014 {d.review_dates?.max || '\u2014'}</dd></div>
                <div><dt>Даты размеченных релизов</dt><dd>{d.first_release || '\u2014'} \u2014 {d.last_release || '\u2014'}</dd></div>
                <div><dt>Доля хитов (опубликовано)</dt><dd>{fmtPct(hitShare, 1)}</dd></div>
                <div><dt>Средний рейтинг Вилсона</dt><dd>{fmt(d.mean_rating, 3)}</dd></div>
                <div><dt>Полное покрытие отзывов</dt><dd>{coverage === true ? 'Подтверждено' : coverage === false ? 'Не подтверждено' : '\u2014'}</dd></div>
              </dl>
            </section>
          </div>

          <div className="ml-grid-2">
            <section className="ml-panel" aria-labelledby="ml-d-path">
              <div className="ml-block-head"><h2 id="ml-d-path">Путь данных</h2><p>Схема процесса, а не статус запущенного DAG. Прогресс и ошибки смотрите в Airflow. Новые данные не заменяют текущую модель автоматически.</p></div>
              <ol className="ml-steps">
                {STEPS.map(([title, text]) => <li key={title}><h3>{title}</h3><p>{text}</p></li>)}
              </ol>
            </section>
            <section className="ml-panel" aria-labelledby="ml-d-stack">
              <div className="ml-block-head"><h2 id="ml-d-stack">Стек и сервисы проекта</h2></div>
              <dl className="ml-facts">{STACK.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
              <ul className="ml-links" role="list">
                {serviceLinks().map(({label,href,detail}) => <li key={href}><a href={href} target="_blank" rel="noreferrer"><span>{label} <small>· {detail}</small></span><Icon name="external" size={14} /><span className="sr-only"> (откроется в новой вкладке)</span></a></li>)}
              </ul>
            </section>
          </div>
        </>
      )}
    </div>
  );
}

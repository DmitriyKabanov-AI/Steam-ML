import { useMemo, useState } from 'react';
import { Icon } from '../../components/ui';
import { fmt, fmtInt, fmtPct, isNum } from './format';
import { asRec, rankModels } from './logic';
import { confusion, dataKeys, dataMetric, dataSplit, enrichMetrics, reportedModels, trainingTime, type DataSnapshot } from './modelData';
import { TASKS } from './tasks';
import type { Metrics, ModelDef, Rec, TaskDef } from './types';
import './modelData.css';

const DASH = '—';
const PRIMARY = '__primary';
const PARTS = [
  ['train','Train','Обучение','var(--series-2)'],
  ['calibration','Calibration','Калибровка','var(--series-3)'],
  ['validation','Validation','Валидация','var(--series-4)'],
  ['test','Test','Тест','var(--series-1)'],
] as const;
const sourceUrl = 'https://huggingface.co/datasets/FronkonGames/steam-games-dataset';
const value = (metrics: Metrics, id: string, key: string) => {
  const v = asRec(metrics[id])[key]; return isNum(v) ? v : undefined;
};
const duration = (v: unknown) => !isNum(v) || v < 0 ? DASH : v < 60 ? `${fmt(v, v < 10 ? 1 : 0)} с` :
  `${Math.floor(Math.round(v)/60)} мин ${Math.round(v)%60} с`;
const metricText = (k: string, v: unknown) => k === 'train_seconds' ? duration(v) : k === 'threshold' ? fmtPct(v,1) : fmt(v,dataMetric(k).digits);
const date = (v: unknown) => typeof v === 'string' && v.trim() ? v.slice(0,10) : undefined;

function period(key: string, split: Rec, config: Rec) {
  const own = asRec(asRec(split.periods)[key]);
  const start = date(split[key+'_start'] ?? own.start), end = date(split[key+'_end'] ?? own.end);
  if (start || end) return `${start ?? DASH} — ${end ?? DASH}`;
  const trainEnd = date(config.train_end), validEnd = date(config.valid_end);
  if (key === 'train' && trainEnd) return `До ${trainEnd} (не включая)`;
  if (key === 'calibration' && trainEnd && validEnd) return `${trainEnd} — до ${validEnd}`;
  if (key === 'test' && validEnd) return `С ${validEnd}`;
  return undefined;
}

type TaskGroup = { task: TaskDef; models: ModelDef[]; ranked: ModelDef[]; winner?: ModelDef; keys: string[] };

function Winner({ title }: {title:string}) {
  return <span className="slr-md-star" role="img" aria-label={title} title={title}>★</span>;
}

const winnerTitle = (task: TaskDef) => `Лидер задачи по ${dataMetric(task.primary).name} (с учётом критериев задачи)`;

function Cohorts({ task, metrics, model, snapshot }: {task:TaskDef;metrics:Metrics;model?:ModelDef;snapshot?:DataSnapshot}) {
  const split = model ? dataSplit(task,metrics,model.id) : {};
  const config = snapshot?.config ?? {};
  const parts = PARTS.flatMap(([id, short, name, color]) => {
    const n = split[id]; return isNum(n) && n >= 0 ? [{id,short,name,color,n}] : [];
  });
  const total = parts.reduce((a,p)=>a+p.n,0);
  const known = parts.length > 1 && total > 0;
  const research = snapshot?.research ?? {};
  if (parts.length) return <div className="slr-md-cohorts">
    {known && <div className="slr-md-split-track" role="img" aria-label={parts.map(p=>`${p.short}: ${fmtPct(p.n/total)}`).join('; ')}>
      {parts.map(p=><span key={p.id} style={{background:p.color,flexGrow:p.n}} title={`${p.short} · ${fmtInt(p.n)}`}/>)}
    </div>}
    <dl className="slr-md-split-list">
      {parts.map(p=><div key={p.id} title={period(p.id,split,config)}>
        <dt><i style={{background:p.color}}/>{p.short}</dt>
        <dd><b>{fmtInt(p.n)}</b>{known&&<small> · {fmtPct(p.n/total)}</small>}</dd>
        {period(p.id,split,config)&&<dd className="slr-md-period">{period(p.id,split,config)}</dd>}
      </div>)}
    </dl>
  </div>;
  if (task.id==='retrieval' || task.id==='clustering') {
    const profile = model ? asRec(research.cluster_profiles)[model.id] : undefined;
    const groups = Array.isArray(profile) ? profile.map(asRec) : [];
    const test = groups.length && groups.every(row=>isNum(row.games)) ? groups.reduce((s,row)=>s+(row.games as number),0) : undefined;
    const fields: [string,unknown][] = task.id==='retrieval'
      ? [['Кандидаты',research.candidates],['Запросы с разметкой',research.query_count],['K',research.k]]
      : [['Кандидаты',research.candidates],['Игр в оценке',test]];
    if (fields.some(([,n])=>isNum(n))) return <dl className="slr-md-split-list slr-md-research">
      {fields.filter(([,n])=>isNum(n)).map(([label,n])=><div key={label}><dt>{label}</dt><dd><b>{fmtInt(n)}</b></dd></div>)}
    </dl>;
  }
  return <p className="slr-md-missing">Объёмы выборок не опубликованы.</p>;
}

function Summary({ group, raw, metrics, snapshot }: {group:TaskGroup;raw:Metrics;metrics:Metrics;snapshot?:DataSnapshot}) {
  const { task, winner, models } = group;
  const row = winner ? asRec(metrics[winner.id]) : {};
  const time = winner ? trainingTime(winner.id,raw) : undefined;
  const cm = task.id==='hit' ? confusion(row) : undefined;
  const features = Object.keys(asRec(row.feature_importance)).length;
  return <article className="slr-md-summary" aria-label={task.name}>
    <div className="slr-md-summary-head"><Icon name={task.icon} size={19}/><h3>{task.name}</h3></div>
    <div className="slr-md-summary-score">
      <small>{dataMetric(task.primary).name} · {dataMetric(task.primary).lower?'меньше — лучше':'больше — лучше'}</small>
      <strong>{winner?metricText(task.primary,row[task.primary]):DASH}</strong>
      {winner ? <><div className="slr-md-summary-model"><b>{winner.name}</b><Winner title={winnerTitle(task)}/></div>
        <small>{winner.family} · {fmtInt(models.length)} с отчётом</small>
        <small title={time?.hint ?? 'Отдельное время обучения не записано'}>Обучение · {time?duration(time.seconds):DASH}</small></>
        : <><b>Нет опубликованной оценки</b><small>{task.id==='retrieval'&&snapshot?.research.query_count===0?'Нет размеченных запросов':`${models.length} моделей с отчётом`}</small></>}
    </div>
    <Cohorts task={task} metrics={metrics} model={winner} snapshot={snapshot}/>
    {(cm||isNum(row.cost_per_1000)||isNum(row.threshold)||features>0)&&<div className="slr-md-pills slr-md-summary-pills">
      {isNum(row.cost_per_1000)&&<span className="ml-chip" title="Цена ошибок на 1000 тестовых игр">Cost / 1k · {metricText('cost_per_1000',row.cost_per_1000)}</span>}
      {isNum(row.threshold)&&<span className="ml-chip">Порог · {fmtPct(row.threshold)}</span>}
      {cm&&<><span className="ml-chip slr-md-pred-hit" title={`TP + FP = ${fmtInt(cm.tp+cm.fp)} из ${fmtInt(cm.total)}`}>Хит {fmtPct((cm.tp+cm.fp)/cm.total)}</span>
      <span className="ml-chip slr-md-pred-other" title={`TN + FN = ${fmtInt(cm.tn+cm.fn)} из ${fmtInt(cm.total)}`}>Не хит {fmtPct((cm.tn+cm.fn)/cm.total)}</span></>}
      {features>0&&<span className="ml-chip">{fmtInt(features)} признаков в SHAP</span>}
    </div>}
  </article>;
}

function Comparison({ groups, raw, metrics, snapshot }: {groups:TaskGroup[];raw:Metrics;metrics:Metrics;snapshot?:DataSnapshot}) {
  const count = groups.reduce((n,g)=>n+g.models.length,0);
  const keys = useMemo(()=>[...new Set(groups.flatMap(g=>g.keys))]
    .filter(k=>groups.some(g=>g.models.some(m=>value(metrics,m.id,k)!==undefined))),[groups,metrics]);
  // One matrix; training time is shown next to the primary score, not at the far right.
  const orderedColumns = [...keys.filter(k=>k==='train_seconds'), ...keys.filter(k=>k!=='train_seconds')];
  const [sort,setSort] = useState(PRIMARY);
  const [reverse,setReverse] = useState(false);
  const key = sort===PRIMARY||orderedColumns.includes(sort)?sort:PRIMARY;
  const columns = key===PRIMARY ? orderedColumns : [key,...orderedColumns.filter(k=>k!==key)];
  const dir = key===PRIMARY ? !reverse : dataMetric(key).lower === reverse;
  const sortBy = (k:string) => {
    if(k===key) {setSort(k);setReverse(v=>!v);}
    else {setSort(k);setReverse(false);}
  };
  const costs = snapshot?.config.costs;
  function primaryOrder(group:TaskGroup, backwards=false) {
    const measured = backwards?[...group.ranked].reverse():group.ranked;
    return [...measured,...group.models.filter(m=>!group.ranked.some(r=>r.id===m.id))];
  }
  function rows(group:TaskGroup) {
    if(key===PRIMARY) return primaryOrder(group,reverse);
    const ordered=primaryOrder(group);
    return [...ordered].sort((a,b)=>{
      const x=value(metrics,a.id,key),y=value(metrics,b.id,key);
      return x===undefined?(y===undefined?0:1):y===undefined?-1:(dir?y-x:x-y);
    });
  }
  const descriptions = (k:string)=>k===PRIMARY?'Основная метрика каждой задачи; сортируется отдельно внутри категории':dataMetric(k).hint;
  const sortLabel = key===PRIMARY ? (reverse?'От худших к лучшим':'От лучших к худшим') : (dir?'По убыванию':'По возрастанию');
  const sortHeader = (k:string, label:string) => <th scope="col" key={k} className={k===key?'is-sorted':''}
    aria-sort={k===key?(k===PRIMARY?'other':dir?'descending':'ascending'):'none'}>
    <button type="button" className="ml-sort" onClick={()=>sortBy(k)} title={descriptions(k)}>{label}{k===key&&<span aria-hidden="true">{dir?'↓':'↑'}</span>}</button>
  </th>;

  return <section className="ml-panel slr-md-comparison" aria-labelledby="slr-md-comparison">
    <div className="slr-md-table-head">
      <div><h2 id="slr-md-comparison">Сравнение всех моделей</h2><div className="slr-md-pills">
        <span className="ml-chip">Моделей с отчётом · {fmtInt(count)}</span><span className="ml-chip">Задач · {fmtInt(groups.length)}</span>
        {Array.isArray(costs)&&isNum(costs[0])&&isNum(costs[1])&&<span className="ml-chip">Хиты · FP {fmt(costs[0],2)} / FN {fmt(costs[1],2)}</span>}
        {isNum(snapshot?.research.k)&&<span className="ml-chip">Поиск · K = {fmtInt(snapshot?.research.k)}</span>}
      </div></div>
      {count>0&&<div className="slr-md-sort">
        <button type="button" className="sm" onClick={()=>sortBy(key)} aria-label="Изменить направление сортировки" title={sortLabel}>{dir?'↓':'↑'}</button>
        <select aria-label="Сортировка моделей" value={key} onChange={e=>sortBy(e.target.value)}>
          <option value={PRIMARY}>Основная метрика задачи</option>{orderedColumns.map(k=><option key={k} value={k}>{dataMetric(k).name}</option>)}
        </select>
      </div>}
    </div>
    <div className="ml-scroll" tabIndex={0} role="region" aria-label="Таблица сравнения моделей всех задач">
      <table className="ml-table slr-md-table">
        <thead><tr><th scope="col" className="c-model">Модель</th>{sortHeader(PRIMARY,'Основная оценка')}{columns.map(k=>sortHeader(k,dataMetric(k).name))}</tr></thead>
        {groups.map(group=>{
          const {task,winner}=group;
          const best=Object.fromEntries(group.keys.map(k=>{
            const nums=group.models.map(m=>value(metrics,m.id,k)).filter(isNum);
            const info=dataMetric(k);
            return [k,nums.length&&!info.neutral?(info.lower?Math.min(...nums):Math.max(...nums)):undefined];
          }));
          return <tbody key={task.id}>
            <tr className="slr-md-group"><th scope="rowgroup" className="c-model"><Icon name={task.icon} size={15}/>{task.name}</th>
              <td colSpan={columns.length+1}>{fmtInt(group.models.length)} с отчётом · {dataMetric(task.primary).name} {dataMetric(task.primary).lower?'↓':'↑'}</td></tr>
            {rows(group).map(m=>{
              const primary=value(metrics,m.id,task.primary);
              return <tr key={m.id} className={winner?.id===m.id?'slr-md-leading':''}>
                <th scope="row" className="c-model"><div className="slr-md-table-model"><b>{m.name}{winner?.id===m.id&&<Winner title={winnerTitle(task)}/>}</b><small>{m.family}{m.baseline&&m.family!=='Baseline'?' · baseline':''}</small></div></th>
                <td className={winner?.id===m.id?'is-best':''}><b>{metricText(task.primary,primary)}</b><small className="slr-md-primary-name">{dataMetric(task.primary).name}</small></td>
                {columns.map(k=>{
                  const v=value(metrics,m.id,k), b=best[k];
                  return <td key={k} className={v!==undefined&&b!==undefined&&Math.abs(v-b)<1e-12?'is-best':''} title={v===undefined?'Не опубликовано для этой модели':k==='train_seconds'?trainingTime(m.id,raw)?.hint:String(v)}>{metricText(k,v)}</td>;
                })}
              </tr>;
            })}
            {!group.models.length&&<tr><th scope="row" className="c-model slr-md-no-report">Нет оценки</th><td colSpan={columns.length+1}>Метрики задачи не опубликованы</td></tr>}
          </tbody>;
        })}
      </table>
    </div>
    <p className="ml-note">Все задачи в одной таблице. Сортировка и выделение лучших значений выполняются внутри каждой категории; метрики разных задач не сопоставляются. Прочерк — нет измерения или метрика неприменима.</p>
  </section>;
}

export default function ModelDataPanel({ metrics:raw, snapshot }: {metrics:Metrics;snapshot?:DataSnapshot}) {
  const metrics = useMemo(()=>enrichMetrics(raw),[raw]);
  const groups = useMemo<TaskGroup[]>(()=>TASKS.map(task=>{
    const models=reportedModels(task,metrics),ranked=rankModels(task,metrics,models);
    return {task,models,ranked,winner:ranked[0],keys:dataKeys(task,metrics,models)};
  }),[metrics]);
  const labeled = snapshot?.dq.labeled;
  const catalog = snapshot?.dq.catalog;
  return <div className="slr-md">
    <section className="ml-panel slr-md-winners" aria-labelledby="slr-md-winners">
      <div className="slr-md-task-head"><h2 id="slr-md-winners">Лучшие модели по задачам</h2>{snapshot&&<span className="ml-chip" title={snapshot.run_id}>{snapshot.source==='synthetic'?'Синтетический расчёт':'Расчёт аналитики'} · {snapshot.run_id.slice(0,8)}</span>}</div>
      <div className="slr-md-pills">
        <a href={sourceUrl} target="_blank" rel="noreferrer">Steam Games Dataset <Icon name="external" size={12}/></a>
        {isNum(catalog)&&<span className="ml-chip">{fmtInt(catalog)} игр в каталоге</span>}
        {isNum(labeled)&&<span className="ml-chip">{fmtInt(labeled)} игр с метками</span>}
      </div>
      <div className="slr-md-winner-grid">
        {groups.map(group=><Summary key={group.task.id} group={group} raw={raw} metrics={metrics} snapshot={snapshot}/>)}
      </div>
      <p className="ml-note">★ Лучшая оценка по основной метрике на test в рамках задачи. Доли выборок рассчитаны по опубликованным объёмам; разные задачи могут использовать разные когорты.</p>
    </section>
    <Comparison groups={groups} raw={raw} metrics={metrics} snapshot={snapshot}/>
  </div>;
}

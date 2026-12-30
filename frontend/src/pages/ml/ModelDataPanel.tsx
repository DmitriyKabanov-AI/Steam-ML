import { useMemo, useState } from 'react';
import { Icon } from '../../components/ui';
import { fmt, fmtInt, fmtPct, isNum } from './format';
import { asRec, rankModels } from './logic';
import { confusion, dataKeys, dataMetric, dataSplit, enrichMetrics, reportedModels, trainingTime, type DataSnapshot } from './modelData';
import { TASKS } from './tasks';
import type { Metrics, ModelDef, Rec, TaskDef } from './types';
import './modelData.css';

const DASH = '—';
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
  return 'Даты не опубликованы';
}

function Split({ task, metrics, model, snapshot }: {task:TaskDef;metrics:Metrics;model?:ModelDef;snapshot?:DataSnapshot}) {
  const split = model ? dataSplit(task,metrics,model.id) : {};
  const config = snapshot?.config ?? {};
  const parts = PARTS.flatMap(([id, short, name, color]) => {
    const n = split[id]; return isNum(n) && n >= 0 ? [{id,short,name,color,n}] : [];
  });
  const total = parts.reduce((a,p)=>a+p.n,0);
  const known = parts.length > 1 && total > 0;
  const entry = model ? asRec(metrics[model.id]) : {};
  const features = Object.keys(asRec(entry.feature_importance)).length;
  const research = snapshot?.research ?? {};
  const labeled = snapshot?.dq.labeled;
  const catalog = snapshot?.dq.catalog;
  const cm = confusion(entry);
  return <div className="slr-md-cohorts">
    <div className="slr-md-pills">
      <a href={sourceUrl} target="_blank" rel="noreferrer">Steam Games Dataset <Icon name="external" size={12}/></a>
      {isNum(catalog) && <span className="ml-chip">{fmtInt(catalog)} игр в каталоге</span>}
      {isNum(labeled) && <span className="ml-chip">{fmtInt(labeled)} игр с метками</span>}
      {total > 0 && <span className="ml-chip">{fmtInt(total)} игр в показанных выборках</span>}
      {features > 0 && <span className="ml-chip">{fmtInt(features)} признаков в SHAP</span>}
    </div>
    {parts.length > 0 ? <>
      {known && <div className="slr-md-split-track" role="img" aria-label={parts.map(p=>`${p.short}: ${fmtPct(p.n/total)}`).join('; ')}>
        {parts.map(p=><span key={p.id} style={{background:p.color,flexGrow:p.n}} title={`${p.short} · ${fmtInt(p.n)}`}/>)}
      </div>}
      <div className="slr-md-split-grid">
        {parts.map(p=><div className="slr-md-split" key={p.id}>
          <div className="slr-md-split-title"><i style={{background:p.color}}/><b>{p.name}</b><small>{p.short}</small></div>
          <strong>{fmtInt(p.n)} <small>игр</small></strong>
          <div className="slr-md-split-date">{period(p.id,split,config)}</div>
          {known && <div className="slr-md-progress"><i style={{background:p.color,width:`${100*p.n/total}%`}}/></div>}
          <div className="slr-md-split-foot"><span>{known ? fmtPct(p.n/total) + ' от показанных выборок' : 'Объём из отчёта'}</span>
            {p.id==='test' && cm && <span>Хитов <b>{fmtPct((cm.tp+cm.fn)/cm.total)}</b></span>}</div>
        </div>)}
      </div>
      <p className="ml-note">Хронологические выборки этой задачи; доли рассчитаны только по опубликованным объёмам. Игры без созревшей метки могут быть исключены.</p>
    </> : <div className="slr-md-split-grid">
      {task.id==='retrieval' && <>
        <div className="slr-md-split"><small>Кандидатов из обучения</small><strong>{fmtInt(research.candidates)}</strong></div>
        <div className="slr-md-split"><small>Размеченных запросов</small><strong>{fmtInt(research.query_count)}</strong></div>
        <div className="slr-md-split"><small>Размер выдачи K</small><strong>{fmtInt(research.k)}</strong></div>
      </>}
      {task.id==='clustering' && <div className="slr-md-split"><small>Кандидатов из обучения</small><strong>{fmtInt(research.candidates)}</strong></div>}
      {task.id!=='retrieval' && task.id!=='clustering' && <p className="ml-note">Для этой модели объёмы выборок не опубликованы.</p>}
    </div>}
  </div>;
}

function Winner({ title }: {title:string}) { return <span className="slr-md-star" role="img" aria-label={title} title={title}>★</span>; }

function TaskModels({ task, raw, metrics, snapshot }: {task:TaskDef;raw:Metrics;metrics:Metrics;snapshot?:DataSnapshot}) {
  const models = useMemo(()=>reportedModels(task,metrics),[task,metrics]);
  const ranked = useMemo(()=>rankModels(task,metrics,models),[task,metrics,models]);
  const winner = ranked[0];
  const families = [...new Set(models.map(m=>m.family))];
  const [picked,setPicked] = useState('');
  const [pickedFamily,setFamily] = useState('');
  const family = families.includes(pickedFamily) ? pickedFamily : winner?.family ?? families[0];
  const familyModels = models.filter(m=>m.family === family);
  const selected = familyModels.find(m=>m.id===picked) ?? (winner?.family === family ? winner : familyModels[0]);
  const winnerText = `Лучшее опубликованное значение ${dataMetric(task.primary).name} (с учётом критериев задачи)`;
  const choose = (m:ModelDef) => {setPicked(m.id);setFamily(m.family);};
  const keys = useMemo(()=>dataKeys(task,metrics,models),[task,metrics,models]);
  const [sort,setSort] = useState(task.primary);
  const [descending,setDescending] = useState(!dataMetric(task.primary).lower);
  const key = keys.includes(sort) ? sort : task.primary;
  const dir = key === sort ? descending : !dataMetric(key).lower;
  const sorted = [...models].sort((a,b)=>{
    const x = value(metrics,a.id,key), y = value(metrics,b.id,key);
    if (x===undefined) return y===undefined ? 0 : 1;
    if (y===undefined) return -1;
    return (dir ? y-x : x-y) || a.name.localeCompare(b.name);
  });
  const best = Object.fromEntries(keys.map(k=>{
    const numbers = models.map(m=>value(metrics,m.id,k)).filter(isNum);
    const info = dataMetric(k);
    return [k,numbers.length && !info.neutral ? (info.lower ? Math.min(...numbers) : Math.max(...numbers)) : undefined];
  }));
  function sortBy(k:string) { if (k===key) setDescending(!dir); else {setSort(k);setDescending(!dataMetric(k).lower);} }
  const row = selected ? asRec(metrics[selected.id]) : {};
  const cm = confusion(row);
  const cost = Array.isArray(snapshot?.config.costs) ? snapshot?.config.costs : undefined;
  const winnerId = winner?.id;

  return <>
    <section className="ml-panel slr-md-picker" aria-label="Выбор модели и данные теста">
      <Split task={task} metrics={metrics} model={selected} snapshot={snapshot}/>
      {models.length>0 ? <>
        <div className="slr-md-choices">
          <div><h3>Семейство моделей</h3><div className="slr-md-switches" role="group" aria-label="Семейство моделей">
            {families.map(f=><button type="button" key={f} aria-pressed={family===f} onClick={()=>{setFamily(f);setPicked('');}}>{f}{winner?.family===f&&<Winner title={winnerText}/>}</button>)}
          </div></div>
          <div><h3>Модель и время обучения</h3><div className="slr-md-switches slr-md-learners" role="group" aria-label="Модель и время обучения">
            {familyModels.map(m=>{
              const time=trainingTime(m.id,raw);
              return <button type="button" key={m.id} aria-pressed={selected?.id===m.id} onClick={()=>choose(m)} title={m.description}>
                <span>{m.name}{winnerId===m.id&&<Winner title={winnerText}/>}</span>
                <small title={time?.hint ?? 'Отдельное время обучения не записано'}>{time ? duration(time.seconds) : 'Время не записано'}</small>
              </button>;
            })}
          </div></div>
        </div>
        {selected&&<div className="slr-md-result" aria-live="polite">
          <div className="slr-md-pills"><b>{selected.name}</b><span className="ml-chip">{dataMetric(task.primary).name} · {metricText(task.primary,row[task.primary])}</span>
            {isNum(row.cost_per_1000)&&<span className="ml-chip">Cost / 1000 · {metricText('cost_per_1000',row.cost_per_1000)}</span>}
            {isNum(row.threshold)&&<span className="ml-chip">Порог · {fmtPct(row.threshold)}</span>}
            {cm&&<><span className="ml-chip slr-md-pred-hit" title={`TP + FP = ${fmtInt(cm.tp+cm.fp)} из ${fmtInt(cm.total)}`}>Прогноз хита {fmtPct((cm.tp+cm.fp)/cm.total)} · {fmtInt(1000*(cm.tp+cm.fp)/cm.total)} на 1000</span>
            <span className="ml-chip slr-md-pred-other" title={`TN + FN = ${fmtInt(cm.tn+cm.fn)} из ${fmtInt(cm.total)}`}>Не хит {fmtPct((cm.tn+cm.fn)/cm.total)} · {fmtInt(1000*(cm.tn+cm.fn)/cm.total)} на 1000</span></>}
          </div>
          {winner&&<small><Winner title={winnerText}/> Лидер по {dataMetric(task.primary).name} среди опубликованных моделей задачи</small>}
        </div>}
      </> : <div className="notice">{task.id==='retrieval' && snapshot?.research.query_count===0 ? 'Качество поиска не рассчитано: нет размеченных запросов. Охват не заменяет метрики релевантности.' : 'Нет опубликованных метрик этой задачи. Запустите ноутбук обучения или аналитики.'}</div>}
    </section>
    {models.length>0&&<section className="ml-panel slr-md-comparison" aria-labelledby="slr-md-comparison">
      <div className="slr-md-table-head">
        <div><h2 id="slr-md-comparison">Сравнение всех моделей</h2><div className="slr-md-pills"><span className="ml-chip">{models.length} моделей · {task.name}</span>
          {task.id==='hit' && cost && isNum(cost[0]) && isNum(cost[1])&&<><span className="ml-chip">Ложная тревога · {fmt(cost[0],2)}</span><span className="ml-chip">Пропуск · {fmt(cost[1],2)}</span></>}
          {task.id==='retrieval' && isNum(snapshot?.research.k)&&<span className="ml-chip">K = {fmtInt(snapshot?.research.k)}</span>}
        </div></div>
        <div className="slr-md-sort">
          <button type="button" className="sm" onClick={()=>{setSort(key);setDescending(!dir);}} aria-label="Изменить направление сортировки" title={dir?'По убыванию':'По возрастанию'}>{dir?'↓':'↑'}</button>
          <select aria-label="Сортировка моделей" value={key} onChange={e=>sortBy(e.target.value)}>{keys.map(k=><option key={k} value={k}>{dataMetric(k).name}</option>)}</select>
        </div>
      </div>
      <div className="ml-scroll" tabIndex={0} role="region" aria-label="Таблица сравнения моделей">
        <table className="ml-table slr-md-table">
          <thead><tr><th scope="col" className="c-model">Модель</th>{keys.map(k=><th scope="col" key={k} aria-sort={k===key?(dir?'descending':'ascending'):'none'} className={k===key?'is-sorted':''}>
            <button type="button" className="ml-sort" title={dataMetric(k).hint} onClick={()=>sortBy(k)}>{dataMetric(k).name}{k===key&&<span aria-hidden="true">{dir?'↓':'↑'}</span>}</button>
          </th>)}</tr></thead>
          <tbody>{sorted.map(m=><tr key={m.id} className={selected?.id===m.id?'is-selected':''}>
            <th scope="row" className="c-model"><button type="button" className="ml-model-btn" aria-pressed={selected?.id===m.id} onClick={()=>choose(m)}>
              <b>{m.name}{winnerId===m.id&&<Winner title={winnerText}/>}</b><small>{m.family}{m.baseline?' · baseline':''}</small>
            </button></th>
            {keys.map(k=>{
              const v=value(metrics,m.id,k), b=best[k];
              return <td key={k} className={v!==undefined&&b!==undefined&&Math.abs(v-b)<1e-12?'is-best':''} title={v===undefined?'Не опубликовано':k==='train_seconds'?trainingTime(m.id,raw)?.hint:String(v)}>{metricText(k,v)}</td>;
            })}
          </tr>)}</tbody>
        </table>
      </div>
      <p className="ml-note">Сравнение в пределах одной задачи. Нажмите на модель, чтобы выбрать её выше. Выделены лучшие числовые показатели; прочерк — нет измерения. Cost показан только при опубликованных затратах.</p>
    </section>}
  </>;
}

export default function ModelDataPanel({ metrics:raw, snapshot }: {metrics:Metrics;snapshot?:DataSnapshot}) {
  const metrics = useMemo(()=>enrichMetrics(raw),[raw]);
  const [taskId,setTask] = useState('hit');
  const task = TASKS.find(t=>t.id===taskId) ?? TASKS[0];
  return <div className="slr-md">
    <section className="ml-panel slr-md-tasks" aria-label="Задачи моделей">
      <div className="slr-md-task-head"><h2>Данные по моделям</h2>{snapshot&&<span className="ml-chip" title={snapshot.run_id}>{snapshot.source==='synthetic'?'Синтетический расчёт':'Расчёт аналитики'} · {snapshot.run_id.slice(0,8)}</span>}</div>
      <div className="slr-md-task-grid" role="group" aria-label="Задача ML">
        {TASKS.map(t=><button type="button" key={t.id} aria-pressed={task.id===t.id} onClick={()=>setTask(t.id)}><Icon name={t.icon} size={20}/><span><b>{t.name}</b><small>{reportedModels(t,metrics).length} моделей с отчётом</small></span></button>)}
      </div>
    </section>
    <TaskModels key={task.id} task={task} raw={raw} metrics={metrics} snapshot={snapshot}/>
  </div>;
}

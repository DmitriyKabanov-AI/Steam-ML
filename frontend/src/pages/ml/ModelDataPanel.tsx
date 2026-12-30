import { useMemo, useState } from 'react';
import { Icon } from '../../components/ui';
import { fmt, fmtInt, fmtPct, isNum } from './format';
import { asRec, rankModels } from './logic';
import { confusion, dataKeys, dataMetric, dataSplit, enrichMetrics, reportedModels, trainingTime, type DataSnapshot, type ModelDataContext } from './modelData';
import { TASKS } from './tasks';
import type { Metrics, ModelDef, Rec, TaskDef } from './types';
import { downloadModelWorkbook, type WorkbookSheet } from './modelWorkbook';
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

/** Prefer the actual model cohorts. Older reports only recorded research pool sizes. */
function cohortsFor(task:TaskDef, metrics:Metrics, model:ModelDef|undefined, snapshot?:DataSnapshot): Rec {
  const split = model ? dataSplit(task,metrics,model.id) : {};
  if(task.id!=='retrieval' && task.id!=='clustering') return split;
  if(isNum(split.train) && isNum(split.test)) return split;
  const research=snapshot?.research ?? {};
  const shared=asRec(research.splits);
  if(isNum(shared.train) && isNum(shared.test)) return shared;
  if(task.id==='retrieval') return {train:research.candidates, test:research.probe_count ?? research.query_count};
  const profile=model?asRec(research.cluster_profiles)[model.id]:undefined;
  const groups=Array.isArray(profile)?profile.map(asRec):[];
  const test=groups.length&&groups.every(r=>isNum(r.games))?groups.reduce((sum,r)=>sum+(r.games as number),0):undefined;
  return {train:research.candidates,test};
}
function featureLabels(task:TaskDef, row:Rec, snapshot?:DataSnapshot, context?:ModelDataContext, modelId?:string): string[] {
  const shap=Object.keys(asRec(row.feature_importance)).length;
  if(shap>0) return [fmtInt(shap)+' признаков в SHAP'];
  const dims=Object.entries(asRec(row.data_features)).filter(([,n])=>isNum(n)&&n>0);
  if(dims.length) return dims.map(([name,n])=>name+' · '+fmtInt(n)+' признаков');
  // No winner for coverage-only retrieval; dimensions describe the actual evaluated spaces.
  if(task.id==='retrieval' && !Object.keys(row).length) {
    const spaces=new Map<string,number>();
    Object.values(asRec(snapshot?.research.retrieval_features)).forEach(r=>{
      Object.entries(asRec(r)).forEach(([name,n])=>{if(isNum(n)&&n>0)spaces.set(name,n);});
    });
    if(spaces.size) return [...spaces].map(([name,n])=>name+' · '+fmtInt(n)+' признаков');
  }
  const indexDimensions=context?.embedding_dimensions;
  const tfidf=context?.tfidf_dimensions, limit=context?.tfidf_limit;
  const sparse=isNum(tfidf)&&tfidf>0?'TF-IDF · '+fmtInt(tfidf)+' признаков':
    isNum(limit)&&limit>0?'TF-IDF · до '+fmtInt(limit)+' (лимит)':'TF-IDF · — признаков';
  const dense=isNum(indexDimensions)&&indexDimensions>0?'Векторы индекса · '+fmtInt(indexDimensions)+' признаков':'Эмбеддинги · — признаков';
  if(task.id==='genre'){
    if(modelId==='genre_tfidf'||modelId==='genre_svm')return [sparse];
    if(modelId==='genre_embeddings')return [dense];
  }
  if(task.id==='clustering')return [dense];
  if(task.id==='retrieval'){
    if(modelId==='retrieval_tfidf')return [sparse];
    if(modelId==='retrieval_embeddings')return [dense];
    if(modelId==='retrieval_lsa')return ['LSA · — признаков'];
    return [sparse,dense];
  }
  return ['Признаки · —'];
}
function Cohorts({ task, metrics, model, snapshot }: {task:TaskDef;metrics:Metrics;model?:ModelDef;snapshot?:DataSnapshot}) {
  const split = cohortsFor(task,metrics,model,snapshot);
  const config = snapshot?.config ?? {};
  const research = snapshot?.research ?? {};
  const researchTask=task.id==='retrieval'||task.id==='clustering';
  const parts = PARTS.flatMap(([id, short, name, color]) => {
    const n = split[id]; return isNum(n) && n >= 0 ? [{id,short,name,color,n}] : [];
  });
  const total = parts.reduce((a,p)=>a+p.n,0);
  const known = parts.length > 1 && total > 0;
  const labels=(id:string)=>{
    if(id==='calibration' && task.id!=='hit') return 'Validation';
    if(!researchTask || isNum(split.calibration) || isNum(split.validation)) return undefined;
    if(id==='train') return 'Кандидаты · Train';
    if(id==='test') return task.id==='retrieval'?'Запросы · Test':'Игры · Test';
    return undefined;
  };
  const caption=task.id==='retrieval'
    ? research.qrels_human===false?'Релевантность оценена автоматически по жанрам.':research.qrels_source==='external RADAR_QRELS'?'Релевантность по разметке RADAR_QRELS.':undefined
    : task.id==='hit' && isNum(split.calibration_fit) && split.calibration_fit!==split.calibration
      ? 'К началу теста для калибровки известны исходы '+fmtInt(split.calibration_fit)+' игр.':undefined;
  return <div className="slr-md-cohorts">
    <div className="slr-md-split-track" role="img" aria-label={known?parts.map(p=>`${labels(p.id)??p.short}: ${fmtPct(p.n/total)}`).join('; '):'Доли выборок не опубликованы'}>
      {known&&parts.filter(p=>p.n>0).map(p=><span key={p.id} style={{background:p.color,flexGrow:p.n}} title={`${labels(p.id)??p.short} · ${fmtInt(p.n)}`}/>)}
    </div>
    {parts.length>0?<dl className="slr-md-split-list">
      {parts.map(p=><div key={p.id} title={period(p.id,split,config)}>
        <dt><i style={{background:p.color}}/>{labels(p.id)??p.short}</dt>
        <dd><b>{fmtInt(p.n)}</b>{known&&<small> · {fmtPct(p.n/total)}</small>}</dd>
        {period(p.id,split,config)&&<dd className="slr-md-period">{period(p.id,split,config)}</dd>}
      </div>)}
      {task.id==='retrieval'&&<>
        {isNum(research.query_count)&&<div><dt>Запросы с разметкой</dt><dd><b>{fmtInt(research.query_count)}</b></dd></div>}
        {isNum(research.k)&&<div><dt>K</dt><dd><b>{fmtInt(research.k)}</b></dd></div>}
      </>}
    </dl>:<p className="slr-md-missing">Объёмы выборок не опубликованы.</p>}
    {caption&&<p className="slr-md-missing">{caption}</p>}
  </div>;
}

function Summary({ group, raw, metrics, snapshot, context }: {group:TaskGroup;raw:Metrics;metrics:Metrics;snapshot?:DataSnapshot;context?:ModelDataContext}) {
  const { task, winner, models } = group;
  const row = winner ? asRec(metrics[winner.id]) : {};
  const time = winner ? trainingTime(winner.id,raw) : undefined;
  const cm = task.id==='hit' ? confusion(row) : undefined;
  const features = featureLabels(task,row,snapshot,context,winner?.id);
  return <article className="slr-md-summary" aria-label={task.name}>
    <div className="slr-md-summary-head"><Icon name={task.icon} size={19}/><h3>{task.name}</h3></div>
    <div className="slr-md-summary-score">
      <small>{dataMetric(task.primary).name} · {dataMetric(task.primary).lower?'меньше — лучше':'больше — лучше'}</small>
      <strong>{winner?metricText(task.primary,row[task.primary]):DASH}</strong>
      {winner ? <><div className="slr-md-summary-model"><b>{winner.name}</b><Winner title={winnerTitle(task)}/></div>
        <small>{winner.family} · {fmtInt(models.length)} с отчётом</small>
        <small title={time?.hint ?? 'Отдельное время обучения не записано'}>Обучение · {time?duration(time.seconds):DASH}</small></>
        : <><b>Нет опубликованной оценки</b><small>{task.id==='retrieval'&&snapshot?.research.query_count===0?'Нет размеченных запросов':`${models.length} моделей с отчётом`}</small><small>Обучение · —</small></>}
    </div>
    <Cohorts task={task} metrics={metrics} model={winner} snapshot={snapshot}/>
    <div className="slr-md-pills slr-md-summary-pills">
      {isNum(row.cost_per_1000)&&<span className="ml-chip" title="Цена ошибок на 1000 тестовых игр">Cost / 1k · {metricText('cost_per_1000',row.cost_per_1000)}</span>}
      {isNum(row.threshold)&&<span className="ml-chip">Порог · {fmtPct(row.threshold)}</span>}
      {cm&&<><span className="ml-chip slr-md-pred-hit" title={`TP + FP = ${fmtInt(cm.tp+cm.fp)} из ${fmtInt(cm.total)}`}>Хит {fmtPct((cm.tp+cm.fp)/cm.total)}</span>
      <span className="ml-chip slr-md-pred-other" title={`TN + FN = ${fmtInt(cm.tn+cm.fn)} из ${fmtInt(cm.total)}`}>Не хит {fmtPct((cm.tn+cm.fn)/cm.total)}</span></>}
      {features.map(label=><span key={label} className="ml-chip" title={label.includes('—')?'Размерность не записана в опубликованном отчёте.':label.includes('(лимит)')?'Настроенный максимум словаря; точное число признаков не сохранено.':undefined}>{label}</span>)}
    </div>
  </article>;
}

function Comparison({ groups, raw, metrics, snapshot, context }: {groups:TaskGroup[];raw:Metrics;metrics:Metrics;snapshot?:DataSnapshot;context?:ModelDataContext}) {
  const count=groups.reduce((n,g)=>n+g.models.length,0);
  const keys=useMemo(()=>[...new Set(groups.flatMap(g=>g.keys))]
    .filter(k=>groups.some(g=>g.models.some(m=>value(metrics,m.id,k)!==undefined))),[groups,metrics]);
  const [sort,setSort]=useState(PRIMARY);
  const [reverse,setReverse]=useState(false);
  const key=sort===PRIMARY||keys.includes(sort)?sort:PRIMARY;
  const dir=key===PRIMARY?!reverse:dataMetric(key).lower===reverse;
  const sortBy=(k:string)=>{if(k===key){setSort(k);setReverse(v=>!v);}else{setSort(k);setReverse(false);}};
  const costs=snapshot?.config.costs;
  function primaryOrder(group:TaskGroup, backwards=false){
    return [...(backwards?[...group.ranked].reverse():group.ranked),...group.models.filter(m=>!group.ranked.some(r=>r.id===m.id))];
  }
  function columns(group:TaskGroup){
    const measured=group.keys.filter(k=>group.models.some(m=>value(metrics,m.id,k)!==undefined));
    // The chosen sort column is visible near the model, not buried in a long horizontal table.
    return key!==PRIMARY&&measured.includes(key)?[key,...measured.filter(k=>k!==key)]:measured;
  }
  function activeKey(group:TaskGroup) { return key!==PRIMARY&&columns(group).includes(key)?key:group.task.primary; }
  function rows(group:TaskGroup){
    if(key===PRIMARY)return primaryOrder(group,reverse);
    const ordered=primaryOrder(group);
    if(!columns(group).includes(key))return ordered;
    return [...ordered].sort((a,b)=>{
      const x=value(metrics,a.id,key),y=value(metrics,b.id,key);
      return x===undefined?(y===undefined?0:1):y===undefined?-1:(dir?y-x:x-y);
    });
  }
  function bestValues(group:TaskGroup){
    return Object.fromEntries(columns(group).map(k=>{
      const nums=group.models.map(m=>value(metrics,m.id,k)).filter(isNum);
      const info=dataMetric(k);
      return [k,nums.length&&!info.neutral?(info.lower?Math.min(...nums):Math.max(...nums)):undefined];
    }));
  }
  const isBest=(v:number|undefined,b:number|undefined)=>v!==undefined&&b!==undefined&&Math.abs(v-b)<1e-12;
  const sortLabel=key===PRIMARY?(reverse?'От худших к лучшим':'От лучших к худшим'):(dir?'По убыванию':'По возрастанию');
  function exportAll(){
    const sheets:WorkbookSheet[]=[{
      name:'Лучшие модели',title:'Steam Launch Radar · лучшие модели по задачам',
      columns:[{name:'Задача',width:27},{name:'Лучшая модель',width:30},{name:'Основная метрика',width:20},{name:'Оценка',digits:4},
        {name:'Обучение, с',digits:2},{name:'Train / кандидаты',digits:0,width:20},{name:'Calibration / Validation',digits:0,width:26},{name:'Test / запросы',digits:0,width:18},{name:'Признаки',width:42}],
      rows:groups.map(g=>{
        const m=g.winner, row=m?asRec(metrics[m.id]):{}, split=cohortsFor(g.task,metrics,m,snapshot);
        return {leader:!!m,best:[false,false,false,!!m],cells:[g.task.name,m?.name??'Нет опубликованной оценки',dataMetric(g.task.primary).name,
          m?value(metrics,m.id,g.task.primary):undefined,m?trainingTime(m.id,raw)?.seconds:undefined,
          isNum(split.train)?split.train:undefined,isNum(split.calibration)?split.calibration:isNum(split.validation)?split.validation:undefined,isNum(split.test)?split.test:undefined,
          featureLabels(g.task,row,snapshot,context,m?.id).join(' · ')]};
      }),
    }];
    for(const g of groups){
      const cols=columns(g),best=bestValues(g);
      sheets.push({
        name:g.task.name,title:'Steam Launch Radar · '+g.task.name,
        columns:[{name:'Модель',width:33},{name:'Семейство',width:19},...(g.models.length?cols.map(k=>({name:dataMetric(k).name,digits:dataMetric(k).digits,percent:k==='threshold'})):[{name:'Статус',width:40}])],
        rows:g.models.length?rows(g).map(m=>({leader:g.winner?.id===m.id,
          best:[false,false,...cols.map(k=>isBest(value(metrics,m.id,k),best[k]))],
          cells:[m.name+(g.winner?.id===m.id?' ★':''),m.family,...cols.map(k=>value(metrics,m.id,k))]})):
          [{cells:['—','—','Метрики не опубликованы']}],
      });
    }
    downloadModelWorkbook(sheets);
  }
  return <section className="ml-panel slr-md-comparison" aria-labelledby="slr-md-comparison">
    <div className="slr-md-table-head">
      <div><h2 id="slr-md-comparison">Сравнение всех моделей</h2><div className="slr-md-pills">
        <span className="ml-chip">Моделей с отчётом · {fmtInt(count)}</span><span className="ml-chip">Задач · {fmtInt(groups.length)}</span>
        {Array.isArray(costs)&&isNum(costs[0])&&isNum(costs[1])&&<span className="ml-chip">Хиты · FP {fmt(costs[0],2)} / FN {fmt(costs[1],2)}</span>}
        {isNum(snapshot?.research.k)&&<span className="ml-chip">Поиск · K = {fmtInt(snapshot?.research.k)}</span>}
      </div></div>
      <div className="slr-md-sort">
        {count>0&&<><button type="button" className="sm" onClick={()=>sortBy(key)} aria-label="Изменить направление сортировки" title={sortLabel}>{dir?'↓':'↑'}</button>
        <select aria-label="Сортировка моделей" value={key} onChange={e=>sortBy(e.target.value)}>
          <option value={PRIMARY}>Основная метрика задачи</option>{keys.map(k=><option key={k} value={k}>{dataMetric(k).name}</option>)}
        </select></>}
        <button type="button" className="sm" onClick={exportAll} aria-label="Скачать все метрики в Excel" title="Скачать все задачи в один Excel"><Icon name="download" size={16}/>Excel</button>
      </div>
    </div>
    {groups.map(g=>{
      const {task,winner}=g,cols=columns(g),best=bestValues(g),sortKey=activeKey(g);
      const descending=sortKey===key?dir:key===PRIMARY&&reverse?dataMetric(sortKey).lower:!dataMetric(sortKey).lower;
      return <div key={task.id} className="slr-md-comparison-group">
        <div className="slr-md-group-heading"><h3><Icon name={task.icon} size={16}/>{task.name}</h3><small>{fmtInt(g.models.length)} с отчётом · {dataMetric(task.primary).name} {dataMetric(task.primary).lower?'↓':'↑'}</small></div>
        {g.models.length>0?<div className="ml-scroll" tabIndex={0} role="region" aria-label={`Сравнение: ${task.name}`}>
          <table className="ml-table slr-md-table" aria-label={task.name}>
            <thead><tr><th scope="col" className="c-model">Модель</th>{cols.map(k=><th key={k} scope="col" aria-sort={k===sortKey?(descending?'descending':'ascending'):'none'} className={k===sortKey?'is-sorted':''}>
              <button type="button" className="ml-sort" onClick={()=>sortBy(k)} title={dataMetric(k).hint}>{dataMetric(k).name}{k===sortKey&&<span aria-hidden="true">{descending?'↓':'↑'}</span>}</button>
            </th>)}</tr></thead>
            <tbody>{rows(g).map(m=><tr key={m.id} className={winner?.id===m.id?'slr-md-leading':''}>
              <th scope="row" className="c-model"><div className="slr-md-table-model"><b>{m.name}{winner?.id===m.id&&<Winner title={winnerTitle(task)}/>}</b><small>{m.family}{m.baseline&&m.family!=='Baseline'?' · baseline':''}</small></div></th>
              {cols.map(k=>{const v=value(metrics,m.id,k);return <td key={k} className={isBest(v,best[k])?'is-best':''} title={v===undefined?'Не опубликовано для этой модели':k==='train_seconds'?trainingTime(m.id,raw)?.hint:String(v)}>{metricText(k,v)}</td>;})}
            </tr>)}</tbody>
          </table>
        </div>:<p className="slr-md-no-report">{task.id==='retrieval'&&snapshot?.research.query_count===0?'Нет размеченных запросов для оценки релевантности.':'Метрики задачи не опубликованы.'}</p>}
      </div>;
    })}
    <p className="ml-note">Столбцы формируются отдельно для каждой задачи. Прочерк — нет измерения модели. Excel содержит сводку лидеров и все модели по отдельным листам.</p>
  </section>;
}

export default function ModelDataPanel({ metrics:raw, snapshot, context }: {metrics:Metrics;snapshot?:DataSnapshot;context?:ModelDataContext}) {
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
        {groups.map(group=><Summary key={group.task.id} group={group} raw={raw} metrics={metrics} snapshot={snapshot} context={context}/>)}
      </div>
      <p className="ml-note">★ Лучшая оценка по основной метрике на test в рамках задачи. Доли выборок рассчитаны по опубликованным объёмам; разные задачи могут использовать разные когорты.</p>
    </section>
    <Comparison groups={groups} raw={raw} metrics={metrics} snapshot={snapshot} context={context}/>
  </div>;
}

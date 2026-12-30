import { useMemo, useState } from 'react';
import { Icon } from '../../components/ui';
import type { OverviewData } from '../Analytics';
import { fmt, fmtInt, isNum } from './format';
import { asRec } from './logic';
import { downloadStageWorkbook } from './sparkExport';
import type { Rec } from './types';

const KINDS = {spark:'Spark',ml:'ML',storage:'Хранилище',source:'Источники',other:'Без категории'} as const;
type Kind = keyof typeof KINDS;
type Stage = Rec & {id:string;name:string;kind:Kind;seconds:number;order:number;cpuAvg?:number;cpuPeak?:number};
const n = (v:unknown) => isNum(v) ? v : undefined;
const txt = (v:unknown) => typeof v==='string' && v.trim()?v:'—';
const numberText = (v:unknown) => isNum(v)?fmt(v,Number.isInteger(v)?0:2):txt(v);
const percent = (v:unknown) => isNum(v)?`${fmt(v,1)}%`:'—';
const gib = (v:unknown) => isNum(v)?`${fmt(v,2)} ГиБ`:'—';
function duration(v:unknown) {
  if(!isNum(v)||v<0)return '—';
  if(v<1)return `${fmtInt(v*1000)} мс`;
  if(v<10)return `${fmt(v,1)} с`;
  const sec=Math.round(v);
  return sec<60?`${sec} с`:`${Math.floor(sec/60)} мин ${sec%60} с`;
}
// Telemetry stores a share of each stage's own CPU quota. One busy core is 100%.
const cpuScale = '100% = одно полностью занятое ядро. Загрузка измерена в контейнере за время этапа.';
function cpuLoad(pct:unknown, cores:unknown) {
  return isNum(pct) && pct>=0 && isNum(cores) && cores>0 ? pct*cores : undefined;
}
function cpuText(value:unknown) {
  return isNum(value) ? `${fmt(value, Number.isInteger(value) ? 0 : 1)}%` : '—';
}
function cpuSummary(spark:Rec, stages:Stage[]) {
  // Convert before taking the maximum. Stages can have different quotas.
  let peak:number|undefined;
  let weighted=0, seconds=0;
  for (const stage of stages) {
    if (isNum(stage.cpuPeak)) peak=Math.max(peak??0, stage.cpuPeak);
    if (isNum(stage.cpuAvg)) {
      weighted+=stage.cpuAvg*stage.seconds;
      seconds+=stage.seconds;
    }
  }
  const avg=isNum(spark.cpu_avg_cores) ? spark.cpu_avg_cores*100
    : seconds>0 ? weighted/seconds : cpuLoad(spark.cpu_avg_pct,spark.cpu_available);
  return {avg, peak:peak??cpuLoad(spark.cpu_peak_pct,spark.cpu_available)};
}
function getStages(spark:Rec): Stage[] {
  const detailed=(Array.isArray(spark.stages)?spark.stages:[]).flatMap((raw,i)=>{
    const r=asRec(raw);
    if(!isNum(r.seconds)||r.seconds<0||typeof r.name!=='string') return [];
    const kind=typeof r.kind==='string'&&Object.hasOwn(KINDS,r.kind)?r.kind as Kind:'other';
    return [{...r,id:`${String(r.id??i)}-${i}`,name:r.name,kind,seconds:r.seconds,order:i+1,
      cpuAvg:cpuLoad(r.cpu_avg_pct,r.cpu_available),cpuPeak:cpuLoad(r.cpu_peak_pct,r.cpu_available)}];
  });
  return detailed.length?detailed:Object.entries(asRec(spark.stage_seconds)).flatMap(([name,seconds],i)=>isNum(seconds)&&seconds>=0?[{id:`legacy-${i}`,name,kind:'other' as const,seconds,order:i+1}]:[]);
}
const share = (v:number,total:number)=>total>0?v/total*100:0;
const shareText=(v:number,total:number)=>total>0?(v>0&&share(v,total)<.1?'<0,1%':percent(share(v,total))):'—';
function Metric({label,value,title,hint}:{label:string;value:string;title?:string;hint?:string}) {
  return <div title={title}><dt>{label}</dt><dd>{value}{hint&&<small className="slr-spark-kpi-hint">{hint}</small>}</dd></div>;
}
export default function SparkPanel({spark,overview}:{spark:Rec;overview?:Pick<OverviewData,'review_rows'|'label_reviews'|'indexed_games'>}){
  const [query,setQuery]=useState(''),[sort,setSort]=useState<'time'|'order'>('time'),[kind,setKind]=useState<Kind|'all'>('all');
  const stages=useMemo(()=>getStages(spark),[spark]);
  const cpu=cpuSummary(spark,stages);
  const total=stages.reduce((s,r)=>s+r.seconds,0);
  const groups=(Object.keys(KINDS) as Kind[]).map(k=>({kind:k,count:stages.filter(r=>r.kind===k).length,seconds:stages.filter(r=>r.kind===k).reduce((s,r)=>s+r.seconds,0)})).filter(r=>r.count);
  const visible=stages.filter(r=>(kind==='all'||r.kind===kind)&&r.name.toLocaleLowerCase('ru').includes(query.trim().toLocaleLowerCase('ru'))).sort((a,b)=>sort==='time'?b.seconds-a.seconds||a.order-b.order:a.order-b.order);
  const missing=Array.isArray(spark.missing_groups)?spark.missing_groups.length:0;
  const sessions=Array.isArray(spark.spark_sessions)?spark.spark_sessions.map(asRec):[];
  const cores=typeof spark.master==='string'?(/^local\[(\d+)\]$/.exec(spark.master)?.[1]??null):null;
  const exportRows=()=>downloadStageWorkbook([
    ['№','Этап','Тип','Время, с','Доля, %','Строк','Единица строк','CPU сред., %','CPU пик, %','RAM пик, ГиБ','RAM конец, ГиБ','RAM лимит, ГиБ','Диск + пик, ГиБ','Свободно в конце, ГиБ','CPU доступно','Расчёт'],
    ...visible.map(r=>[r.order,r.name,KINDS[r.kind],r.seconds,total>0?share(r.seconds,total):undefined,n(r.rows),typeof r.row_unit==='string'?r.row_unit:undefined,r.cpuAvg,r.cpuPeak,n(r.ram_peak_gib),n(r.ram_end_gib),n(r.ram_limit_gib),n(r.disk_peak_delta_gib),n(r.disk_end_free_gib),n(r.cpu_available),txt(spark.run_id)])
  ]);
  const hasConfig=['version','master','cores','driver_memory','executor_memory','parallelism','shuffle_partitions','rows_before','rows_after'].some(k=>spark[k]!=null);
  return <section className="ml-panel slr-spark" id="spark" aria-labelledby="ml-d-spark">
    <div className="slr-spark-head">
      <div className="slr-spark-heading"><Icon name="spark" size={21}/><h2 id="ml-d-spark">Spark · Как это считалось</h2>{typeof spark.master==='string'&&<span className="ml-chip">{spark.master.startsWith('local')?'local':spark.master}</span>}{typeof spark.version==='string'&&<span className="ml-chip">Spark {spark.version}</span>}</div>
      {typeof spark.run_id==='string'&&<small>Расчёт <code>{spark.run_id}</code></small>}
    </div>
    {!stages.length&&!hasConfig?<div className="notice">Для опубликованной модели телеметрия не записана. После следующего успешного расчёта и публикации здесь появятся реальные показатели времени и ресурсов.</div>:<>
      {missing>0&&<div className="notice compact">Частичная телеметрия: для {missing} этапов пайплайна отсутствуют замеры. Сумма учитывает только записанные этапы.</div>}
      <div className="slr-spark-panel">
        <dl className="slr-spark-stats slr-spark-kpi" aria-label="Основные показатели Spark">
          <Metric label="Просканировано отзывов" value={fmtInt(overview?.review_rows)} hint="Масштаб обработки исходных данных" title="Сумма сканов, возможны пересечения"/>
          <Metric label="Отзывы в целевых окнах" value={fmtInt(overview?.label_reviews)} hint="Отзывы, непосредственно учтённые при формировании целевых показателей"/>
          <Metric label="Игры в поисковом индексе" value={fmtInt(overview?.indexed_games)} hint="Объём сформированного поискового индекса"/>
          <Metric label="Сумма этапов" value={duration(stages.length?total:spark.total_seconds)} hint="Суммарное время записанных этапов"/>
          <Metric label="CPU · пик" value={cpuText(cpu.peak)} hint="Максимальная загрузка CPU · 100% = 1 ядро" title={cpuScale}/>
          <Metric label="RAM · пик" value={gib(spark.ram_peak_gib)} hint="Максимум занятой памяти контейнера"/>
        </dl>
        <div className="slr-spark-groups">
          <div className="slr-spark-group">
            <h3 className="slr-spark-group-title">CPU и замеры</h3>
            <dl className="slr-spark-stats slr-spark-list">
              <Metric label="CPU · среднее" value={cpuText(cpu.avg)} title={cpuScale}/>
              <Metric label="CPU · среднее в ядрах" value={isNum(cpu.avg)?fmt(cpu.avg/100,2):'—'}/>
              <Metric label="Доля CPU сервера" value={percent(spark.cpu_host_pct)} title={`Средняя доля всех ядер сервера за этапы с замерами. Ядер на сервере — ${numberText(spark.host_cpus)}.`}/>
              <Metric label="CPU · доступно (макс.)" value={numberText(spark.cpu_available)}/>
              <Metric label="CPU · время с замерами" value={duration(spark.cpu_measured_seconds)}/>
              <Metric label="Этапов с замерами" value={fmtInt(stages.length)}/>
              <Metric label="Интервал замеров" value={isNum(spark.sample_interval_seconds)?duration(spark.sample_interval_seconds):'—'}/>
            </dl>
          </div>
          <div className="slr-spark-group">
            <h3 className="slr-spark-group-title">Память, диск и векторы</h3>
            <dl className="slr-spark-stats slr-spark-list">
              <Metric label="RAM · лимит" value={gib(spark.ram_limit_gib)}/>
              <Metric label="RAM · конец последнего этапа" value={gib(spark.ram_end_gib)}/>
              <Metric label="Диск · минимум свободно" value={gib(spark.disk_min_free_gib)}/>
              <Metric label="Диск · свободно в конце" value={gib(spark.disk_end_free_gib)}/>
              <Metric label="Векторы · рассчитано" value={fmtInt(spark.vectors_encoded)}/>
              <Metric label="Векторы · из кеша" value={fmtInt(spark.vectors_reused)}/>
            </dl>
          </div>
          <div className="slr-spark-group">
            <h3 className="slr-spark-group-title">Конфигурация Spark и ML</h3>
            <dl className="slr-spark-stats slr-spark-list">
              <Metric label="Потоки Spark" value={cores??numberText(spark.cores)}/>
              <Metric label="Parallelism" value={numberText(spark.parallelism)}/>
              <Metric label="Shuffle partitions" value={numberText(spark.shuffle_partitions)}/>
              <Metric label="Память драйвера" value={numberText(spark.driver_memory)}/>
              <Metric label="Память executor" value={numberText(spark.executor_memory)}/>
              <Metric label="Режим ML" value={txt(spark.ml_mode)}/>
              <Metric label="Spark-сессий записано" value={sessions.length?fmtInt(sessions.length):'—'}/>
            </dl>
          </div>
        </div>
      </div>
      {stages.length>0&&<>
        <div className="slr-spark-toolbar">
          <h3>Время по этапам <span className="ml-chip" aria-live="polite">{visible.length}/{stages.length}</span> <small>Σ {duration(total)}</small></h3>
          <div className="slr-spark-controls">
            <label className="slr-spark-search"><Icon name="search" size={16}/><input aria-label="Фильтр этапов по названию" type="search" placeholder="Фильтр этапов" value={query} onChange={e=>setQuery(e.target.value)}/></label>
            <div className="slr-spark-segment" role="group" aria-label="Порядок стадий"><button type="button" className="sm" aria-pressed={sort==='time'} onClick={()=>setSort('time')}>По времени</button><button type="button" className="sm" aria-pressed={sort==='order'} onClick={()=>setSort('order')}>По порядку</button></div>
            <button type="button" className="sm" disabled={!visible.length} onClick={exportRows} title="Скачать отфильтрованные этапы в Excel"><Icon name="download" size={16}/>Excel</button>
          </div>
        </div>
        <div className="slr-spark-breakdown">
          <div className="slr-spark-kinds" role="group" aria-label="Тип этапа">
            <button type="button" className="sm" aria-pressed={kind==='all'} onClick={()=>setKind('all')}>Все <b>{stages.length}</b></button>
            {groups.map(g=><button type="button" className="sm" key={g.kind} aria-pressed={kind===g.kind} onClick={()=>setKind(g.kind)} title={`${duration(g.seconds)} · ${shareText(g.seconds,total)}`}><i className="slr-spark-dot" data-kind={g.kind}/>{KINDS[g.kind]} <b>{g.count}</b><small>{shareText(g.seconds,total)}</small></button>)}
          </div>
          {total>0&&<div className="slr-spark-breakdown-bar" role="img" aria-label={groups.map(g=>`${KINDS[g.kind]}: ${shareText(g.seconds,total)}`).join('; ')}>{groups.filter(g=>g.seconds>0).map(g=><span key={g.kind} data-kind={g.kind} data-dim={kind!=='all'&&kind!==g.kind} style={{flexGrow:g.seconds}} title={`${KINDS[g.kind]} · ${duration(g.seconds)} · ${shareText(g.seconds,total)}`}/>)}</div>}
        </div>
        <div className="slr-spark-scroll" tabIndex={0} role="region" aria-label="Ресурсы и время по этапам">
          <table className="slr-spark-table"><thead><tr>{['Этап','Доля','Время','Строк','CPU сред. / пик','RAM пик','RAM конец','Диск + пик','Свободно в конце'].map(h=><th key={h} scope="col">{h}</th>)}</tr></thead>
          <tbody>{visible.map(r=><tr key={r.id}>
            <th scope="row"><div className="slr-spark-stage"><span className="mono muted">{String(r.order).padStart(2,'0')}</span><i className="slr-spark-dot" data-kind={r.kind} title={KINDS[r.kind]}/><span>{r.name}<small>{KINDS[r.kind]}</small></span></div></th>
            <td><div className="slr-spark-track" role="img" aria-label={`Доля общего времени: ${shareText(r.seconds,total)}`} title={`От суммы всех этапов: ${shareText(r.seconds,total)}`}><i data-kind={r.kind} style={{width:`${share(r.seconds,total)}%`}}/></div></td>
            <td title={`${fmt(r.seconds,3)} с`}><b>{duration(r.seconds)}</b><small>{shareText(r.seconds,total)}</small></td>
            <td title={txt(r.row_unit)}>{fmtInt(r.rows)}{typeof r.row_unit==='string'&&<small>{r.row_unit}</small>}</td>
            <td className={isNum(r.cpu_peak_pct)&&r.cpu_peak_pct>=90?'slr-spark-hot':''} title={cpuScale}>{cpuText(r.cpuAvg)} / {cpuText(r.cpuPeak)}</td>
            <td className={isNum(r.ram_peak_gib)&&isNum(r.ram_limit_gib)&&r.ram_peak_gib>=.9*r.ram_limit_gib?'slr-spark-hot':''} title={`Лимит: ${gib(r.ram_limit_gib)}`}>{gib(r.ram_peak_gib)}</td>
            <td>{gib(r.ram_end_gib)}</td><td>{gib(r.disk_peak_delta_gib)}</td><td>{gib(r.disk_end_free_gib)}</td>
          </tr>)}</tbody></table>
          {!visible.length&&<p className="slr-spark-empty">Нет этапов по выбранным фильтрам.</p>}
        </div>
      </>}
      {!stages.length&&<p className="ml-note">Длительности и ресурсы этапов в этом отчёте не записаны.</p>}
    </>}
  </section>;
}

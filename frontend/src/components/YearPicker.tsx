import { useEffect, useId, useRef, useState } from 'react';
import { Icon } from './ui';

export type DatePrecision = 'year' | 'month' | 'day';
/** Inclusive keys: YYYY, YYYY-MM or YYYY-MM-DD, according to precision. */
export type ReleaseDateRange = { precision: DatePrecision; from: string; to: string };

type Props = {
  min: number;
  max: number;
  value: ReleaseDateRange | null;
  onChange: (value: ReleaseDateRange | null) => void;
  knownBounds: boolean;
  loading?: boolean;
};

const MONTHS = ['Январь','Февраль','Март','Апрель','Май','Июнь','Июль','Август','Сентябрь','Октябрь','Ноябрь','Декабрь'];
const WEEKDAYS = ['Пн','Вт','Ср','Чт','Пт','Сб','Вс'];
const LEVELS: {value:DatePrecision;label:string}[] = [{value:'year',label:'Год'},{value:'month',label:'Месяц'},{value:'day',label:'День'}];
const pad = (n: number) => String(n).padStart(2,'0');
const yearKey = (y:number) => String(y).padStart(4,'0');
const monthKey = (y:number,m:number) => `${yearKey(y)}-${pad(m)}`;
const dayKey = (y:number,m:number,d:number) => `${monthKey(y,m)}-${pad(d)}`;
export const daysInMonth = (y:number,m:number) => new Date(Date.UTC(y,m,0)).getUTCDate();
const firstWeekday = (y:number,m:number) => (new Date(Date.UTC(y,m-1,1)).getUTCDay()+6)%7;

/** Read the known precision only, never infer an unknown month/day. */
export function releaseDateKey(date: string | undefined, precision: DatePrecision): string | undefined {
  if(!date || !/^\d{4}(?:$|-)/.test(date)) return undefined;
  const y=Number(date.slice(0,4));
  if(!Number.isInteger(y)||y<1) return undefined;
  if(precision==='year')return yearKey(y);
  if(!/^\d{4}-\d{2}(?:$|-)/.test(date))return undefined;
  const m=Number(date.slice(5,7));
  if(m<1||m>12)return undefined;
  if(precision==='month')return monthKey(y,m);
  if(!/^\d{4}-\d{2}-\d{2}(?:$|T|\s)/.test(date))return undefined;
  const d=Number(date.slice(8,10));
  if(d<1||d>daysInMonth(y,m))return undefined;
  return dayKey(y,m,d);
}
export function matchesReleaseDate(date:string|undefined, range:ReleaseDateRange|null) {
  if(!range)return true;
  const key=releaseDateKey(date,range.precision);
  return key!==undefined&&key>=range.from&&key<=range.to;
}
const formatKey = (key:string,precision:DatePrecision) => {
  if(precision==='year')return key;
  if(precision==='month')return `${key.slice(5,7)}.${key.slice(0,4)}`;
  return `${key.slice(8,10)}.${key.slice(5,7)}.${key.slice(0,4)}`;
};
const formatRange = (range:ReleaseDateRange) => range.from===range.to
  ?formatKey(range.from,range.precision)
  :`${formatKey(range.from,range.precision)} – ${formatKey(range.to,range.precision)}`;
const fullRange = (min:number,max:number) => min===max?String(min):`${min} – ${max}`;
const singleLabel:Record<DatePrecision,string>={year:'Один год',month:'Один месяц',day:'Один день'};

/** Calendar with a year → month → day drill-down and entire-period selection. */
export default function YearPicker({ min, max, value, onChange, knownBounds, loading = false }: Props) {
  const id=useId();
  const root=useRef<HTMLDivElement>(null);
  const trigger=useRef<HTMLButtonElement>(null);
  const grid=useRef<HTMLDivElement>(null);
  const [open,setOpen]=useState(false);
  const [precision,setPrecision]=useState<DatePrecision>('day');
  const [view,setView]=useState<DatePrecision>('year');
  const [mode,setMode]=useState<'single'|'range'>('range');
  const [cursorYear,setCursorYear]=useState(min);
  const [cursorMonth,setCursorMonth]=useState(1);
  const [start,setStart]=useState<string|null>(null);
  const [hover,setHover]=useState<string|null>(null);

  const close=(restoreFocus=false)=>{
    setOpen(false);setStart(null);setHover(null);
    if(restoreFocus)trigger.current?.focus();
  };
  const show=()=>{
    const p=value?.precision??'day';
    const y=value?Number(value.from.slice(0,4)):max;
    const m=value&&value.precision!=='year'?Number(value.from.slice(5,7)):1;
    setPrecision(p);
    setView(value?p:'year');
    setMode(value&&value.from===value.to?'single':'range');
    setCursorYear(Math.max(min,Math.min(max,y)));setCursorMonth(m);
    setStart(null);setHover(null);setOpen(true);
  };
  useEffect(()=>{
    if(!open)return;
    const dismiss=(e:PointerEvent)=>{
      if(!root.current?.contains(e.target as Node)){setOpen(false);setStart(null);setHover(null);}
    };
    document.addEventListener('pointerdown',dismiss);
    return ()=>document.removeEventListener('pointerdown',dismiss);
  },[open]);
  useEffect(()=>{
    if(!open)return;
    // Focus when opening or drilling into another level; keep navigation-button
    // focus when moving between adjacent months/years.
    const key=view==='year'?yearKey(cursorYear):view==='month'?monthKey(cursorYear,cursorMonth)
      :value?.precision==='day'&&value.from.startsWith(monthKey(cursorYear,cursorMonth))?value.from:dayKey(cursorYear,cursorMonth,1);
    const target=grid.current?.querySelector<HTMLButtonElement>(`[data-key="${key}"]`)??grid.current?.querySelector<HTMLButtonElement>('button[data-key]');
    target?.focus({preventScroll:true});
    // Scroll only the calendar's own year grid if the current year is outside it.
    if(target&&grid.current&&view==='year'){
      const box=grid.current;
      if(target.offsetTop<box.scrollTop||target.offsetTop+target.offsetHeight>box.scrollTop+box.clientHeight){
        box.scrollTop=Math.max(0,target.offsetTop-box.clientHeight/2);
      }
    }
  // Focus is tied to opening and changing level, not every cursor change.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[open,view]);

  const choose=(key:string)=>{
    if(mode==='single'){onChange({precision,from:key,to:key});close(true);return;}
    if(start===null){setStart(key);setHover(null);return;}
    onChange({precision,from:key<start?key:start,to:key<start?start:key});close(true);
  };
  const changePrecision=(next:DatePrecision)=>{
    if(next===precision)return;
    setPrecision(next);setView('year');setStart(null);setHover(null);
  };
  const changeView=(next:DatePrecision)=>{setView(next);setHover(null);};
  const moveYear=(delta:number)=>{
    const y=cursorYear+delta;
    if(y>=min&&y<=max){setCursorYear(y);setHover(null);}
  };
  const moveMonth=(delta:number)=>{
    const d=new Date(Date.UTC(cursorYear,cursorMonth-1+delta,1));
    const y=d.getUTCFullYear(),m=d.getUTCMonth()+1;
    if(y>=min&&y<=max){setCursorYear(y);setCursorMonth(m);setHover(null);}
  };
  const previousDisabled=view==='month'?cursorYear<=min:cursorYear<=min&&cursorMonth===1;
  const nextDisabled=view==='month'?cursorYear>=max:cursorYear>=max&&cursorMonth===12;
  const draftEnd=hover??start;
  const displayed= start!==null&&draftEnd!==null
    ?{precision,from:start<draftEnd?start:draftEnd,to:start<draftEnd?draftEnd:start}
    :value?.precision===precision?value:null;
  const label=loading?'Загрузка…':value?formatRange(value):knownBounds?fullRange(min,max):'Все даты';
  const drill=view!==precision;
  const hint=start!==null
    ?`Начало: ${formatKey(start,precision)}. ${drill?'Перейдите к нужному периоду.':'Выберите конец периода.'}`
    :drill?(view==='year'?'Выберите год, чтобы открыть месяцы.':'Выберите месяц, чтобы открыть дни.')
    :mode==='single'?`Выберите ${precision==='year'?'год':precision==='month'?'месяц':'день'}.`:'Выберите начало и конец периода.';

  const calendarButton=(key:string,body:string|number,aria:string,activate:()=>void,columns:number,context=false)=>{
    const selected=!drill&&displayed!==null&&key>=displayed.from&&key<=displayed.to;
    const edge=selected&&(key===displayed?.from||key===displayed?.to);
    return <button type="button" key={key} data-key={key} aria-label={aria}
      aria-pressed={drill?undefined:selected} aria-current={drill&&context?'true':undefined}
      className={'year-picker-year'+(selected?' selected':'')+(edge?' edge':'')+(drill&&context?' context':'')}
      onMouseEnter={()=>{if(!drill&&start!==null)setHover(key);}}
      onFocus={()=>{if(!drill&&start!==null)setHover(key);}}
      onClick={activate}
      onKeyDown={e=>{
        const offset=({ArrowLeft:-1,ArrowRight:1,ArrowUp:-columns,ArrowDown:columns} as Record<string,number>)[e.key];
        if(offset===undefined&&e.key!=='Home'&&e.key!=='End')return;
        e.preventDefault();
        const buttons=Array.from(grid.current?.querySelectorAll<HTMLButtonElement>('button[data-key]')??[]);
        const index=buttons.indexOf(e.currentTarget);
        const next=e.key==='Home'?0:e.key==='End'?buttons.length-1:Math.max(0,Math.min(buttons.length-1,index+offset));
        buttons[next]?.focus();
      }}>{body}</button>;
  };

  return <div className="year-picker" ref={root}
    onBlur={e=>{if(e.relatedTarget&&!e.currentTarget.contains(e.relatedTarget as Node))close();}}
    onKeyDown={e=>{if(e.key==='Escape'&&open){e.preventDefault();e.stopPropagation();close(true);}}}>
    <label htmlFor={id}>Дата релиза</label>
    <button id={id} ref={trigger} type="button" className="year-picker-trigger" title={label}
      aria-haspopup="dialog" aria-expanded={open} aria-controls={open?`${id}-calendar`:undefined}
      aria-label={`Дата релиза: ${label}`} disabled={loading} onClick={()=>open?close():show()}>
      <svg className="icon" aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
        <rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v4m10-4v4M3 10h18M8 14h2m4 0h2m-8 3h2m4 0h2"/>
      </svg><span>{label}</span><Icon name="chevron" size={16} className={open?'year-picker-chevron open':'year-picker-chevron'}/>
    </button>
    {open&&<div className="year-picker-popover" id={`${id}-calendar`} role="dialog" aria-label="Календарь дат релиза">
      <div className="year-picker-top"><h3>Дата релиза</h3><button type="button" className="ghost sm" aria-label="Закрыть календарь" onClick={()=>close(true)}><Icon name="close" size={15}/></button></div>
      <div className="year-picker-levels" role="group" aria-label="Точность выбора даты">
        {LEVELS.map(level=><button type="button" key={level.value} aria-pressed={precision===level.value} onClick={()=>changePrecision(level.value)}>{level.label}</button>)}
      </div>
      <div className="year-picker-modes" role="group" aria-label="Способ выбора периода">
        <button type="button" aria-pressed={mode==='single'} onClick={()=>{setMode('single');setStart(null);setHover(null);}}>{singleLabel[precision]}</button>
        <button type="button" aria-pressed={mode==='range'} onClick={()=>{setMode('range');setStart(null);setHover(null);}}>Диапазон</button>
      </div>
      <p className="year-picker-hint" aria-live="polite">{hint}</p>
      {view!=='year'&&<div className="year-picker-nav">
        <button type="button" className="ghost sm" aria-label={view==='month'?'Предыдущий год':'Предыдущий месяц'} disabled={previousDisabled} onClick={()=>view==='month'?moveYear(-1):moveMonth(-1)}><Icon name="chevron" className="year-picker-prev" size={16}/></button>
        <div className="year-picker-nav-title">
          {view==='day'&&<button type="button" className="ghost sm" aria-label={`Выбрать месяц: ${MONTHS[cursorMonth-1]}`} onClick={()=>changeView('month')}>{MONTHS[cursorMonth-1]}<Icon name="chevron" size={13}/></button>}
          <button type="button" className="ghost sm" aria-label={`Выбрать год: ${cursorYear}`} onClick={()=>changeView('year')}>{cursorYear}<Icon name="chevron" size={13}/></button>
        </div>
        <button type="button" className="ghost sm" aria-label={view==='month'?'Следующий год':'Следующий месяц'} disabled={nextDisabled} onClick={()=>view==='month'?moveYear(1):moveMonth(1)}><Icon name="chevron" className="year-picker-next" size={16}/></button>
      </div>}
      {view==='day'&&<div className="year-picker-weekdays" aria-hidden="true">{WEEKDAYS.map(d=><span key={d}>{d}</span>)}</div>}
      <div className={`year-picker-grid view-${view}`} ref={grid} role="group" aria-label={view==='year'?'Доступные годы':view==='month'?'Доступные месяцы':'Дни месяца'} onMouseLeave={()=>setHover(null)}>
        {view==='year'&&Array.from({length:Math.max(0,max-min+1)},(_,i)=>min+i).map(y=>calendarButton(yearKey(y),y,String(y),()=>{
          if(precision==='year')choose(yearKey(y));else{setCursorYear(y);changeView('month');}
        },5,y===cursorYear))}
        {view==='month'&&MONTHS.map((m,i)=>calendarButton(monthKey(cursorYear,i+1),m,`${m} ${cursorYear}`,()=>{
          if(precision==='month')choose(monthKey(cursorYear,i+1));else{setCursorMonth(i+1);changeView('day');}
        },3,i+1===cursorMonth))}
        {view==='day'&&Array.from({length:firstWeekday(cursorYear,cursorMonth)},(_,i)=><span className="year-picker-blank" aria-hidden="true" key={`blank-${i}`}/>)}
        {view==='day'&&Array.from({length:daysInMonth(cursorYear,cursorMonth)},(_,i)=>i+1).map(d=>calendarButton(dayKey(cursorYear,cursorMonth,d),d,formatKey(dayKey(cursorYear,cursorMonth,d),'day'),()=>choose(dayKey(cursorYear,cursorMonth,d)),7))}
      </div>
      <div className="year-picker-footer">
        {value&&<small>Выбрано: {formatRange(value)}</small>}
        <button type="button" className="ghost sm" onClick={()=>{onChange(null);close(true);}}>Все даты</button>
      </div>
    </div>}
  </div>;
}

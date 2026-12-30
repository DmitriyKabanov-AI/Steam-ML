import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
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
type Bounds = { from: string; to: string };
const ordered = (a:string,b:string):Bounds => a<=b?{from:a,to:b}:{from:b,to:a};
const precisionRank:Record<DatePrecision,number>={year:0,month:1,day:2};
const keyLength:Record<DatePrecision,number>={year:4,month:7,day:10};
const stepLabels:Record<DatePrecision,string>={year:'год',month:'месяц',day:'день'};
const yearOfKey=(key:string)=>Number(key.slice(0,4));
const monthOfKey=(key:string)=>Number(key.slice(5,7));

/** Two clicks at every level, with the selected period constraining the next level. */
export default function YearPicker({ min, max, value, onChange, knownBounds, loading = false }: Props) {
  const id=useId();
  const root=useRef<HTMLDivElement>(null);
  const trigger=useRef<HTMLButtonElement>(null);
  const grid=useRef<HTMLDivElement>(null);
  const [open,setOpen]=useState(false);
  const [view,setView]=useState<DatePrecision>('year');
  const [years,setYears]=useState<Bounds|null>(null);
  const [months,setMonths]=useState<Bounds|null>(null);
  const [cursorYear,setCursorYear]=useState(min);
  const [cursorMonth,setCursorMonth]=useState(1);
  const [start,setStart]=useState<string|null>(null);
  const [hover,setHover]=useState<string|null>(null);

  const close=(restoreFocus=false)=>{
    setOpen(false);setStart(null);setHover(null);
    if(restoreFocus)trigger.current?.focus({preventScroll:true});
  };
  const show=()=>{
    setView('year');setYears(null);setMonths(null);
    setCursorYear(Math.max(min,Math.min(max,value?yearOfKey(value.from):max)));
    setCursorMonth(1);setStart(null);setHover(null);setOpen(true);
  };
  useEffect(()=>{
    if(!open)return;
    const dismiss=(e:PointerEvent)=>{
      if(!root.current?.contains(e.target as Node)){setOpen(false);setStart(null);setHover(null);}
    };
    document.addEventListener('pointerdown',dismiss);
    return ()=>document.removeEventListener('pointerdown',dismiss);
  },[open]);
  useLayoutEffect(()=>{
    if(!open)return;
    // Resolve focus and any initial calendar scroll before painting.
    // Focus at each drill-down and when the first boundary advances the
    // calendar to the last selected year/month. Navigation arrows retain focus.
    const d=start&&view==='day'?Math.min(Number(start.slice(8,10)),daysInMonth(cursorYear,cursorMonth)):1;
    const key=view==='year'?(start??yearKey(cursorYear)):view==='month'?monthKey(cursorYear,cursorMonth):dayKey(cursorYear,cursorMonth,d);
    const target=grid.current?.querySelector<HTMLButtonElement>(`[data-key="${key}"]`)??grid.current?.querySelector<HTMLButtonElement>('button[data-key]');
    // A clicked year is already the active control. Do not recenter the
    // scrollable list just because the first boundary has been selected.
    if(view==='year'&&start!==null&&target===document.activeElement)return;
    target?.focus({preventScroll:true});
    if(target&&grid.current&&view==='year'&&start===null){
      const box=grid.current;
      if(target.offsetTop<box.scrollTop||target.offsetTop+target.offsetHeight>box.scrollTop+box.clientHeight){
        box.scrollTop=Math.max(0,target.offsetTop-box.clientHeight/2);
      }
    }
  // Focus the newly opened step/endpoint, not every navigation click.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  },[open,view,start]);

  const apply=(precision:DatePrecision,bounds:Bounds)=>{
    onChange({precision,...bounds});close(true);
  };
  const choose=(key:string)=>{
    if(start===null){
      setStart(key);setHover(null);
      // The selected years/months constrain the next level. Start in the
      // lower boundary, then jump to the upper boundary for the second
      // click. Navigation within those bounds remains available.
      if(view==='month'&&years){
        setCursorMonth(monthOfKey(key));
        setCursorYear(yearOfKey(years.to));
      }
      if(view==='day'&&months){
        setCursorYear(yearOfKey(months.to));
        setCursorMonth(monthOfKey(months.to));
      }
      return;
    }
    const selected=ordered(start,key);
    setStart(null);setHover(null);
    if(view==='year'){
      setYears(selected);setMonths(null);
      setCursorYear(yearOfKey(selected.from));setCursorMonth(1);setView('month');
    }else if(view==='month'){
      setMonths(selected);
      setCursorYear(yearOfKey(selected.from));setCursorMonth(monthOfKey(selected.from));setView('day');
    }else{
      apply('day',selected);
    }
  };
  const backToYears=()=>{
    setStart(null);setHover(null);setMonths(null);
    if(years)setCursorYear(yearOfKey(years.from));
    setView('year');
  };
  const backToMonths=()=>{
    if(!years)return;
    const key=months?.from??years.from+'-01';
    setCursorYear(yearOfKey(key));setCursorMonth(monthOfKey(key));
    setStart(null);setHover(null);setView('month');
  };

  const minYear=years?yearOfKey(years.from):min;
  const maxYear=years?yearOfKey(years.to):max;
  const minMonth=months?.from??monthKey(minYear,1);
  const maxMonth=months?.to??monthKey(maxYear,12);
  const currentMonth=monthKey(cursorYear,cursorMonth);
  const moveYear=(delta:number)=>{
    const y=cursorYear+delta;
    if(y>=minYear&&y<=maxYear){setCursorYear(y);setHover(null);}
  };
  const moveMonth=(delta:number)=>{
    const d=new Date(Date.UTC(cursorYear,cursorMonth-1+delta,1));
    const y=d.getUTCFullYear(),m=d.getUTCMonth()+1,key=monthKey(y,m);
    if(key>=minMonth&&key<=maxMonth){setCursorYear(y);setCursorMonth(m);setHover(null);}
  };
  const previousDisabled=view==='month'?cursorYear<=minYear:currentMonth<=minMonth;
  const nextDisabled=view==='month'?cursorYear>=maxYear:currentMonth>=maxMonth;

  let displayed:Bounds|null=start!==null?ordered(start,hover??start):view==='year'?years:view==='month'?months:null;
  // When reopening, project the previous committed range onto the current
  // level, without inventing unknown finer-grained boundaries.
  if(!displayed&&value&&precisionRank[value.precision]>=precisionRank[view]){
    const len=keyLength[view], projected={from:value.from.slice(0,len),to:value.to.slice(0,len)};
    const low=view==='year'?yearKey(min):view==='month'?monthKey(minYear,1):minMonth+'-01';
    const high=view==='year'?yearKey(max):view==='month'?monthKey(maxYear,12):maxMonth+'-31';
    if(projected.from>=low&&projected.to<=high)displayed=projected;
  }
  const label=loading?'Загрузка…':value?formatRange(value):knownBounds?fullRange(min,max):'Все даты';
  const unit=stepLabels[view];
  const hint=start===null
    ?`Выберите первый и последний ${unit}. Для одного — два клика.`
    :`Начало: ${formatKey(start,view)}. Выберите последний ${unit}.`;

  const calendarButton=(key:string,body:string|number,aria:string,columns:number)=>{
    const selected=displayed!==null&&key>=displayed.from&&key<=displayed.to;
    const edge=selected&&(key===displayed?.from||key===displayed?.to);
    return <button type="button" key={key} data-key={key} aria-label={aria} aria-pressed={selected}
      className={'year-picker-year'+(selected?' selected':'')+(edge?' edge':'')}
      onMouseEnter={()=>{if(start!==null)setHover(key);}}
      onFocus={()=>{if(start!==null)setHover(key);}}
      onClick={()=>choose(key)}
      onKeyDown={e=>{
        const offset=({ArrowLeft:-1,ArrowRight:1,ArrowUp:-columns,ArrowDown:columns} as Record<string,number>)[e.key];
        if(offset===undefined&&e.key!=='Home'&&e.key!=='End')return;
        e.preventDefault();
        const buttons=Array.from(grid.current?.querySelectorAll<HTMLButtonElement>('button[data-key]')??[]);
        const index=buttons.indexOf(e.currentTarget);
        const next=e.key==='Home'?0:e.key==='End'?buttons.length-1:Math.max(0,Math.min(buttons.length-1,index+offset));
        const target=buttons[next];
        target?.focus({preventScroll:true});
        const box=grid.current;
        if(target&&box){
          if(target.offsetTop<box.scrollTop)box.scrollTop=target.offsetTop;
          else if(target.offsetTop+target.offsetHeight>box.scrollTop+box.clientHeight){
            box.scrollTop=target.offsetTop+target.offsetHeight-box.clientHeight;
          }
        }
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
      <p className="year-picker-hint" aria-live="polite">{hint}</p>
      <div className="year-picker-calendar">
      {view!=='year'&&<div className="year-picker-nav">
        <button type="button" className="ghost sm" aria-label={view==='month'?'Предыдущий год':'Предыдущий месяц'} disabled={previousDisabled} onClick={()=>view==='month'?moveYear(-1):moveMonth(-1)}><Icon name="chevron" className="year-picker-prev" size={16}/></button>
        <div className="year-picker-nav-title">
          {view==='day'&&<button type="button" className="ghost sm" aria-label={`Выбрать месяц: ${MONTHS[cursorMonth-1]}`} onClick={backToMonths}>{MONTHS[cursorMonth-1]}<Icon name="chevron" size={13}/></button>}
          <button type="button" className="ghost sm" aria-label={`Выбрать год: ${cursorYear}`} onClick={backToYears}>{cursorYear}<Icon name="chevron" size={13}/></button>
        </div>
        <button type="button" className="ghost sm" aria-label={view==='month'?'Следующий год':'Следующий месяц'} disabled={nextDisabled} onClick={()=>view==='month'?moveYear(1):moveMonth(1)}><Icon name="chevron" className="year-picker-next" size={16}/></button>
      </div>}
      {view==='day'&&<div className="year-picker-weekdays" aria-hidden="true">{WEEKDAYS.map(d=><span key={d}>{d}</span>)}</div>}
      <div className={`year-picker-grid view-${view}`} ref={grid} role="group" aria-label={view==='year'?'Доступные годы':view==='month'?'Доступные месяцы':'Дни месяца'} onMouseLeave={()=>setHover(null)}>
        {view==='year'&&Array.from({length:Math.max(0,max-min+1)},(_,i)=>min+i).map(y=>calendarButton(yearKey(y),y,String(y),5))}
        {view==='month'&&MONTHS.map((m,i)=>calendarButton(monthKey(cursorYear,i+1),m,`${m} ${cursorYear}`,3))}
        {view==='day'&&Array.from({length:firstWeekday(cursorYear,cursorMonth)},(_,i)=><span className="year-picker-blank" aria-hidden="true" key={`blank-${i}`}/>)}
        {view==='day'&&Array.from({length:daysInMonth(cursorYear,cursorMonth)},(_,i)=>i+1).map(d=>calendarButton(dayKey(cursorYear,cursorMonth,d),d,formatKey(dayKey(cursorYear,cursorMonth,d),'day'),7))}
      </div>
      </div>
      <div className="year-picker-footer">
        {view==='year'&&value&&<small>Выбрано: {formatRange(value)}</small>}
        {view==='month'&&years&&<button type="button" className="ghost sm" aria-label="Применить выбранные годы целиком" onClick={()=>apply('year',years)}>Весь период</button>}
        {view==='day'&&months&&<button type="button" className="ghost sm" aria-label="Применить выбранные месяцы целиком" onClick={()=>apply('month',months)}>Весь период</button>}
        <button type="button" className="ghost sm" onClick={()=>{onChange(null);close(true);}}>Все даты</button>
      </div>
    </div>}
  </div>;
}

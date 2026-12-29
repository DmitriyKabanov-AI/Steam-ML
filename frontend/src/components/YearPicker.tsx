import { useEffect, useId, useRef, useState } from 'react';
import { Icon } from './ui';

export type YearRange = [number, number];
type Props = {
  min: number;
  max: number;
  value: YearRange | null;
  onChange: (value: YearRange | null) => void;
  knownBounds: boolean;
  loading?: boolean;
};

const labelRange = (from: number, to: number) => from === to ? String(from) : `${from} – ${to}`;

/** One calendar-style control for a release year or inclusive release-year period. */
export default function YearPicker({ min, max, value, onChange, knownBounds, loading = false }: Props) {
  const id = useId();
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const grid = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<'single' | 'range'>('range');
  const [start, setStart] = useState<number | null>(null);
  const [hover, setHover] = useState<number | null>(null);

  const close = (restoreFocus = false) => {
    setOpen(false);
    setStart(null);
    setHover(null);
    if (restoreFocus) trigger.current?.focus();
  };
  const show = () => {
    setMode(value && value[0] === value[1] ? 'single' : 'range');
    setStart(null);
    setHover(null);
    setOpen(true);
  };
  useEffect(() => {
    if (!open) return;
    const dismiss = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) {
        setOpen(false);
        setStart(null);
        setHover(null);
      }
    };
    document.addEventListener('pointerdown', dismiss);
    return () => document.removeEventListener('pointerdown', dismiss);
  }, [open]);
  useEffect(() => {
    if (!open) return;
    // Focus the currently selected boundary (or first available year).
    // Only on open; selecting a range start must not steal focus.
    const year = value?.[0] ?? min;
    grid.current?.querySelector<HTMLButtonElement>(`[data-year="${year}"]`)?.focus();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  const choose = (year: number) => {
    if (mode === 'single') {
      onChange([year, year]);
      close(true);
    } else if (start === null) {
      setStart(year);
      setHover(null);
    } else {
      onChange([Math.min(start, year), Math.max(start, year)]);
      close(true);
    }
  };

  const previewEnd = hover ?? start;
  const displayRange: YearRange | null = start !== null && previewEnd !== null
    ? [Math.min(start, previewEnd), Math.max(start, previewEnd)]
    : value;
  const label = loading ? 'Загрузка…' : value ? labelRange(...value) : knownBounds ? labelRange(min, max) : 'Все годы';
  const years = Array.from({ length: Math.max(0, max - min + 1) }, (_, i) => min + i);

  return (
    <div className="year-picker" ref={root}
      onBlur={e => { if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget as Node)) close(); }}
      onKeyDown={e => { if (e.key === 'Escape' && open) { e.preventDefault(); e.stopPropagation(); close(true); } }}>
      <label htmlFor={id}>Год релиза</label>
      <button id={id} ref={trigger} type="button" className="year-picker-trigger"
        aria-haspopup="dialog" aria-expanded={open} aria-controls={open ? `${id}-calendar` : undefined}
        aria-label={`Год релиза: ${label}`} disabled={loading}
        onClick={() => open ? close() : show()}>
        <svg className="icon" aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v4m10-4v4M3 10h18M8 14h2m4 0h2m-8 3h2m4 0h2"/>
        </svg>
        <span>{label}</span>
        <Icon name="chevron" size={16} className={open ? 'year-picker-chevron open' : 'year-picker-chevron'}/>
      </button>
      {open && <div className="year-picker-popover" id={`${id}-calendar`} role="dialog" aria-label="Календарь годов релиза">
        <div className="year-picker-top">
          <h3>Год релиза</h3>
          <button type="button" className="ghost sm" aria-label="Закрыть календарь" onClick={()=>close(true)}><Icon name="close" size={15}/></button>
        </div>
        <div className="year-picker-modes" role="group" aria-label="Способ выбора года">
          <button type="button" aria-pressed={mode==='single'} onClick={()=>{setMode('single');setStart(null);setHover(null);}}>Один год</button>
          <button type="button" aria-pressed={mode==='range'} onClick={()=>{setMode('range');setStart(null);setHover(null);}}>Диапазон</button>
        </div>
        <p className="year-picker-hint" aria-live="polite">
          {mode==='single'?'Выберите год релиза':start===null?'Выберите начало и конец периода':`Начало: ${start}. Выберите конец периода.`}
        </p>
        <div className="year-picker-grid" ref={grid} role="group" aria-label="Доступные годы" onMouseLeave={()=>setHover(null)}>
          {years.map(year => {
            const selected = displayRange !== null && year >= displayRange[0] && year <= displayRange[1];
            const edge = selected && (year === displayRange?.[0] || year === displayRange?.[1]);
            return <button type="button" key={year} data-year={year} aria-pressed={selected}
              className={'year-picker-year'+(selected?' selected':'')+(edge?' edge':'')}
              onMouseEnter={()=>{ if(start!==null) setHover(year); }}
              onFocus={()=>{ if(start!==null) setHover(year); }}
              onClick={()=>choose(year)}
              onKeyDown={e=>{
                const delta = ({ArrowLeft:-1,ArrowRight:1,ArrowUp:-5,ArrowDown:5} as Record<string,number>)[e.key];
                if(delta === undefined && e.key!=='Home' && e.key!=='End')return;
                e.preventDefault();
                const target=e.key==='Home'?min:e.key==='End'?max:Math.max(min,Math.min(max,year+delta));
                grid.current?.querySelector<HTMLButtonElement>(`[data-year="${target}"]`)?.focus();
              }}>{year}</button>;
          })}
        </div>
        <div className="year-picker-footer">
          {value && <small>Выбрано: {labelRange(...value)}</small>}
          <button type="button" className="ghost sm" onClick={()=>{onChange(null);close(true);}}>Все годы</button>
        </div>
      </div>}
    </div>
  );
}

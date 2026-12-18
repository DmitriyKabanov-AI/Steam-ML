import { useLayoutEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';

/* Shared interface primitives: icons, motion helpers, segmented controls, skeletons. */

export const reducedMotion = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

const iconPaths: Record<string, string> = {
  overview: 'M4 4h6v6H4z M14 4h6v6h-6z M4 14h6v6H4z M14 14h6v6h-6z',
  search: 'M20 20l-4.2-4.2 M17 10.5a6.5 6.5 0 1 1-13 0 6.5 6.5 0 0 1 13 0',
  predict: 'M3 17l6-6 4 4 8-9 M15 6h6v6',
  ml: 'M12 3l8.5 4.7v8.6L12 21l-8.5-4.7V7.7z M3.5 7.7L12 12.4l8.5-4.7 M12 12.4V21',
  sun: 'M12 2.5v2 M12 19.5v2 M2.5 12h2 M19.5 12h2 M5.3 5.3l1.4 1.4 M17.3 17.3l1.4 1.4 M5.3 18.7l1.4-1.4 M17.3 6.7l1.4-1.4 M16.5 12a4.5 4.5 0 1 1-9 0 4.5 4.5 0 0 1 9 0',
  moon: 'M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z',
  arrow: 'M5 12h14 M13 6l6 6-6 6',
  down: 'M12 4v14 M6 12l6 6 6-6',
  external: 'M14 4h6v6 M20 4l-9 9 M18 14v6H4V6h6',
  refresh: 'M20 11a8 8 0 0 0-14.6-4.5L4 8 M4 4v4h4 M4 13a8 8 0 0 0 14.6 4.5L20 16 M20 20v-4h-4',
  download: 'M12 3v12 M7 10l5 5 5-5 M4 17v3h16v-3',
  share: 'M8.6 13.5l6.8 4 M15.4 6.5l-6.8 4 M21 5a3 3 0 1 1-6 0 3 3 0 0 1 6 0 M9 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0 M21 19a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
  reset: 'M4 12a8 8 0 1 0 2.3-5.7L4 8.6 M4 4v4.6h4.6',
  spark: 'M12 3v4 M12 17v4 M3 12h4 M17 12h4 M6 6l2.5 2.5 M15.5 15.5L18 18 M6 18l2.5-2.5 M15.5 8.5L18 6',
  similar: 'M8 8h12v12H8z M4 16V4h12',
  target: 'M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z M12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10z M12 11v2',
  line: 'M3 3v18h18 M6 16l5-6 4 3 6-8',
  tags: 'M3 3h8l10 10-8 8L3 11z M7 7h.01',
  cluster: 'M12 2v5 M5 10l5 3 M19 10l-5 3 M12 14v5 M10 7h4v4h-4z M3 7h4v4H3z M17 7h4v4h-4z M10 19h4v3h-4z',
  data: 'M4 5c0-4 16-4 16 0v14c0 4-16 4-16 0z M4 5c0 4 16 4 16 0 M4 12c0 4 16 4 16 0',
  market: 'M3 3v18h18 M7 16V9 M12 16V5 M17 16v-8',
  close: 'M6 6l12 12 M18 6L6 18',
  check: 'M5 12.5l4.5 4.5L19 7.5',
  chevron: 'M6 9l6 6 6-6',
};

export function Icon({ name, size = 18, className }: { name: string; size?: number; className?: string }) {
  return <svg className={'icon ' + (className || '')} aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d={iconPaths[name] || iconPaths.overview} /></svg>;
}

/** Ripple origin for every button-like control: the pointer position becomes --rx/--ry. */
export function installPressFeedback() {
  const onDown = (e: PointerEvent) => {
    const el = (e.target as Element | null)?.closest<HTMLElement>('button, .button, .action-card');
    if (!el || (el as HTMLButtonElement).disabled) return;
    const r = el.getBoundingClientRect();
    el.style.setProperty('--rx', `${e.clientX - r.left}px`);
    el.style.setProperty('--ry', `${e.clientY - r.top}px`);
    el.classList.remove('rippling');
    void el.offsetWidth; // restart the keyframe on repeated presses
    el.classList.add('rippling');
    window.setTimeout(() => el.classList.remove('rippling'), 520);
  };
  document.addEventListener('pointerdown', onDown, { passive: true });
  return () => document.removeEventListener('pointerdown', onDown);
}

/** Theme switch revealed as a circle growing from the toggle (View Transitions, with a plain fallback). */
export function switchTheme(apply: () => void, origin?: HTMLElement | null) {
  const doc = document as Document & { startViewTransition?: (cb: () => void) => { ready: Promise<void> } };
  if (!doc.startViewTransition || reducedMotion()) { apply(); return; }
  const r = origin?.getBoundingClientRect();
  const x = r ? r.left + r.width / 2 : innerWidth - 40, y = r ? r.top + r.height / 2 : 30;
  const end = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  const t = doc.startViewTransition(apply);
  t.ready.then(() => {
    document.documentElement.animate({ clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${end}px at ${x}px ${y}px)`] }, { duration: 520, easing: 'cubic-bezier(.16,1,.3,1)', pseudoElement: '::view-transition-new(root)' });
  }).catch(() => {});
}

/** Measures the active child of a container and exposes its box for a sliding indicator. */
export function useIndicator<T extends HTMLElement>(dep: unknown, selector: string) {
  const ref = useRef<T>(null);
  const [box, setBox] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  useLayoutEffect(() => {
    const root = ref.current; if (!root) return;
    const measure = () => {
      const el = root.querySelector<HTMLElement>(selector);
      setBox(el ? { x: el.offsetLeft, y: el.offsetTop, w: el.offsetWidth, h: el.offsetHeight } : null);
    };
    measure();
    const ro = new ResizeObserver(measure); ro.observe(root);
    root.querySelectorAll(':scope > *').forEach(c => ro.observe(c));
    return () => ro.disconnect();
  }, [dep, selector]);
  return { ref, box };
}

export function Indicator({ box, className = '' }: { box: { x: number; y: number; w: number; h: number } | null; className?: string }) {
  return box ? <span aria-hidden="true" className={'indicator ' + className} style={{ transform: `translate(${box.x}px, ${box.y}px)`, width: box.w, height: box.h }} /> : null;
}

/** Segmented control: standard toggle buttons with a thumb that slides between options. */
export function Segmented<V extends string>({ options, value, onChange, label, size }: { options: { value: V; label: ReactNode }[]; value: V | undefined; onChange: (v: V) => void; label: string; size?: 'sm' }) {
  const { ref, box } = useIndicator<HTMLDivElement>(value, 'button[aria-pressed=true]');
  return <div ref={ref} className={'segmented' + (size ? ' ' + size : '')} role="group" aria-label={label}>
    <Indicator box={box} className="segmented-thumb" />
    {options.map(o => <button type="button" key={o.value} aria-pressed={o.value === value} onClick={() => onChange(o.value)}>{o.label}</button>)}
  </div>;
}

/** FLIP: rows keep their identity when re-sorted and glide to their new chart position. */
export function useFlip<T extends HTMLElement>(dep: unknown) {
  const ref = useRef<T>(null);
  const last = useRef(new Map<string, number>());
  useLayoutEffect(() => {
    const root = ref.current; if (!root) return;
    const items = [...root.querySelectorAll<HTMLElement>('[data-flip]')];
    const next = new Map<string, number>();
    for (const el of items) next.set(el.dataset.flip!, el.getBoundingClientRect().top);
    if (!reducedMotion()) {
      for (const el of items) {
        const before = last.current.get(el.dataset.flip!), after = next.get(el.dataset.flip!)!;
        if (before === undefined) continue;
        const dy = before - after;
        if (Math.abs(dy) < 1) continue;
        el.animate([{ transform: `translateY(${dy}px)` }, { transform: 'translateY(0)' }], { duration: 420, easing: 'cubic-bezier(.16,1,.3,1)' });
        const rank = el.querySelector('.rank-move');
        rank?.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 1400, easing: 'ease-out', fill: 'forwards' });
      }
    }
    last.current = next;
  }, [dep]);
  return ref;
}

/** Chart position numeral: the product's signature unit. */
export function Rank({ n, total, best }: { n: number; total?: number; best?: boolean }) {
  return <span className={'rank' + (best ? ' best' : '')} aria-label={`Позиция ${n}${total ? ` из ${total}` : ''}`}><b>{String(n).padStart(2, '0')}</b>{total ? <small>/{total}</small> : null}</span>;
}

export function Skeleton({ rows = 3, chart = false }: { rows?: number; chart?: boolean }) {
  return <div className="skeleton" aria-hidden="true">{chart && <i className="sk-chart" />}{Array.from({ length: rows }, (_, i) => <i key={i} style={{ width: `${92 - i * 17}%` }} />)}</div>;
}

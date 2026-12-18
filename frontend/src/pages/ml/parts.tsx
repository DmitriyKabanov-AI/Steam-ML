import { useId, useState } from 'react';
import type { KeyboardEvent, ReactNode } from 'react';
import type { TaskStatus, TrustItem } from './types';

export const STATUS_LABEL: Record<TaskStatus, string> = { published: 'Опубликовано', research: 'Research', none: 'Нет отчёта' };

export function StatusBadge({ status }: { status: TaskStatus }) {
  return <span className={`ml-badge ${status}`}>{STATUS_LABEL[status]}</span>;
}

/** Explanation on hover and keyboard focus; Escape dismisses it without moving focus. */
export function InfoTip({ label, children }: { label: string; children: ReactNode }) {
  const id = useId();
  const [dismissed, setDismissed] = useState(false);
  const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setDismissed(true); };
  return (
    <span className={'ml-tip' + (dismissed ? ' is-dismissed' : '')} onMouseLeave={() => setDismissed(false)} onBlur={() => setDismissed(false)} onKeyDown={onKey}>
      <button type="button" className="ml-tip-btn" aria-label={`Что такое ${label}`} aria-describedby={id}>
        <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"><circle cx="8" cy="8" r="6.5" /><path d="M8 7.2v4M8 4.9v.1" /></svg>
      </button>
      <span role="tooltip" id={id} className="ml-tip-body">{children}</span>
    </span>
  );
}

export function Mark({ tone }: { tone: TrustItem['tone'] }) {
  const paths: Record<TrustItem['tone'], string> = {
    good: 'M3.5 8.5l3 3 6-7',
    warn: 'M8 3.5v5.5M8 11.6v.1',
    info: 'M8 7.5v4M8 4.9v.1',
  };
  return (
    <svg className={`ml-mark ${tone}`} viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      {tone === 'warn' ? <path d="M8 1.8l6.6 11.4H1.4z" strokeWidth="1.4" /> : <circle cx="8" cy="8" r="6.6" strokeWidth="1.4" />}
      <path d={paths[tone]} />
    </svg>
  );
}

export const toneWord = { good: 'Сильная сторона', warn: 'Ограничение', info: 'К сведению' } as const;

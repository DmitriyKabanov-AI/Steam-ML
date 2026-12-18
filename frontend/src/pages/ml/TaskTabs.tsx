import { useEffect } from 'react';
import type { KeyboardEvent } from 'react';
import { Icon, Indicator, reducedMotion, useIndicator } from '../../components/ui';
import { StatusBadge } from './parts';
import { TAB_DEFS } from './tasks';
import type { TabId, TaskStatus } from './types';

/** Horizontal task tabs: a sliding thumb, roving focus, and a scrollable strip on narrow screens. */
export default function TaskTabs({ active, onChange, statuses }: { active: TabId; onChange: (id: TabId) => void; statuses: Partial<Record<TabId, TaskStatus>> }) {
  const { ref, box } = useIndicator<HTMLDivElement>(active, '[aria-selected=true]');

  useEffect(() => {
    ref.current?.querySelector<HTMLElement>('[aria-selected=true]')?.scrollIntoView({ inline: 'nearest', block: 'nearest', behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [active, ref]);

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const i = TAB_DEFS.findIndex(t => t.id === active);
    const last = TAB_DEFS.length - 1;
    const next = e.key === 'ArrowRight' ? (i === last ? 0 : i + 1) : e.key === 'ArrowLeft' ? (i === 0 ? last : i - 1) : e.key === 'Home' ? 0 : e.key === 'End' ? last : -1;
    if (next < 0) return;
    e.preventDefault();
    const id = TAB_DEFS[next].id;
    onChange(id);
    requestAnimationFrame(() => document.getElementById(`ml-tab-${id}`)?.focus());
  };

  return (
    <div ref={ref} className="ml-tabs" role="tablist" aria-label="Задачи и разделы отчёта" onKeyDown={onKeyDown}>
      <Indicator box={box} className="ml-tab-thumb" />
      {TAB_DEFS.map(t => {
        const status = statuses[t.id];
        return (
          <button key={t.id} id={`ml-tab-${t.id}`} type="button" role="tab" className="ml-tab" aria-selected={active === t.id} aria-controls="ml-panel" tabIndex={active === t.id ? 0 : -1} onClick={() => onChange(t.id)}>
            <Icon name={t.icon} size={18} />
            <span className="ml-tab-text"><b>{t.name}</b>{status && <StatusBadge status={status} />}</span>
          </button>
        );
      })}
    </div>
  );
}

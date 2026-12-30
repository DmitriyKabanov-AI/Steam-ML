import { useEffect } from 'react';
import type { KeyboardEvent } from 'react';
import { Icon, Indicator, reducedMotion, useIndicator } from '../../components/ui';
import { StatusBadge } from './parts';
import { ANALYTICS_TABS, SECTION_TABS } from './tasks';
import type { TabId, TaskStatus } from './types';

/** Horizontal task tabs: a sliding thumb, roving focus, and a scrollable strip on narrow screens. */
export default function TaskTabs({ active, onChange, statuses = {}, scope }: { active: TabId; onChange: (id: TabId) => void; statuses?: Partial<Record<TabId, TaskStatus>>; scope: 'sections' | 'analytics' }) {
  const sections = scope === 'sections';
  const tabs = sections ? SECTION_TABS : ANALYTICS_TABS;
  const tabPrefix = sections ? 'ml-tab-' : 'ml-analytics-tab-';
  const panelId = sections ? 'ml-panel' : 'ml-analytics-panel';
  const { ref, box } = useIndicator<HTMLDivElement>(active, '[aria-selected=true]');

  useEffect(() => {
    ref.current?.querySelector<HTMLElement>('[aria-selected=true]')?.scrollIntoView({ inline: sections ? 'nearest' : 'center', block: 'nearest', behavior: reducedMotion() ? 'auto' : 'smooth' });
  }, [active, ref, sections]);

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const i = tabs.findIndex(t => t.id === active);
    const last = tabs.length - 1;
    const next = e.key === 'ArrowRight' ? (i === last ? 0 : i + 1) : e.key === 'ArrowLeft' ? (i === 0 ? last : i - 1) : e.key === 'Home' ? 0 : e.key === 'End' ? last : -1;
    if (next < 0) return;
    e.preventDefault();
    const id = tabs[next].id;
    onChange(id);
    requestAnimationFrame(() => document.getElementById(`${tabPrefix}${id}`)?.focus());
  };

  return (
    <div ref={ref} className={sections ? "ml-tabs" : "ml-analytics-tabs"} role="tablist" aria-label={sections ? "Разделы отчёта" : "Задачи аналитики и обзор рынка"} onKeyDown={onKeyDown}>
      <Indicator box={box} className="ml-tab-thumb" />
      {tabs.map(t => {
        const status = statuses[t.id];
        return (
          <button key={t.id} id={`${tabPrefix}${t.id}`} type="button" role="tab" className="ml-tab" aria-selected={active === t.id} aria-controls={panelId} tabIndex={active === t.id ? 0 : -1} onClick={() => onChange(t.id)}>
            <Icon name={t.icon} size={18} />
            <span className="ml-tab-text"><b>{t.name}</b>{status && <StatusBadge status={status} />}</span>
          </button>
        );
      })}
    </div>
  );
}

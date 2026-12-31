import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { HashRouter, NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import Search from './pages/Search';
import Predict from './pages/Predict';
import Ml from './pages/Ml';
import { Overview } from './pages/Analytics';
import { api } from './api';
import { Icon, Indicator, installPressFeedback, switchTheme, useIndicator } from './components/ui';
import './styles.css';

export type Health = 'loading' | 'ready' | 'partial' | 'error';
const links = [['/', 'Обзор', 'overview'], ['/search', 'Поиск игр', 'search'], ['/predict', 'Прогноз релиза', 'predict'], ['/ml', 'Качество моделей', 'ml']] as const;
const healthText: Record<Health, string> = { loading: 'Проверяем API', ready: 'API и модели готовы', partial: 'API доступен', error: 'API недоступен' };

function Layout() {
  const location = useLocation();
  const [theme, setTheme] = useState<'light' | 'dark'>(() => { try { const saved = localStorage.getItem('radar-theme'); if (saved === 'light' || saved === 'dark') return saved; } catch { } return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'; });
  const [health, setHealth] = useState<Health>('loading');
  const themeBtn = useRef<HTMLButtonElement>(null);
  const [reportTarget, setReportTarget] = useState<HTMLDivElement | null>(null);
  const nav = useIndicator<HTMLElement>(location.pathname, 'a.active');
  useEffect(() => { document.documentElement.dataset.theme = theme; try { localStorage.setItem('radar-theme', theme) } catch { } }, [theme]);
  useEffect(() => installPressFeedback(), []);
  useEffect(() => { const ctrl = new AbortController(); api<Record<string, unknown>>('/health', undefined, ctrl.signal).then(h => setHealth(h.status === 'ok' ? (h.model_ready === true && h.local_encoder_ready === true && h.prediction_history_ready === true ? 'ready' : 'partial') : 'error')).catch(() => { if (!ctrl.signal.aborted) setHealth('error') }); return () => ctrl.abort() }, []);
  useEffect(() => { window.scrollTo(0, 0) }, [location.pathname]);
  const active = links.find(l => l[0] === location.pathname);
  const isMl = /^\/ml\/?$/i.test(location.pathname);
  const toggleTheme = () => { const next = theme === 'dark' ? 'light' : 'dark'; switchTheme(() => { document.documentElement.dataset.theme = next; setTheme(next); }, themeBtn.current); };
  return <div className="shell">
    <a className="skip-link" href="#main">К содержимому</a>
    <aside className="sidebar">
      <NavLink className="brand" to="/" aria-label="Steam Launch Radar — на главную">
        <span className="brand-mark" aria-hidden="true"><svg viewBox="0 0 32 32" width="32" height="32"><circle cx="16" cy="16" r="13" fill="none" stroke="currentColor" strokeOpacity=".35" strokeWidth="1.5" /><circle cx="16" cy="16" r="7.5" fill="none" stroke="currentColor" strokeOpacity=".55" strokeWidth="1.5" /><path className="brand-sweep" d="M16 16 L16 3 A13 13 0 0 1 27.3 9.5 Z" fill="currentColor" fillOpacity=".9" /><circle cx="16" cy="16" r="2.2" fill="currentColor" /></svg></span>
        <span className="brand-text"><b>Steam Launch Radar</b><small>Аналитика игровых релизов</small></span>
      </NavLink>
      <nav ref={nav.ref} aria-label="Разделы" className="nav">
        <Indicator box={nav.box} className="nav-indicator" />
        {links.map(([path, label, icon]) => <NavLink key={path} to={path} end={path === '/'}><Icon name={icon} /><span>{label}</span></NavLink>)}
      </nav>
      <div className="sidebar-bottom">
        <span className={'health ' + health} title="Состояние при открытии страницы; не статус Airflow"><i />{healthText[health]}</span>
        <small>Steam · Data Engineering · ML</small>
      </div>
    </aside>
    <div className="workspace">
      <header className={isMl ? 'topbar ml-topbar' : 'topbar'}>
        <div className="breadcrumb">Steam Launch Radar <Icon name="chevron" size={14} className="crumb-sep" /> <b>{active?.[1] || 'Обзор'}</b></div>
        <div className="top-actions">
          <span className={'health compact-health ' + health} title="Состояние при открытии страницы; не статус Airflow"><i />{healthText[health]}</span>
          <button ref={themeBtn} className="theme-btn ghost" type="button" aria-label={theme === 'dark' ? 'Включить светлую тему' : 'Включить тёмную тему'} title={theme === 'dark' ? 'Светлая тема' : 'Тёмная тема'} onClick={toggleTheme}>
            <span className="theme-icons" data-theme-icon={theme}><Icon name="sun" /><Icon name="moon" /></span><span className="theme-label">{theme === 'dark' ? 'Светлая' : 'Тёмная'}</span>
          </button>
          {isMl && <div className="ml-report-slot" ref={setReportTarget} />}
        </div>
      </header>
      <main id="main">
        <div className="route" key={location.pathname}>
          <Routes><Route path="/" element={<Overview health={health} />} /><Route path="/market" element={<Navigate to="/ml?tab=market" replace />} /><Route path="/search" element={<Search />} /><Route path="/predict" element={<Predict />} /><Route path="/ml" element={<Ml reportTarget={reportTarget} />} /><Route path="/pipeline" element={<Navigate to="/ml?tab=data" replace />} /><Route path="*" element={<Navigate to="/" replace />} /></Routes>
        </div>
        <footer><span>Steam Launch Radar</span><span>Исследовательские оценки, не гарантия коммерческого результата.</span></footer>
      </main>
    </div>
  </div>;
}
createRoot(document.getElementById('root')!).render(<HashRouter><Layout /></HashRouter>);

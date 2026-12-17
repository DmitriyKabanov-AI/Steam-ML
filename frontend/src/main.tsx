import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { HashRouter, NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import Search from './pages/Search';
import Predict from './pages/Predict';
import Ml from './pages/Ml';
import { Overview, Market, Pipeline } from './pages/Analytics';
import { api } from './api';
import './styles.css';

const links = [ ['/', 'Обзор', 'overview'], ['/market','Аналитика рынка','market'], ['/search','Поиск игр','search'], ['/predict','Прогноз релиза','predict'], ['/ml','Качество моделей','ml'], ['/pipeline','Данные и архитектура','pipeline'] ];
function Glyph({name}: {name:string}) {
  const paths:Record<string,string> = {overview:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',market:'M3 3v18h18 M7 16v-5 M12 16V7 M17 16V4',search:'M21 21l-5-5 M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0',predict:'M3 17l6-6 4 4 8-11 M15 4h6v6',ml:'M12 3l9 5v8l-9 5-9-5V8z M3 8l9 5 9-5 M12 13v8',pipeline:'M4 3h16v5H4z M4 16h16v5H4z M12 8v8',sun:'M12 2v2 M12 20v2 M2 12h2 M20 12h2 M5 5l2 2 M17 17l2 2 M5 19l2-2 M17 7l2-2 M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0',moon:'M20 15a9 9 0 0 1-11-11 9 9 0 1 0 11 11z'};
  return <svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d={paths[name] || paths.overview}/></svg>;
}
function Layout() {
  const location=useLocation();
  const [theme,setTheme]=useState<'light'|'dark'>(()=>{try {const saved=localStorage.getItem('radar-theme'); if(saved==='light'||saved==='dark')return saved;}catch{} return matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';});
  const [ml,setMl]=useState(()=>{try{return localStorage.getItem('ml')==='1'}catch{return false}});
  const [health,setHealth]=useState<'loading'|'ready'|'partial'|'error'>('loading');
  useEffect(()=>{document.documentElement.dataset.theme=theme;try{localStorage.setItem('radar-theme',theme)}catch{}},[theme]);
  useEffect(()=>{try{localStorage.setItem('ml',ml?'1':'0')}catch{}},[ml]);
  useEffect(()=>{const ctrl=new AbortController(); api<Record<string,unknown>>('/health',undefined,ctrl.signal).then(h=>setHealth(h.status==='ok'?(h.model_ready===true&&h.local_encoder_ready===true&&h.prediction_history_ready===true?'ready':'partial'):'error')).catch(()=>{if(!ctrl.signal.aborted)setHealth('error')}); return()=>ctrl.abort()},[]);
  useEffect(()=>{window.scrollTo(0,0)},[location.pathname]);
  const active=links.find(l=>l[0]===location.pathname);
  return <div className="shell"><aside className="sidebar"><NavLink className="brand" to="/"><span className="brand-mark"><Glyph name="predict"/></span><span>Steam Launch Radar<small>Аналитика игровых релизов</small></span></NavLink><div className="nav-caption">РАБОЧЕЕ ПРОСТРАНСТВО</div><nav aria-label="Разделы">{links.map(([path,label,icon])=><NavLink key={path} to={path} end={path==='/'}><Glyph name={icon}/><span>{label}</span></NavLink>)}</nav><div className="sidebar-bottom"><span className="muted">Исследовательская платформа</span><small>Steam · Data Engineering · ML</small></div></aside><div className="workspace"><header className="topbar"><div className="breadcrumb">Платформа <span>/</span> <b>{active?.[1]||'Обзор'}</b></div><div className="top-actions"><span className={'health '+health} title="Состояние при открытии страницы; не статус Airflow"><i/>{{loading:'Проверяем API',ready:'API и модели готовы',partial:'API доступен',error:'API недоступен'}[health]}</span><label className="toggle"><input type="checkbox" checked={ml} onChange={e=>setMl(e.target.checked)}/><span>ML-режим</span></label><button className="theme-btn" type="button" aria-label={theme==='dark'?'Включить светлую тему':'Включить тёмную тему'} title={theme==='dark'?'Светлая тема':'Тёмная тема'} onClick={()=>setTheme(t=>t==='dark'?'light':'dark')}><Glyph name={theme==='dark'?'sun':'moon'}/><span>{theme==='dark'?'Светлая':'Тёмная'}</span></button></div></header><main><Routes><Route path="/" element={<Overview/>}/><Route path="/market" element={<Market/>}/><Route path="/search" element={<Search/>}/><Route path="/predict" element={<Predict ml={ml}/>}/><Route path="/ml" element={<Ml/>}/><Route path="/pipeline" element={<Pipeline/>}/><Route path="*" element={<Navigate to="/" replace/>}/></Routes><footer>Steam Launch Radar <span>Исследовательские оценки, не гарантия коммерческого результата.</span></footer></main></div></div>;
}
createRoot(document.getElementById('root')!).render(<HashRouter><Layout/></HashRouter>);

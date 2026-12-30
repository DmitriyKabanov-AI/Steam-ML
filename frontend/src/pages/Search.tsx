
import { useEffect, useMemo, useState } from 'react';
import { api, Game } from '../api';
import { genreLabel, PageHead, pct } from './Analytics';
import Choice from '../components/Choice';
import YearPicker, { matchesReleaseDate, releaseDateKey, type ReleaseDateRange } from '../components/YearPicker';
import { useMetadata, options, splitValues } from '../components/metadata';
import { useSearchParams } from 'react-router-dom';
import { Icon, Rank, Segmented, Skeleton } from '../components/ui';
import { DESCRIPTION_EXAMPLE_COUNT, createDescriptionDeck, rememberDescriptions, selectTitleExamples, titleExampleRequest } from './searchExamples';
import './searchExamples.css';
function GameCard({game,onSimilar,position,index}:{game:Game;onSimilar:()=>void;position:number;index:number}){const [broken,setBroken]=useState(false);return <article className="game-card" style={{'--i':Math.min(index,11)} as React.CSSProperties}><div className="cover">{broken?<div className="cover-placeholder"><Icon name="overview" size={22}/>Обложка недоступна</div>:<img src={`https://cdn.cloudflare.steamstatic.com/steam/apps/${game.app_id}/header.jpg`} alt="" loading="lazy" onError={()=>setBroken(true)}/>}<span className="cover-rank"><Rank n={position}/></span></div><div className="game-body"><h3>{game.name||'Без названия'}</h3><div className="game-meta"><span className="mono">App ID {game.app_id}</span>{game.release_date?<span>{game.release_date.slice(0,10)}</span>:null}</div>{game.genres&&<div className="tag-row">{game.genres.split(',').map(g=>g.trim()).filter(Boolean).map((g,i)=><span className="tag" key={`${g}-${i}`}>{genreLabel(g)}</span>)}</div>}{typeof game.similarity==='number'&&Number.isFinite(game.similarity)&&<div className="similarity" title="Сходство векторов описаний, а не вероятность или рейтинг."><div><span>Косинусное сходство</span><b>{pct(game.similarity)}</b></div><meter min={0} max={1} value={Math.max(0,Math.min(1,game.similarity))} aria-label="Косинусное сходство"/></div>}<div className="game-actions"><button type="button" onClick={onSimilar}><Icon name="similar" size={16}/>Похожие игры</button><a className="button ghost" href={`https://store.steampowered.com/app/${game.app_id}/`} target="_blank" rel="noreferrer">Steam<Icon name="external" size={14}/></a></div></div></article>}
export default function Search(){
  const [params]=useSearchParams();
  const [q,setQ]=useState(()=>params.get('q')?.slice(0,4000)||''),[mode,setMode]=useState<'search'|'lookup'>(()=>params.get('mode')==='lookup'?'lookup':'search'),[similar,setSimilar]=useState<Game>();
  const [rows,setRows]=useState<Game[]>(),[status,setStatus]=useState(''),[error,setError]=useState(false),[version,setVersion]=useState(0);
  const [dateRange,setDateRange]=useState<ReleaseDateRange|null>(null),[genres,setGenres]=useState<string[]>([]),[sort,setSort]=useState('default'),[limit,setLimit]=useState(25),[minSimilarity,setMinSimilarity]=useState('');
  const [bounds,setBounds]=useState<{min_year:number|null;max_year:number|null}>();
  const [boundsFailed,setBoundsFailed]=useState(false);
  const meta=useMetadata();
  useEffect(()=>{const c=new AbortController();api<{min_year:number|null;max_year:number|null}>('/dashboard/search-bounds',undefined,c.signal).then(r=>{if(!c.signal.aborted)setBounds(r)}).catch(()=>{if(!c.signal.aborted)setBoundsFailed(true)});return()=>c.abort()},[]);
  const minYear=bounds?.min_year??1900,maxYear=bounds?.max_year??2100;
  const knownBounds=bounds?.min_year!=null&&bounds?.max_year!=null;
  // The default full catalog range does not exclude games with missing dates.
  const filters=Boolean(dateRange||genres.length);
  // The two modes have independent suggestions and refresh state.
  const showExamples=!similar&&q.trim().length<3&&!status;
  const [descriptionDeck]=useState(()=>createDescriptionDeck());
  const [descriptionPage,setDescriptionPage]=useState(0);
  const descriptions=useMemo(()=>descriptionDeck.slice(
    descriptionPage*DESCRIPTION_EXAMPLE_COUNT,(descriptionPage+1)*DESCRIPTION_EXAMPLE_COUNT
  ),[descriptionDeck,descriptionPage]);
  const hasMoreDescriptions=(descriptionPage+1)*DESCRIPTION_EXAMPLE_COUNT<descriptionDeck.length;
  useEffect(()=>{
    if(showExamples&&mode==='search')rememberDescriptions(descriptions);
  },[mode,showExamples,descriptions]);

  const [nameSeed]=useState(()=>Math.floor(Math.random()*1000000000));
  const [nameSpin,setNameSpin]=useState(0);
  const [nameResponse,setNameResponse]=useState<{key:string;games:Game[];failed:boolean}>();
  const nameRequest=titleExampleRequest(dateRange,genres,nameSeed+nameSpin);
  // A response for old filters (or a previous refresh) must never be shown.
  const currentNameResponse=nameResponse?.key===nameRequest?nameResponse:undefined;
  useEffect(()=>{
    if(mode!=='lookup'||!showExamples)return;
    const c=new AbortController();
    api<{games?:Game[]}>(nameRequest,undefined,c.signal)
      .then(r=>{
        if(c.signal.aborted)return;
        if(!Array.isArray(r.games))throw new Error('Invalid search examples response');
        setNameResponse({key:nameRequest,games:r.games,failed:false});
      })
      .catch(()=>{
        if(!c.signal.aborted)setNameResponse({key:nameRequest,games:[],failed:true});
      });
    return()=>c.abort();
  },[mode,showExamples,nameRequest]);
  const names=useMemo(()=>selectTitleExamples(
    currentNameResponse?.games??[],dateRange,genres,sort
  ),[currentNameResponse,dateRange,genres,sort]);
  const nameLoading=mode==='lookup'&&!currentNameResponse;
  const refreshExamples=()=>{
    if(mode==='lookup')setNameSpin(s=>s+1);
    else if(hasMoreDescriptions)setDescriptionPage(p=>Math.min(p+1,Math.ceil(descriptionDeck.length/DESCRIPTION_EXAMPLE_COUNT)-1));
  };
  const visibleExamples=mode==='lookup'?names:descriptions;
  const spin=mode==='lookup'?nameSpin:descriptionPage;
  useEffect(()=>{const text=q.trim();setRows(undefined);setStatus('');setError(false);if(!similar&&text.length<3)return;const ctrl=new AbortController();const timer=setTimeout(()=>{setStatus('Ищем в опубликованном каталоге…');const fp=new URLSearchParams();if(dateRange){fp.set('from',dateRange.from);fp.set('to',dateRange.to)}if(genres.length)fp.set('genres',genres.join(','));if((mode==='search'||similar)&&minSimilarity!=='')fp.set('min_similarity',minSimilarity);const url=similar?`/similar/${similar.app_id}?k=50&${fp}`:`/${mode}?q=${encodeURIComponent(text)}${mode==='search'?'&k=50':''}&${fp}`;api<Game[]>(url,undefined,ctrl.signal).then(r=>{if(ctrl.signal.aborted)return;setRows(r);setStatus('')}).catch(e=>{if(!ctrl.signal.aborted){setError(true);setStatus(e.message)}})},550);return()=>{clearTimeout(timer);ctrl.abort()}},[q,mode,similar,version,dateRange,genres,minSimilarity]);
  const all=useMemo(()=>rows??[],[rows]);
  const genreOptions=options([...meta.genres.map(o=>o.value),...all.flatMap(g=>splitValues(g.genres||''))],genreLabel);
  const yearOf=(g:Game)=>{const y=Number(g.release_date?.slice(0,4));return Number.isInteger(y)&&y>0?y:undefined};
  const unknown=all.filter(g=>(dateRange&&releaseDateKey(g.release_date,dateRange.precision)===undefined)||(genres.length&&!g.genres)).length;
  const filtered=all.filter(g=>{if(!matchesReleaseDate(g.release_date,dateRange))return false;if(genres.length&&(!g.genres||!genres.some(v=>splitValues(g.genres||'').includes(v))))return false;if((mode==='search'||similar)&&minSimilarity!==''&&(g.similarity==null||g.similarity<Number(minSimilarity)/100))return false;return true});
  if(sort==='name')filtered.sort((a,b)=>(a.name||'').localeCompare(b.name||''));
  if(sort==='new'||sort==='old')filtered.sort((a,b)=>{const x=yearOf(a),y=yearOf(b);if(x===undefined)return y===undefined?0:1;if(y===undefined)return -1;return sort==='new'?y-x:x-y});
  const reset=()=>{setDateRange(null);setGenres([]);setSort('default');setMinSimilarity('');setLimit(25)};
  return <><PageHead title="Найдите похожую игру" description="Исследуйте конкурентов по описанию, названию или сходству с конкретной игрой."/>
    <section className="panel search-tools"><div className="search-mode"><Segmented label="Режим поиска" value={similar?undefined:mode} onChange={v=>{setSimilar(undefined);setMode(v)}} options={[{value:'search',label:'По описанию'},{value:'lookup',label:'По названию'}]}/>{similar&&<span className="tag accent">Похожие игры</span>}</div><div className="search-field"><Icon name="search" size={20}/><input className="big" type="search" aria-label="Поисковый запрос" value={q} maxLength={4000} onChange={e=>{setSimilar(undefined);setQ(e.target.value)}} placeholder={mode==='search'?'Опишите игру по-английски, например Cozy farming RPG with fishing':'Название игры, например Stardew Valley'}/>{status&&!error&&<span className="spinner" aria-hidden="true"/>}</div>
      <div className="search-filter-head"><h3>Фильтры результатов</h3><button type="button" className="ghost sm" onClick={reset}><Icon name="reset" size={15}/>Сбросить</button></div><div className="search-filters"><YearPicker min={minYear} max={maxYear} knownBounds={knownBounds} loading={!bounds&&!boundsFailed} value={dateRange} onChange={setDateRange}/><Choice label="Жанры (любой из выбранных)" options={genreOptions} values={genres} onChange={setGenres} placeholder="Все жанры"/><label>Сортировка<select value={sort} onChange={e=>setSort(e.target.value)}><option value="default">По порядку API</option><option value="new">Сначала новые</option><option value="old">Сначала старые</option><option value="name">По названию</option></select></label><label>На странице<select value={limit} onChange={e=>setLimit(+e.target.value)}><option value="10">10</option><option value="25">25</option><option value="50">50</option></select></label>{(mode==='search'||similar)&&<label>Сходство от<select value={minSimilarity} onChange={e=>setMinSimilarity(e.target.value)}><option value="">Любое</option>{[20,40,60,80,90].map(v=><option key={v} value={v}>{v}%</option>)}</select></label>}</div>
      <small>Дата, жанры и порог сходства фильтруются на сервере, до {mode==='lookup'&&!similar?20:50} игр из каталога. Сортировка и лимит применяются на клиенте. {mode==='lookup'&&!similar?'Дата и жанры берутся из поискового индекса.':''}</small>{boundsFailed&&<div className="notice compact">Не удалось загрузить границы каталога. Доступен выбор годов с 1900 по 2100.</div>}</section>
    {similar&&<div className="panel-heading"><h2>Похожие на «{similar.name||similar.app_id}»</h2><button type="button" onClick={()=>setSimilar(undefined)}><Icon name="arrow" size={16} className="flip-x"/>Вернуться к запросу</button></div>}{status&&error&&<div className="notice error" role="alert">{status}<button onClick={()=>setVersion(v=>v+1)}><Icon name="refresh" size={16}/>Повторить</button></div>}{status&&!error&&<div className="grid" role="status" aria-label={status}>{Array.from({length:6},(_,i)=><div className="game-card skeleton-card" key={i}><i className="sk-cover"/><Skeleton rows={3}/></div>)}</div>}{filters&&unknown>0&&<div className="notice compact">У {unknown} из {all.length} результатов нет подтверждённых данных для выбранных фильтров. Они не включены в отфильтрованный список.</div>}
    {showExamples&&<section className="panel search-empty"><Icon name="search" size={28}/><h2>Поиск по каталогу Steam</h2><p>Опишите механики и сеттинг по-английски или введите название игры. Минимум три символа.</p>
      <div className="try search-try">
        <div className="try-head">
          <span>Попробуйте запрос</span>
          <button type="button" className="try-refresh" onClick={refreshExamples} disabled={mode==='search'&&!hasMoreDescriptions} aria-label="Показать другие варианты" title="Другие варианты">
            <span key={mode+'-'+spin} className={spin?'spin-once':''}><Icon name="refresh" size={14}/></span>
          </button>
        </div>
        <div className="try-chips" data-mode={mode} key={mode+'-'+spin} aria-busy={nameLoading} aria-live="polite">
          {nameLoading?<p className="try-message muted">Подбираем игры по выбранным фильтрам…</p>:
            mode==='lookup'&&currentNameResponse?.failed?<p className="try-message muted">Не удалось загрузить варианты. Повторите.</p>:
            !visibleExamples.length?<p className="try-message muted">{mode==='lookup'?'Нет вариантов названий по выбранным фильтрам.':'Все варианты описаний в этой сессии уже показаны.'}</p>:
            visibleExamples.map(t=><button type="button" className="chip" key={t} onClick={()=>{setSimilar(undefined);setQ(t)}}>{t}</button>)}
        </div>
      </div>
    </section>}{rows&&<div className="panel-heading"><h2>Результаты поиска</h2><span className="muted">Показано {Math.min(limit,filtered.length)} из {filtered.length} · получено {all.length}</span></div>}{rows&&!filtered.length&&<section className="panel search-empty"><Icon name="close" size={28}/><h2>Нет подтверждённых совпадений</h2><p>Измените запрос или ослабьте фильтры.</p></section>}<div className="grid">{filtered.slice(0,limit).map((g,i)=><GameCard key={`${similar?.app_id||0}-${g.app_id}`} game={g} position={i+1} index={i} onSimilar={()=>{setSimilar(g);window.scrollTo({top:0,behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'})}}/>)}</div></>
}

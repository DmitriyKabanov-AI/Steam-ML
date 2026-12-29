# Search page: server-side filters + try-chips with refresh

Apply only these changes to `frontend/src` (Search page), then rebuild the frontend
(`docker compose --profile frontend run --rm --build --no-deps frontend && docker compose restart api`).
Nothing else is touched. Backend endpoints already support the new params
(`scripts/api.py` + `utils/search.py` in this zip).

## 1. Pass the filters to the API (server-side filtering)

In the Search page effect that fetches results, build the URL with the current filters
and add them to the dependency array, so changing a filter re-queries the API:

```tsx
const params = new URLSearchParams();
if (dateRange) { params.set('from', dateRange.from); params.set('to', dateRange.to); }
if (genres.length) params.set('genres', genres.join(','));
if ((mode === 'search' || similar) && minSimilarity !== '') params.set('min_similarity', minSimilarity);
const url = similar
  ? `/similar/${similar.app_id}?k=50&${params}`
  : `/${mode}?q=${encodeURIComponent(text)}${mode === 'search' ? '&k=50' : ''}&${params}`;
```

 deps: `[q, mode, similar, version, dateRange, genres, minSimilarity]`
(keep the existing client-side `filtered` as an extra guard; the API now filters too).

`from`/`to` are the YearPicker range keys (`YYYY` | `YYYY-MM` | `YYYY-MM-DD`),
`genres` is a comma-separated any-of list, `min_similarity` is a percent string (`20` = 20%).

## 2. Try-chips with the refresh button (same pattern as Overview) + filter-based examples

Replace the static block
`{!similar && q.trim().length < 3 && !status && <section className="panel search-empty">…<div className="try">{['Open world survival game with crafting','Cozy farming RPG with fishing'].map(...)}</div>…}`
with:

```tsx
const [ex, setEx] = useState<{ queries: string[]; names: string[] }>({
  queries: ['Open world survival game with crafting', 'Cozy farming RPG with fishing'],
  names: [],
});
const [spin, setSpin] = useState(0);
useEffect(() => {
  const c = new AbortController();
  const p = new URLSearchParams();
  if (dateRange) { p.set('from', dateRange.from); p.set('to', dateRange.to); }
  if (genres.length) p.set('genres', genres.join(','));
  p.set('seed', String(spin));
  api(`/dashboard/search-examples?${p}`, undefined, c.signal)
    .then((r) => { if (!c.signal.aborted && (r.queries?.length || r.names?.length)) setEx(r); })
    .catch(() => {});
  return () => c.abort();
}, [dateRange, genres, spin]);
```

and the chips block (Overview-style, with `try-refresh`):

```tsx
<div className="try">
  <div className="try-head">
    <span>Попробуйте запрос</span>
    <button type="button" className="try-refresh" onClick={() => setSpin((s) => s + 1)}
      aria-label="Показать другие варианты" title="Другие варианты">
      <span key={spin} className={spin ? 'spin-once' : ''}><Icon name="refresh" size={14} /></span>
    </button>
  </div>
  <div className="try-chips" key={spin}>
    {[...ex.queries.map((q) => [q, 'search']), ...ex.names.map((q) => [q, 'lookup'])].map(([q, m]) => (
      <Link key={q} to={`/search?${new URLSearchParams({ q, mode: m })}`} className="chip">{q}</Link>
    ))}
  </div>
</div>
```

`GET /dashboard/search-examples?from=&to=&genres=&seed=&n=` returns
`{queries: string[], names: string[], games: [...]}` computed from the currently
filtered catalog (top genres in range -> query templates; seeded sample of game names).
Each refresh click bumps `seed`, so the chips change — exactly like the Overview page.

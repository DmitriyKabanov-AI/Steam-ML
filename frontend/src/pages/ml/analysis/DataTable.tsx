import { useMemo, useState } from 'react';
import { Icon } from '../../../components/ui';
import { fmt } from '../format';

export type Cell = string | number | null | undefined;
export type Row = Record<string, Cell>;
export const display = (v: Cell) =>
  typeof v === 'number' ? fmt(v, Number.isInteger(v) ? 0 : 4) : (v ?? '—');

export function downloadCSV(title: string, rows: unknown[][]) {
  function quote(v: unknown) {
    const s = String(v ?? '');
    const safe = typeof v === 'string' && /^[\s]*[=+@-]/.test(s) ? "'" + s : s;
    return '"' + safe.replaceAll('"', '""') + '"';
  }
  const lines = rows.map((row) => row.map(quote).join(';')).join('\r\n');
  const href = URL.createObjectURL(new Blob(['\uFEFF', lines], { type: 'text/csv;charset=utf-8' }));
  const a = document.createElement('a');
  a.href = href;
  a.download = title.replace(/[^\p{L}\p{N}-]+/gu, '-') + '.csv';
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(href), 1500);
}

export default function DataTable({ title, rows, note }: { title: string; rows: Row[]; note?: string }) {
  const [query, filter] = useState(''),
    [page, go] = useState(0),
    [limit, resize] = useState(10);
  const [sort, setSort] = useState({ key: '', direction: 1 });
  const [saved, setSaved] = useState(false);
  const columns = Array.from(new Set(rows.flatMap((r) => Object.keys(r))));
  const found = useMemo(() => {
    const key = query.trim().toLocaleLowerCase('ru');
    const data = rows.filter((row) =>
      Object.values(row).some((v) => display(v).toLocaleLowerCase('ru').includes(key)),
    );
    if (sort.key)
      data.sort((a, b) => {
        const x = a[sort.key],
          y = b[sort.key];
        if (x == null || y == null) return x == null ? (y == null ? 0 : 1) : -1;
        return (
          sort.direction *
          (typeof x === 'number' && typeof y === 'number'
            ? x - y
            : String(x).localeCompare(String(y), 'ru', { numeric: true }))
        );
      });
    return data;
  }, [rows, query, sort]);
  const pages = Math.max(1, Math.ceil(found.length / limit)),
    current = Math.min(page, pages - 1);
  function save() {
    downloadCSV(title, [columns, ...found.map((row) => columns.map((c) => row[c]))]);
    setSaved(true);
    window.setTimeout(() => setSaved(false), 2000);
  }
  return (
    <section className="ml-panel lab-data" aria-label={title}>
      <div className="ml-row">
        <div className="ml-block-head">
          <h2>{title}</h2>
          {note && <p>{note}</p>}
        </div>
        <div className="lab-tools">
          <input
            type="search"
            aria-label={'Фильтр · ' + title}
            placeholder="Фильтр по таблице"
            value={query}
            onChange={(e) => {
              filter(e.target.value);
              go(0);
            }}
          />
          <button type="button" className="ghost sm" onClick={save} disabled={!found.length}>
            <Icon name="download" size={15} />
            CSV
          </button>
        </div>
      </div>
      {saved && (
        <span role="status" className="lab-toast">
          CSV подготовлен
        </span>
      )}
      {found.length ? (
        <div className="ml-scroll" role="region" aria-label={title} tabIndex={0}>
          <table className="ml-table plain">
            <thead>
              <tr>
                {columns.map((c) => (
                  <th
                    key={c}
                    scope="col"
                    aria-sort={sort.key !== c ? 'none' : sort.direction === 1 ? 'ascending' : 'descending'}
                  >
                    <button
                      type="button"
                      className="ml-sort"
                      onClick={() => {
                        setSort({ key: c, direction: sort.key === c ? -sort.direction : 1 });
                        go(0);
                      }}
                    >
                      {c}
                      {sort.key === c ? (sort.direction === 1 ? ' ↑' : ' ↓') : null}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {found.slice(current * limit, (current + 1) * limit).map((r, i) => (
                <tr key={i}>
                  {columns.map((c) => (
                    <td key={c} title={String(r[c] ?? '')}>
                      {display(r[c])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p role="status">{query ? 'Совпадений нет' : 'В этом расчёте нет строк'}</p>
      )}
      <div className="lab-tools lab-pager">
        <span>
          {found.length ? current * limit + 1 : 0}–{Math.min(found.length, (current + 1) * limit)} из{' '}
          {found.length}
        </span>
        <select
          aria-label={'На странице · ' + title}
          value={limit}
          onChange={(e) => {
            resize(Number(e.target.value));
            go(0);
          }}
        >
          {[10, 25, 50].map((n) => (
            <option key={n}>{n}</option>
          ))}
        </select>
        <button type="button" className="ghost sm" disabled={!current} onClick={() => go(current - 1)}>
          Назад
        </button>
        <button
          type="button"
          className="ghost sm"
          disabled={current >= pages - 1}
          onClick={() => go(current + 1)}
        >
          Далее
        </button>
      </div>
    </section>
  );
}

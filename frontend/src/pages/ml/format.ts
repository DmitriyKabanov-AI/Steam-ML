const NBSP = '\u00a0';
const MINUS = '\u2212';

export const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

const tidy = (s: string) => s.replace(/[\u202f\u2009]/g, NBSP).replace(/^-/, MINUS);

/** Russian locale: decimal comma, non-breaking thousands, fixed precision. Missing values become a dash. */
export function fmt(v: unknown, digits = 4): string {
  if (!isNum(v)) return '\u2014';
  return tidy(v.toLocaleString('ru-RU', { minimumFractionDigits: digits, maximumFractionDigits: digits }));
}

export const fmtInt = (v: unknown) => fmt(v, 0);

export const fmtPct = (v: unknown, digits = 1) => (isNum(v) ? `${fmt(v * 100, digits)}%` : '\u2014');

export function fmtSigned(v: number, digits = 4): string {
  const body = fmt(Math.abs(v), digits);
  if (Math.abs(v) < Math.pow(10, -digits) / 2) return body;
  return (v > 0 ? '+' : MINUS) + body;
}

/** "в 7,8 раза" / "в 8 раз": the noun agrees with the number. */
export function timesPhrase(r: number): string {
  const rounded = Math.round(r * 10) / 10;
  if (!Number.isInteger(rounded)) return `в ${fmt(rounded, 1)} раза`;
  const n = Math.abs(rounded);
  const last = n % 10, tens = n % 100;
  const word = tens >= 11 && tens <= 14 ? 'раз' : last >= 2 && last <= 4 ? 'раза' : 'раз';
  return `в ${fmt(n, 0)} ${word}`;
}

export const nbsp = (s: string) => s.replace(/ /g, NBSP);

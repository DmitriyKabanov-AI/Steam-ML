import { useEffect, useState } from 'react';

/** Design tokens as concrete colours: canvas charts cannot read CSS variables. */
export type ChartTokens = {
  dark: boolean;
  s1: string; s2: string; s3: string; s4: string;
  ink: string; muted: string; line: string; surface: string; accent: string; up: string; down: string;
};

export function readTokens(): ChartTokens {
  const root = document.documentElement;
  const cs = getComputedStyle(root);
  const g = (name: string, fallback: string) => cs.getPropertyValue(name).trim() || fallback;
  return {
    dark: root.dataset.theme === 'dark',
    s1: g('--series-1', '#e0531f'), s2: g('--series-2', '#3550c4'), s3: g('--series-3', '#7a4cc4'), s4: g('--series-4', '#b26f12'),
    ink: g('--ink', '#16181d'), muted: g('--muted', '#5a5f6b'), line: g('--line', '#e4e0d7'), surface: g('--surface', '#ffffff'),
    accent: g('--accent', '#c8410f'), up: g('--up', '#12795b'), down: g('--down', '#c0313f'),
  };
}

export function useChartTokens(): ChartTokens {
  const [tokens, setTokens] = useState(readTokens);
  useEffect(() => {
    const observer = new MutationObserver(() => setTokens(readTokens()));
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => observer.disconnect();
  }, []);
  return tokens;
}

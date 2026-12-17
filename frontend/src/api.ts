export type Game = { app_id: number; name?: string; genres?: string; release_date?: string; similarity?: number };
export type Factor = { feature: string; shap: number };
export type Prediction = { hit_probability: number; rating: number; genres?: string[]; hit_factors?: Factor[]; rating_factors?: Factor[] };
export type Metrics = { metrics?: Record<string, Record<string, unknown>> };

export async function api<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const res = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal } : { signal });
  const data = await res.json().catch(() => null);
  if (!res.ok || data === null) throw new Error(typeof data?.detail === 'string' ? data.detail : `Ошибка сервера (HTTP ${res.status})`);
  return data as T;
}

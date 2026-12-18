import { isNum } from './format';
import { AUXILIARY_KEYS, metricInfo } from './metricsDictionary';
import type { Metrics, ModelDef, Rec, TaskDef, TaskStatus, Tone } from './types';

export { isNum };

const EPS = 1e-12;

export const asRec = (v: unknown): Rec => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Rec) : {});

export const metricValue = (m: Metrics, id: string, key: string): number | undefined => {
  const v = asRec(m[id])[key];
  return isNum(v) ? v : undefined;
};

/** A model has a report when at least one quality metric is a real number; run time alone does not count. */
export const hasReport = (m: Metrics, task: TaskDef, id: string): boolean =>
  task.keys.some(k => !AUXILIARY_KEYS.includes(k) && metricValue(m, id, k) !== undefined);

const sameValue = (a: number, b: number) => Math.abs(a - b) < EPS;

/** Negative when `a` is better. Missing values always go last. */
export function compareValues(a: number | undefined, b: number | undefined, lower: boolean): number {
  if (a === undefined) return b === undefined ? 0 : 1;
  if (b === undefined) return -1;
  if (sameValue(a, b)) return 0;
  return lower ? a - b : b - a;
}

export function compareModels(m: Metrics, keys: string[], a: ModelDef, b: ModelDef): number {
  for (const k of keys) {
    const c = compareValues(metricValue(m, a.id, k), metricValue(m, b.id, k), metricInfo(k).lower);
    if (c !== 0) return c;
  }
  return 0;
}

/** Registry models plus any published model that uses the task prefix, e.g. hit_logreg_v2. */
export function discoverModels(task: TaskDef, m: Metrics): ModelDef[] {
  const known = new Set(task.models.map(r => r.id));
  const extra = Object.keys(m)
    .filter(id => id.startsWith(task.id + '_') && !known.has(id) && hasReport(m, task, id))
    .map<ModelDef>(id => ({ id, name: id.slice(task.id.length + 1).replace(/_/g, ' '), family: 'Другие', description: 'Опубликованный эксперимент' }));
  return [...task.models, ...extra];
}

export const rankModels = (task: TaskDef, m: Metrics, models: ModelDef[]): ModelDef[] =>
  models
    .filter(r => metricValue(m, r.id, task.primary) !== undefined)
    .sort((a, b) => compareModels(m, [task.primary, ...task.tiebreak], a, b));

export function bestPerMetric(m: Metrics, models: ModelDef[], keys: string[]): Record<string, number | undefined> {
  const out: Record<string, number | undefined> = {};
  for (const k of keys) {
    const lower = metricInfo(k).lower;
    const vals = models.map(r => metricValue(m, r.id, k)).filter(isNum);
    out[k] = vals.length ? vals.reduce((a, b) => (compareValues(a, b, lower) <= 0 ? a : b)) : undefined;
  }
  return out;
}

export function deltaTone(delta: number, lower: boolean): Tone {
  if (Math.abs(delta) < 5e-7) return 'flat';
  return (lower ? delta < 0 : delta > 0) ? 'good' : 'bad';
}

export function taskStatus(task: TaskDef, m: Metrics): TaskStatus {
  if (discoverModels(task, m).some(r => hasReport(m, task, r.id))) return 'published';
  return task.research ? 'research' : 'none';
}

/** Metrics with at least one published value, in the order the task declares them. */
export const keysInUse = (task: TaskDef, m: Metrics, models: ModelDef[]): string[] =>
  task.keys.filter(k => k === task.primary || models.some(r => metricValue(m, r.id, k) !== undefined));

/** Optional hit/rating split; a model-level split wins over the shared one. */
export function splitFor(task: TaskDef, m: Metrics, modelId?: string): { split: Rec; shared: boolean } {
  const own = modelId ? asRec(asRec(m[modelId]).splits) : {};
  if (Object.keys(own).length) return { split: own, shared: false };
  return { split: task.id === 'hit' || task.id === 'rating' ? asRec(m.splits) : {}, shared: true };
}

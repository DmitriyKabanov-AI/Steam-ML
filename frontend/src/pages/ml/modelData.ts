import { isNum } from './format';
import { asRec, discoverModels, hasReport } from './logic';
import { metricInfo } from './metricsDictionary';
import type { Metrics, Rec, TaskDef } from './types';

/** Only the current, API-validated snapshot may be combined with the published metrics file. */
export type DataSnapshot = {
  run_id: string; source: 'project' | 'synthetic'; finished_at: string;
  models: Metrics; splits: Rec; config: Rec; dq: Rec; research: Rec;
};

export type ModelDataContext = { embedding_dimensions?: number | null; tfidf_dimensions?: number | null; tfidf_limit?: number | null };

export function dataMetrics(published: Metrics, snapshot?: DataSnapshot, historical = false): Metrics {
  if (!snapshot) return historical ? {} : published;
  const base: Metrics = snapshot.source === 'project' && !historical ? published : {};
  const models: Metrics = {};
  // The snapshot is authoritative for evaluated models; never mix a stale threshold/metric.
  for (const [id, row] of Object.entries(snapshot.models)) {
    const old = asRec(base[id]);
    models[id] = { ...row };
    for (const key of ['train_seconds', 'splits', 'data_features']) {
      if (row[key] == null && old[key] != null) models[id][key] = old[key];
    }
  }
  return { ...models, splits: { ...asRec(base.splits), ...snapshot.splits },
    ...(base.spark ? { spark: base.spark } : {}) };
}

export function confusion(row: Rec) {
  const cm = row.confusion_matrix;
  if (!Array.isArray(cm) || cm.length !== 2 || !cm.every(r => Array.isArray(r) && r.length === 2)) return;
  const [tn, fp, fn, tp] = cm.flat();
  if (![tn, fp, fn, tp].every(v => isNum(v) && v >= 0)) return;
  const total = tn + fp + fn + tp;
  return total > 0 ? { tn, fp, fn, tp, total } : undefined;
}

const divided = (a: number, b: number) => b > 0 ? a / b : undefined;
const beta = (tp: number, fp: number, fn: number, b: number) => divided((1 + b*b)*tp, (1+b*b)*tp + b*b*fn + fp);

export function enrichMetrics(metrics: Metrics): Metrics {
  const result = { ...metrics };
  Object.entries(metrics).forEach(([id, raw]) => {
    const row = { ...raw };
    const cm = id.startsWith('hit_') ? confusion(row) : undefined;
    if (cm) {
      const { tn, fp, fn, tp, total } = cm;
      const tpr = divided(tp, tp + fn), tnr = divided(tn, tn + fp);
      const baseline = divided(tp + fn, total);
      const brierBase = baseline === undefined ? undefined : baseline * (1 - baseline);
      const computed: Rec = {
        tp, tn, fp, fn, test_n: total, npv: divided(tn, tn + fn),
        f05: beta(tp, fp, fn, .5), f2: beta(tp, fp, fn, 2),
        f05_neg: beta(tn, fn, fp, .5), f2_neg: beta(tn, fn, fp, 2),
        fpr: divided(fp, fp + tn), fnr: divided(fn, fn + tp),
        balanced_accuracy: tpr === undefined || tnr === undefined ? undefined : (tpr + tnr) / 2,
        // Reference for BSS: a constant probability equal to test prevalence.
        bss: isNum(row.brier) && brierBase && brierBase > 0 ? 1 - row.brier / brierBase : undefined,
        cost_per_1000: isNum(row.cost) ? row.cost * 1000 / total : undefined,
      };
      for (const [key, val] of Object.entries(computed)) if (row[key] == null && isNum(val)) row[key] = val;
    }
    const time = trainingTime(id, metrics);
    if (!isNum(row.train_seconds) && time) row.train_seconds = time.seconds;
    result[id] = row;
  });
  return result;
}

const STAGE_IDS: Record<string, string[]> = {
  hit_uncalibrated: ['hit_fit'], hit_calibrated: ['hit_fit', 'hit_calibrate'],
  rating_model: ['rating_fit'], genre_tfidf: ['genre_tfidf_model'],
  genre_svm: ['genre_svm'], genre_embeddings: ['genre_embedding_model'],
};
const stages = (metrics: Metrics): Rec[] => Array.isArray(metrics.spark?.stages) ? metrics.spark.stages.map(asRec) : [];
const stageRow = (metrics: Metrics, id: string) => {
  const found = stages(metrics).filter(r => r.id === id);
  return found.length === 1 ? found[0] : undefined;
};

export function trainingTime(id: string, metrics: Metrics): { seconds: number; hint: string } | undefined {
  const value = asRec(metrics[id]).train_seconds;
  if (isNum(value) && value >= 0) return { seconds: value, hint: 'Время из отчёта модели' };
  const ids = STAGE_IDS[id];
  if (!ids) return;
  const times = ids.map(i => stageRow(metrics, i)?.seconds);
  if (!times.every((n): n is number => isNum(n) && n >= 0)) return;
  return { seconds: times.reduce((a,b) => a+b, 0), hint: id === 'hit_calibrated' ? 'CatBoost + этап калибровки' : 'Время этапа ML из телеметрии; может включать подготовку' };
}

const EXTRA: Record<string, { name: string; lower?: boolean; digits?: number; hint?: string }> = {
  cost_per_1000: { name: 'Cost / 1000', lower: true, digits: 2, hint: 'Опубликованная цена ошибок на 1000 тестовых игр, в единицах заданных затрат.' },
  f2: { name: 'F2 (+)' }, f05: { name: 'F0.5 (+)' }, f05_neg: { name: 'F0.5 (−)' }, f2_neg: { name: 'F2 (−)' },
  npv: { name: 'NPV' }, fpr: { name: 'FPR', lower: true }, fnr: { name: 'FNR', lower: true },
  balanced_accuracy: { name: 'Balanced accuracy' }, bss: { name: 'BSS', hint: 'Относительно константной вероятности, равной доле хитов на test.' },
  threshold: { name: 'Порог', hint: 'Сохранённый порог модели; не показатель качества.' },
  test_n: { name: 'Игр на test', digits: 0 }, tp: { name: 'TP', digits: 0 }, tn: { name: 'TN', digits: 0 }, fp: { name: 'FP', digits: 0 }, fn: { name: 'FN', digits: 0 },
  bias: { name: 'Bias', hint: 'Средняя ошибка со знаком; ближе к нулю лучше.' },
  mape: { name: 'MAPE, %', lower: true },
  micro_precision: { name: 'Micro-Precision' }, micro_recall: { name: 'Micro-Recall' }, micro_f2: { name: 'Micro-F2' },
};
const EXTRA_KEYS: Record<string,string[]> = {
  hit: ['cost_per_1000','npv','bss','f05','f2','f05_neg','f2_neg','balanced_accuracy','fpr','fnr','threshold','test_n','tp','tn','fp','fn'],
  rating: ['bias','mape'],
  genre: ['micro_precision','micro_recall','micro_f2'],
};
export function dataMetric(key: string) {
  const e = EXTRA[key];
  return e ? { name: e.name, lower: e.lower ?? false, digits: e.digits ?? 4, hint: e.hint ?? '', neutral: ['threshold','test_n','tp','tn','fp','fn','bias'].includes(key) } :
    { ...metricInfo(key), neutral: false };
}

export function dataKeys(task: TaskDef, metrics: Metrics, models: {id:string}[]) {
  return [...new Set([task.primary, ...(task.id === 'hit' ? ['cost_per_1000'] : []), ...task.keys.filter(k=>k !== 'train_seconds'), ...(EXTRA_KEYS[task.id] ?? []), 'train_seconds'])]
    .filter(k => k === task.primary || models.some(m => isNum(asRec(metrics[m.id])[k])));
}

export function reportedModels(task: TaskDef, metrics: Metrics) {
  return discoverModels(task, metrics).filter(m => hasReport(metrics, task, m.id));
}

export function dataSplit(task: TaskDef, metrics: Metrics, id: string): Rec {
  const own = asRec(asRec(metrics[id]).splits);
  if (Object.keys(own).length) return own;
  if (task.id === 'hit') return asRec(metrics.splits);
  // Rating and genre use different cohorts: never substitute the hit split.
  const names = task.id === 'rating' ? ['rating_fit', 'rating_eval'] : task.id === 'genre' ? ['genre_tfidf_model','genre_eval'] : [];
  const [train, test] = names.map(k => stageRow(metrics,k)?.rows);
  return { train, test };
}

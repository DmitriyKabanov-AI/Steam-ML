import { fmt, fmtPct, fmtSigned, isNum, timesPhrase } from './format';
import { fmtMetric, metricInfo, metricName } from './metricsDictionary';
import { asRec, compareValues, deltaTone, metricValue, rankModels } from './logic';
import type { Gain, Metrics, ModelDef, TaskDef, TrustItem, Verdict } from './types';

const MINUS = '\u2212';

/** Improvement of `value` over `base` in the way the task prefers to express it. */
export function computeGain(task: TaskDef, key: string, base: number, value: number): Gain | undefined {
  const lower = metricInfo(key).lower;
  const tone = deltaTone(value - base, lower);
  if (task.gain === 'ratio' && base > 0) {
    const r = value / base;
    return { value: r, tone, display: `\u00d7${fmt(r, 1)}`, caption: 'к baseline' };
  }
  if (task.gain === 'relative' && base !== 0) {
    const rel = (value - base) / Math.abs(base);
    const sign = rel > 0 ? '+' : rel < 0 ? MINUS : '';
    return { value: rel, tone, display: `${sign}${fmt(Math.abs(rel) * 100, 1)}%`, caption: lower ? 'ошибки к baseline' : 'к baseline' };
  }
  const pts = (value - base) * 100;
  return { value: pts, tone, display: `${fmtSigned(pts, 1)}${'\u00a0'}п.п.`, caption: 'к baseline' };
}

function tieNote(task: TaskDef, m: Metrics, ranked: ModelDef[]): string | undefined {
  const [a, b] = ranked;
  if (!a || !b) return undefined;
  const pa = metricValue(m, a.id, task.primary), pb = metricValue(m, b.id, task.primary);
  if (pa === undefined || pb === undefined || compareValues(pa, pb, metricInfo(task.primary).lower) !== 0) return undefined;
  const key = task.tiebreak.find(k => compareValues(metricValue(m, a.id, k), metricValue(m, b.id, k), metricInfo(k).lower) !== 0);
  return key
    ? `${metricName(task.primary)} у «${a.name}» и «${b.name}» совпадает, поэтому победитель выбран по ${metricName(key)}.`
    : `${metricName(task.primary)} у «${a.name}» и «${b.name}» совпадает.`;
}

/** Strengths and cautions that can be stated from the numbers alone. */
function trustItems(task: TaskDef, m: Metrics, best: ModelDef, baseline: ModelDef | undefined): TrustItem[] {
  const v = (k: string) => metricValue(m, best.id, k);
  const b = (k: string) => (baseline ? metricValue(m, baseline.id, k) : undefined);
  const out: TrustItem[] = [];
  if (task.id === 'hit') {
    const roc = v('roc_auc');
    if (roc !== undefined) out.push({ tone: 'good', text: `В ${fmtPct(roc, 1)} пар «хит и не хит» модель ставит хит выше (ROC-AUC ${fmt(roc, 3)}).` });
    const br = v('brier'), bb = b('brier');
    if (br !== undefined && bb !== undefined && bb > 0) {
      const rel = (bb - br) / bb;
      out.push(rel > 0
        ? { tone: 'good', text: `Вероятности точнее baseline: Brier ${fmt(br, 4)} против ${fmt(bb, 4)}, ошибка ниже на ${fmt(rel * 100, 1)}%.` }
        : { tone: 'warn', text: `Вероятности не точнее baseline: Brier ${fmt(br, 4)} против ${fmt(bb, 4)}.` });
    }
    const f1 = v('f1');
    if (f1 !== undefined) out.push({ tone: 'warn', text: `F1 при выбранном пороге — ${fmt(f1, 3)}${b('f1') !== undefined ? ` (у baseline ${fmt(b('f1'), 3)})` : ''}: жёсткое решение «хит или нет» остаётся неточным, опирайтесь на вероятность и место в списке.` });
    const prev = asRec(asRec(m.hit_distribution)).train_prevalence;
    if (isNum(prev)) out.push({ tone: 'info', text: `Хиты редки (${fmtPct(prev, 1)} в обучающей выборке), поэтому среди высоких оценок всегда много ложных срабатываний.` });
  } else if (task.id === 'rating') {
    const r2 = v('r2');
    if (r2 !== undefined) out.push(r2 > 0
      ? { tone: 'warn', text: `R² ${fmt(r2, 3)}: модель объясняет около ${fmtPct(r2, 0)} разброса рейтингов, остальное остаётся необъяснённым.` }
      : { tone: 'warn', text: `R² ${fmt(r2, 3)}: модель не лучше среднего значения.` });
    const rm = v('rmse'), rb = b('rmse');
    if (rm !== undefined && rb !== undefined) out.push({ tone: rm < rb ? 'good' : 'warn', text: `RMSE ${fmt(rm, 4)} против ${fmt(rb, 4)} у baseline${rm < rb ? ': крупные промахи тоже реже' : ''}.` });
    out.push({ tone: 'info', text: 'Рейтинг Вилсона — осторожная оценка, а не доля положительных отзывов.' });
  } else if (task.id === 'genre') {
    const mi = v('micro_f1'), ma = v('macro_f1');
    if (mi !== undefined && ma !== undefined && ma < mi) out.push({ tone: 'warn', text: `Macro-F1 ${fmt(ma, 3)} заметно ниже Micro-F1 ${fmt(mi, 3)}: редкие жанры угадываются хуже частых.` });
    const hl = v('hamming_loss');
    if (hl !== undefined) out.push({ tone: 'info', text: `Неверно угадано ${fmtPct(hl, 1)} жанровых меток (Hamming loss).` });
  }
  return out.slice(0, 3);
}

export function buildVerdict(task: TaskDef, m: Metrics, models: ModelDef[]): Verdict | undefined {
  const ranked = rankModels(task, m, models);
  const best = ranked[0];
  if (!best) return undefined;
  const key = task.primary;
  const name = metricName(key);
  const bestValue = metricValue(m, best.id, key)!;
  const baseline = models.find(r => r.baseline && metricValue(m, r.id, key) !== undefined);
  const baselineValue = baseline ? metricValue(m, baseline.id, key) : undefined;
  const challenger = ranked.find(r => !r.baseline);
  const challengerValue = challenger ? metricValue(m, challenger.id, key) : undefined;
  const gain = baselineValue !== undefined && challengerValue !== undefined ? computeGain(task, key, baselineValue, challengerValue) : undefined;
  const trust = trustItems(task, m, best, baseline);

  let headline = `Лучший результат по ${name} — у модели «${best.name}»: ${fmtMetric(key, bestValue)}.`;
  let support: string | undefined;

  if (!baseline) {
    support = 'Отчёта baseline нет, поэтому сравнение с точкой отсчёта не показано.';
  } else if (baseline.id === best.id) {
    headline = `Базовая модель «${baseline.name}» остаётся лучшей по ${name}: усложнение не дало выигрыша по основной метрике.`;
    const wins = ranked
      .filter(r => !r.baseline)
      .flatMap(r => task.keys
        .filter(k => metricValue(m, r.id, k) !== undefined && metricValue(m, baseline.id, k) !== undefined && k !== key && k !== 'train_seconds')
        .filter(k => compareValues(metricValue(m, r.id, k), metricValue(m, baseline.id, k), metricInfo(k).lower) < 0)
        .map(k => ({ r, k })));
    if (wins.length) {
      const w = wins[0];
      support = `«${w.r.name}» лучше по ${metricName(w.k)}: ${fmtMetric(w.k, metricValue(m, w.r.id, w.k))} против ${fmtMetric(w.k, metricValue(m, baseline.id, w.k))}.${w.k === 'macro_f1' ? ' Это значит, что на редких жанрах она справляется лучше.' : ''}`;
    }
  } else if (gain) {
    const lower = metricInfo(key).lower;
    const better = gain.tone === 'good';
    if (task.id === 'hit' && task.gain === 'ratio' && better) {
      headline = `Модель находит хиты ${timesPhrase(gain.value)} лучше случайного угадывания.`;
    } else if (task.id === 'rating' && better) {
      headline = `Модель ошибается в рейтинге в среднем на ${fmt(bestValue, 3)} по шкале от 0 до 1, на ${fmt(Math.abs(gain.value) * 100, 1)}% меньше, чем baseline.`;
    } else if (better) {
      headline = `«${best.name}» лучше baseline по ${name} на ${gain.display}.`;
    } else {
      headline = `По ${name} модель не лучше baseline.`;
    }
    support = `${name} ${fmtMetric(key, bestValue)} против ${fmtMetric(key, baselineValue)} у baseline${metricInfo(key).unit01 && !lower ? '; идеальное значение — 1' : ''}.`;
  }
  return { best, bestValue, baseline, baselineValue, challenger, challengerValue, gain, headline, support, tieNote: tieNote(task, m, ranked), trust };
}


import { fmt } from './format';

export type MetricInfo = {
  name: string;
  /** Plain-language explanation shown in tooltips and in empty states. */
  hint: string;
  /** True when a smaller value is better. */
  lower: boolean;
  digits: number;
  /** Values live on the 0..1 scale, so a comparison bar can show distance to the ideal. */
  unit01?: boolean;
};

const m = (name: string, hint: string, o: Partial<Pick<MetricInfo, 'lower' | 'digits' | 'unit01'>> = {}): MetricInfo =>
  ({ name, hint, lower: false, digits: 4, ...o });

export const METRICS: Record<string, MetricInfo> = {
  smape: m('sMAPE, %', 'Симметричная процентная ошибка рейтинга', { lower: true }),
  wape: m('WAPE, %', 'Сумма абсолютных ошибок относительно суммы фактических рейтингов', { lower: true }),
  ece: m('ECE', 'Среднее отклонение вероятностей от частот по группам', { lower: true, unit01: true }),
  log_loss: m('Log Loss', 'Логарифмическая потеря для вероятностей хита', { lower: true }),
  map_at_k: m('MAP@K', 'Средняя точность по позициям с релевантными играми в первых K результатах', { unit01: true }),
  pr_auc: m('PR-AUC', 'Насколько высоко модель ставит настоящие хиты среди остальных игр. При редких хитах это главная метрика ранжирования. Случайное угадывание даёт значение, равное доле хитов в выборке; идеал — 1.', { unit01: true }),
  roc_auc: m('ROC-AUC', 'Вероятность того, что случайный хит получит оценку выше, чем случайная игра без хита. 0,5 — случайное угадывание, 1 — идеал. При редких хитах выглядит оптимистичнее, чем есть.', { unit01: true }),
  f1: m('F1', 'Баланс точности и полноты при сохранённом пороге. 0 означает, что модель не нашла ни одного хита.', { unit01: true }),
  brier: m('Brier', 'Средний квадрат ошибки предсказанной вероятности. Чем меньше, тем ближе вероятности к реальной доле хитов.', { lower: true, unit01: true }),
  precision: m('Precision', 'Какая доля игр, названных хитами, действительно оказалась хитами.', { unit01: true }),
  recall: m('Recall', 'Какую долю настоящих хитов модель смогла найти.', { unit01: true }),
  specificity: m('Specificity', 'Какую долю игр без хита модель верно не отметила как хиты.', { unit01: true }),
  accuracy: m('Accuracy', 'Доля верных ответов. При редких хитах почти всегда высока и мало говорит о качестве.', { unit01: true }),
  mcc: m('MCC', 'Корреляция Мэтьюса между прогнозом и фактом, от −1 до 1. Устойчива к дисбалансу классов.'),
  mae: m('MAE', 'Средняя ошибка прогноза рейтинга по модулю, на шкале от 0 до 1.', { lower: true, unit01: true }),
  rmse: m('RMSE', 'Похожа на MAE, но сильнее наказывает крупные промахи.', { lower: true, unit01: true }),
  r2: m('R²', 'Какую долю разброса рейтингов объясняет модель. 0 — не лучше среднего значения, 1 — идеал; бывает отрицательной.'),
  micro_f1: m('Micro-F1', 'F1 по всем жанровым меткам сразу. Частые жанры влияют сильнее, поэтому метрика отражает общее качество.', { unit01: true }),
  macro_f1: m('Macro-F1', 'Средний F1 по жанрам, где каждый жанр весит одинаково. Показывает, как модель справляется с редкими жанрами.', { unit01: true }),
  hamming_loss: m('Hamming loss', 'Доля неверно угаданных жанровых меток среди всех возможных.', { lower: true, unit01: true }),
  subset_accuracy: m('Subset accuracy', 'Доля игр, у которых весь набор жанров угадан без единой ошибки.', { unit01: true }),
  precision_at_k: m('Precision@K', 'Какая доля из первых K найденных игр действительно релевантна запросу.', { unit01: true }),
  recall_at_k: m('Recall@K', 'Какую долю всех релевантных игр удалось показать среди первых K результатов.', { unit01: true }),
  ndcg_at_k: m('nDCG@K', 'Качество порядка выдачи: релевантные игры должны стоять как можно выше.', { unit01: true }),
  mrr: m('MRR', 'Насколько высоко в среднем стоит первый релевантный результат: 1 — всегда первым.', { unit01: true }),
  silhouette: m('Silhouette', 'Насколько чётко кластеры отделены друг от друга, от −1 до 1. Чем больше, тем лучше.'),
  davies_bouldin: m('Davies–Bouldin', 'Отношение разброса внутри кластеров к расстоянию между ними. Чем меньше, тем лучше.', { lower: true }),
  calinski_harabasz: m('Calinski–Harabasz', 'Отношение разброса между кластерами к разбросу внутри них. Чем больше, тем лучше.'),
  train_seconds: m('Обучение, с', 'Измеренное время обучения модели.', { lower: true, digits: 1 }),
};

export const metricInfo = (key: string): MetricInfo => METRICS[key] ?? { name: key, hint: '', lower: false, digits: 4 };

export const metricName = (key: string) => metricInfo(key).name;
export const directionArrow = (key: string) => (metricInfo(key).lower ? '\u2193' : '\u2191');
export const directionText = (key: string) => (metricInfo(key).lower ? 'меньше — лучше' : 'больше — лучше');
export const fmtMetric = (key: string, v: unknown) => fmt(v, metricInfo(key).digits);

/** Keys that describe the run rather than the quality of a model. */
export const AUXILIARY_KEYS = ['train_seconds'];

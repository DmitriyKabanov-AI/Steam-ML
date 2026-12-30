import type { ModelDef, TabId, TaskDef, TaskId } from './types';

const model = (id: string, name: string, family: string, description: string, baseline = false): ModelDef =>
  ({ id, name, family, description, ...(baseline ? { baseline: true } : {}) });

export const TASKS: TaskDef[] = [
  {
    id: 'hit',
    name: 'Успешность релиза',
    subtitle: 'Бинарная классификация',
    icon: 'target',
    primary: 'pr_auc',
    tiebreak: ['brier', 'roc_auc'],
    keys: ['pr_auc', 'roc_auc', 'f1', 'brier', 'precision', 'recall', 'specificity', 'mcc', 'accuracy', 'ece', 'log_loss', 'train_seconds'],
    gain: 'ratio',
    purpose: 'Оценивает вероятность достижения заданных порогов по числу отзывов и доле положительных оценок после релиза.',
    method: 'Хиты редки, поэтому главная метрика — PR-AUC: она показывает, сколько настоящих хитов модель ставит выше остальных. Все модели сравниваются на одном хронологическом test.',
    upcoming: ['pr_auc', 'roc_auc', 'f1', 'brier'],
    models: [
      model('hit_baseline', 'Baseline', 'Baseline', 'Константный прогноз: у всех игр одинаковая вероятность хита', true),
      model('hit_logreg', 'Logistic Regression', 'Линейные', 'Линейный классификатор'),
      model('hit_random_forest', 'Random Forest', 'Деревья', 'Ансамбль деревьев'),
      model('hit_uncalibrated', 'CatBoost', 'Бустинг', 'Градиентный бустинг без калибровки вероятностей'),
      model('hit_calibrated', 'CatBoost · calibrated', 'Бустинг', 'Градиентный бустинг с калибровкой вероятностей'),
      model('hit_xgboost', 'XGBoost', 'Бустинг', 'Планируемый эксперимент'),
      model('hit_lightgbm', 'LightGBM', 'Бустинг', 'Планируемый эксперимент'),
    ],
    reading: [
      { term: 'Калибровка и Brier', text: 'Brier измеряет честность вероятностей: чем он меньше, тем ближе прогноз «30%» к реальной доле хитов среди таких игр. Калибровка выравнивает вероятности, но почти не меняет порядок игр, поэтому PR-AUC до и после неё совпадает или почти совпадает.' },
      { term: 'PR-AUC важнее ROC-AUC при дисбалансе', text: 'Игр без хита подавляющее большинство. ROC-AUC может быть высоким, даже если среди лучших по оценке много обычных игр. PR-AUC считает именно долю хитов в верхней части списка, а у случайного угадывания равен доле хитов.' },
      { term: 'Порог выбирается вне test', text: 'F1, precision и recall зависят от порога. Его подбирают на отдельной выборке (калибровка или валидация), а test используется один раз для итоговой оценки, чтобы не подгонять модель под него.' },
      { term: 'SHAP не означает причинность', text: 'SHAP показывает, какие признаки сильнее сдвигают оценку модели. Это не доказательство того, что изменение признака изменит судьбу игры.' },
      { term: 'Это не прогноз продаж', text: 'Оценка относится к раннему успеху по отзывам на исторических данных. Выручка, продажи и онлайн не прогнозируются.' },
      { term: 'Подсветка не доказывает превосходство', text: 'Лучшее значение в столбце — просто максимум или минимум. Доверительных интервалов в отчёте нет, поэтому малые разницы могут быть шумом.' },
    ],
  },
  {
    id: 'rating',
    name: 'Рейтинг игры',
    subtitle: 'Регрессия · рейтинг Вилсона',
    icon: 'line',
    primary: 'mae',
    tiebreak: ['rmse', 'r2'],
    keys: ['mae', 'rmse', 'r2', 'smape', 'wape', 'train_seconds'],
    gain: 'relative',
    purpose: 'Предсказывает осторожную оценку рейтинга игры по шкале от 0 до 1 (нижняя граница интервала Вилсона).',
    method: 'Цель — нижняя граница интервала Вилсона, а не доля положительных отзывов. Ошибки MAE и RMSE меньше — лучше, R² больше — лучше.',
    upcoming: ['mae', 'rmse', 'r2'],
    models: [
      model('rating_baseline', 'Baseline', 'Baseline', 'Среднее по жанрам из обучающей выборки', true),
      model('rating_ridge', 'Ridge', 'Линейные', 'Регуляризованная линейная регрессия'),
      model('rating_random_forest', 'Random Forest', 'Деревья', 'Ансамбль деревьев'),
      model('rating_model', 'CatBoost', 'Бустинг', 'Градиентный бустинг для рейтинга'),
      model('rating_xgboost', 'XGBoost', 'Бустинг', 'Планируемый эксперимент'),
      model('rating_lightgbm', 'LightGBM', 'Бустинг', 'Планируемый эксперимент'),
    ],
    reading: [
      { term: 'Что такое рейтинг Вилсона', text: 'Это нижняя граница доверительного интервала доли положительных отзывов. У игр с малым числом отзывов она ниже, чем простая доля, поэтому оценка осторожна.' },
      { term: 'Как читать MAE, RMSE и R²', text: 'MAE — типичная ошибка в долях рейтинга. RMSE сильнее наказывает крупные промахи. R² показывает, какую часть разброса рейтингов объясняет модель; значение около нуля означает «не лучше среднего».' },
      { term: 'Что такое baseline', text: 'Baseline усредняет исторический рейтинг жанров игры. Если модель не заметно лучше него, признаки почти ничего не добавляют.' },
      { term: 'SHAP не означает причинность', text: 'Признаки с большим вкладом в оценку — это то, на что опирается модель, а не рычаги, которыми можно управлять.' },
      { term: 'Оценка не гарантирует результат', text: 'Прогноз рейтинга — исторический ориентир. Он не предсказывает продажи и не заменяет реакцию игроков.' },
    ],
  },
  {
    id: 'genre',
    name: 'Жанры по описанию',
    subtitle: 'Многометочная NLP',
    icon: 'tags',
    primary: 'micro_f1',
    tiebreak: ['macro_f1'],
    keys: ['micro_f1', 'macro_f1', 'hamming_loss', 'subset_accuracy', 'train_seconds'],
    gain: 'points',
    purpose: 'Определяет жанры игры по тексту описания. Одна игра может относиться к нескольким жанрам.',
    method: 'Micro-F1 отражает общее качество по всем меткам, Macro-F1 даёт равный вес каждому жанру. Сравниваются результаты одного опубликованного отчёта; baseline — TF-IDF.',
    upcoming: ['micro_f1', 'macro_f1', 'hamming_loss'],
    models: [
      model('genre_tfidf', 'TF-IDF · OvR', 'Линейные', 'Текстовый baseline: частоты слов и по одному классификатору на жанр', true),
      model('genre_embeddings', 'Sentence Transformers', 'Эмбеддинги', 'Классификация по смысловому вектору описания'),
      model('genre_svm', 'TF-IDF · Linear SVM', 'Линейные', 'Линейная машина опорных векторов для каждого жанра'),
      model('genre_lsa', 'LSA · Logistic Regression', 'Линейные', 'Классификация по скрытым темам текста'),
      model('genre_finetuned', 'Fine-tuned Transformer', 'Эмбеддинги', 'Планируемый эксперимент'),
    ],
    reading: [
      { term: 'Micro-F1 и Macro-F1', text: 'Micro-F1 суммирует все решения по меткам, поэтому его определяют частые жанры. Macro-F1 усредняет F1 по жанрам, и редкий жанр весит столько же, сколько частый. Macro обычно ниже Micro: редкие жанры угадываются хуже.' },
      { term: 'Hamming loss', text: 'Доля неверно угаданных меток среди всех пар «игра — жанр». Малые значения получаются и потому, что большинство жанров у игры отсутствует, поэтому смотрите на неё вместе с F1.' },
      { term: 'Редкие жанры шумят', text: 'F1 жанра с малым числом игр в test сильно колеблется. Отдельный столбец — ориентир, а не точная величина.' },
      { term: 'Только описание', text: 'Модель видит текст описания, а не механики игры. Неполные или маркетинговые описания снижают качество.' },
    ],
  },
  {
    id: 'retrieval',
    name: 'Семантический поиск',
    subtitle: 'Ранжирование · NLP',
    icon: 'search',
    primary: 'ndcg_at_k',
    tiebreak: ['recall_at_k'],
    keys: ['ndcg_at_k', 'precision_at_k', 'recall_at_k', 'map_at_k', 'mrr'],
    gain: 'relative',
    purpose: 'Подбирает похожие игры по смыслу запроса и описания.',
    method: 'Качество поиска измеряют на размеченной выборке запросов и релевантных игр при одинаковом K. Работающий индекс сам по себе не означает, что качество поиска измерено.',
    upcoming: ['ndcg_at_k', 'recall_at_k', 'precision_at_k', 'mrr'],
    models: [
      model('retrieval_tfidf', 'TF-IDF · cosine', 'Baseline', 'Лексическое сходство по словам', true),
      model('retrieval_embeddings', 'Sentence Transformers', 'Эмбеддинги', 'Поиск по плотным векторам описаний'),
      model('retrieval_lsa', 'LSA · cosine', 'Линейные', 'Сходство по скрытым темам описания'),
      model('retrieval_hybrid', 'Гибридный поиск', 'Гибридные', 'Среднее косинусных сходств TF-IDF и плотных векторов'),
      model('retrieval_reranker', 'Cross-encoder', 'Эмбеддинги', 'Планируемое переранжирование'),
    ],
    reading: [
      { term: 'Одинаковое K', text: 'Метрики вида @K сравнимы только при одном и том же K, то есть при одном размере выдачи.' },
      { term: 'Нужна разметка', text: 'Без размеченных пар «запрос — релевантная игра» качество поиска посчитать нельзя; субъективное впечатление метрикой не считается.' },
    ],
  },
  {
    id: 'clustering',
    name: 'Сегменты игр',
    subtitle: 'Кластеризация · research',
    icon: 'cluster',
    research: true,
    primary: 'silhouette',
    tiebreak: ['calinski_harabasz'],
    keys: ['silhouette', 'davies_bouldin', 'calinski_harabasz'],
    gain: 'points',
    purpose: 'Исследовательское направление: группирует игры в сегменты по векторам описаний.',
    method: 'Метрики кластеризации сравнимы только на одних и тех же играх и признаках, а долю шума нужно учитывать отдельно. Это исследование, а не часть прогноза.',
    upcoming: ['silhouette', 'davies_bouldin', 'calinski_harabasz'],
    models: [
      model('clustering_kmeans', 'K-Means', 'Кластеры', 'Группы по близости к центрам', true),
      model('clustering_gmm', 'Gaussian Mixture', 'Кластеры', 'Смесь гауссовых распределений с диагональной ковариацией'),
      model('clustering_hdbscan', 'HDBSCAN', 'Кластеры', 'Планируемый эксперимент'),
    ],
    reading: [],
  },
];

type TabDef = { id: TabId; name: string; icon: string };

export const SECTION_TABS: TabDef[] = [
  { id: 'market', name: 'Аналитика', icon: 'market' },
  { id: 'data', name: 'Данные по моделям', icon: 'data' },
];

export const ANALYTICS_TABS: TabDef[] = [
  ...TASKS.map(t => ({ id: t.id, name: t.name, icon: t.icon })),
  { id: 'market', name: 'Обзор рынка', icon: 'market' },
];

export const isTabId = (v: string | null): v is TabId => v === 'data' || ANALYTICS_TABS.some(t => t.id === v);
export const taskById = (id: string): TaskDef | undefined => TASKS.find(t => t.id === (id as TaskId));

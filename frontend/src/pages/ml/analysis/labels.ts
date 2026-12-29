import { TASKS } from '../tasks';

export const names: Record<string, string> = {
  ...Object.fromEntries(TASKS.flatMap((t) => t.models.map((m) => [m.id, m.name]))),
  genre_lsa: 'LSA · логистическая регрессия',
  retrieval_lsa: 'LSA · cosine',
  clustering_kmeans: 'K-Means',
};

const labels: Record<string, string> = {
  pr_auc: 'PR-AUC',
  micro_f1: 'Micro-F1',
  mae: 'MAE',
  ndcg_at_k: 'NDCG@K',
  precision_at_k: 'Precision@K',
  recall_at_k: 'Recall@K',
  map_at_k: 'MAP@K',
  mrr: 'MRR',
  hit_baseline: 'Baseline',
  hit_calibrated: 'CatBoost · калибровка',
  hit_uncalibrated: 'CatBoost',
  rating_model: 'CatBoost',
  rating_baseline: 'Среднее по жанрам',
  genre_lsa: 'LSA',
  genre_tfidf: 'TF-IDF',
};
export const caption = (s: string) => labels[s] ?? names[s] ?? s;

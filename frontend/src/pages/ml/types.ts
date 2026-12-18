export type Rec = Record<string, unknown>;
export type Metrics = Record<string, Rec>;
export type Report = { metrics?: Metrics; shap?: Record<string, boolean>; [key: string]: unknown };

export type TaskId = 'hit' | 'rating' | 'genre' | 'retrieval' | 'clustering';
export type TabId = TaskId | 'market' | 'data';

export type ModelDef = { id: string; name: string; family: string; description: string; baseline?: boolean };

/** How the improvement over the baseline is expressed: a multiple, a relative change, or percentage points. */
export type GainKind = 'ratio' | 'relative' | 'points';

export type ReadingItem = { term: string; text: string };

export type TaskDef = {
  id: TaskId;
  name: string;
  subtitle: string;
  icon: string;
  /** Research directions are labelled so in the tab strip. */
  research?: boolean;
  primary: string;
  /** Metrics that break a tie on the primary one, in order. */
  tiebreak: string[];
  keys: string[];
  gain: GainKind;
  models: ModelDef[];
  purpose: string;
  method: string;
  /** Metrics promised for the empty state. */
  upcoming: string[];
  reading: ReadingItem[];
};

export type TaskStatus = 'published' | 'research' | 'none';

export type Tone = 'good' | 'bad' | 'flat';

export type TrustItem = { tone: 'good' | 'warn' | 'info'; text: string };

export type Gain = { display: string; caption: string; tone: Tone; value: number };

export type Verdict = {
  best: ModelDef;
  bestValue: number;
  baseline?: ModelDef;
  baselineValue?: number;
  /** Strongest non-baseline model: the one compared with the baseline. */
  challenger?: ModelDef;
  challengerValue?: number;
  gain?: Gain;
  headline: string;
  support?: string;
  tieNote?: string;
  trust: TrustItem[];
};

import { useMemo, useState } from 'react';
import Diagnostics from './Diagnostics';
import EmptyTask from './EmptyTask';
import MetricCards from './MetricCards';
import ModelTable from './ModelTable';
import ReadingGuide from './ReadingGuide';
import ShapPanel from './ShapPanel';
import SplitBar from './SplitBar';
import TaskCharts from './TaskCharts';
import VerdictCard from './VerdictCard';
import { asRec, discoverModels, splitFor, taskStatus } from './logic';
import { buildVerdict } from './verdict';
import type { Metrics, TaskDef } from './types';

export default function TaskView({ task, metrics, shap, detailed }: { detailed?: boolean; task: TaskDef; metrics: Metrics; shap?: Record<string, boolean> }) {
  const models = useMemo(() => discoverModels(task, metrics), [task, metrics]);
  const verdict = useMemo(() => buildVerdict(task, metrics, models), [task, metrics, models]);
  const [picked, setPicked] = useState('');

  if (!verdict) return <EmptyTask task={task} status={taskStatus(task, metrics)} />;

  const selected = models.find(r => r.id === picked) ?? verdict.best;
  const { split, shared } = splitFor(task, metrics, selected.id);
  const showShap = (task.id === 'hit' && ['hit_calibrated', 'hit_uncalibrated'].includes(selected.id) && shap?.hit === true)
    || (task.id === 'rating' && selected.id === 'rating_model' && shap?.rating === true);

  return (
    <div className="ml-body" key={task.id}>
      <VerdictCard task={task} verdict={verdict} />
      <MetricCards task={task} metrics={metrics} models={models} selected={selected} baseline={verdict.baseline} />
      <ModelTable task={task} metrics={metrics} models={models} selectedId={selected.id} onSelect={setPicked} />
      {(!detailed || task.id === 'hit' || task.id === 'rating') &&
        <TaskCharts task={task} metrics={metrics} models={models} />}
      <Diagnostics entry={asRec(metrics[selected.id])} taskId={task.id} />
      {showShap && <ShapPanel task={task.id === 'hit' ? 'hit' : 'rating'} />}
      <ReadingGuide task={task} />
      <SplitBar split={split} shared={shared} />
    </div>
  );
}

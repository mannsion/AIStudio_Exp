import { useQueryClient } from '@tanstack/react-query'
import { GitFork, Hammer, Plus, Save, Square, Trash2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Badge, StatusBadge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { EmptyState } from '~/components/ui/empty-state'
import { Progress } from '~/components/ui/progress'
import { useAction } from '~/lib/hooks/use-action'
import { usePluginRemembered } from '~/lib/plugins/host/context'
import { ago, plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { MergeOptimization } from '~/plugins/model-studio/contracts/merge'
import { forkMergeCandidate, mergeRenderUrl, setMergeView, type MergeExperimentView } from './api'
import { applyMergeOptimizationBest, deleteMergeOptimization, stopMergeOptimization } from './api-runs'
import { LineChart } from './charts/line-chart'
import { refreshMerge } from './hooks'
import { OptimizeBuilder } from './optimize-builder'
import { MergeSaveDialog } from './save-dialog'
import { sourceColor } from './theme'

const TONES = { running: 'accent', stopping: 'warn', complete: 'good', failed: 'bad', cancelled: 'muted' } as const
const TRIAL_TONES = { merging: 'accent', rendering: 'accent', judging: 'accent', done: 'good', failed: 'bad' } as const
type Trial = MergeOptimization['trials'][number]

/** The trials that have an outcome (scored or failed): the run's progress against its budget. */
const settled = (run: MergeOptimization) => run.trials.filter((trial) => trial.status === 'done' || trial.status === 'failed').length

/** Where the best-so-far line stands after each trial, scored trials only counting. */
function bestSoFar(trials: readonly Trial[]): { x: number; y: number }[] {
  const points: { x: number; y: number }[] = []
  let best = -Infinity
  trials.forEach((trial, index) => {
    if (trial.score == null) return
    best = Math.max(best, trial.score)
    points.push({ x: index + 1, y: best })
  })
  return points
}

function Chart({ run }: { run: MergeOptimization }) {
  const scored = run.trials.flatMap((trial, index) => trial.score == null ? [] : [{ x: index + 1, y: trial.score }])
  const ticks = run.trials.flatMap((trial, index) => index === 0 || run.trials[index - 1]!.round !== trial.round ? [{ x: index + 1, label: `R${trial.round + 1}` }] : [])
  if (!scored.length) return <div className="grid h-40 place-items-center rounded-lg border border-dashed border-border text-small text-muted-foreground">Scores appear as trials finish.</div>
  return <div className="rounded-lg border border-border bg-card/40 p-2">
    <LineChart height={190} yLabel="Judge score" xTicks={ticks} format={(y) => y.toFixed(2)} series={[
      { id: 'trials', label: 'Trials', color: '#94a3b8', points: scored },
      { id: 'best', label: 'Best so far', color: sourceColor('C'), points: bestSoFar(run.trials) },
    ]} />
  </div>
}

function Leaderboard({ run, view, selected, onSelect }: { run: MergeOptimization; view: MergeExperimentView; selected: string | null; onSelect: (candidate: string) => void }) {
  const names = new Map(view.experiment.candidates.map((candidate) => [candidate.id, candidate.name]))
  const rows = useMemo(() => run.trials.map((trial, index) => ({ trial, index }))
    .sort((a, b) => (b.trial.score ?? -Infinity) - (a.trial.score ?? -Infinity) || a.index - b.index), [run.trials])
  if (!rows.length) return <EmptyState variant="inline" title="No trials yet.">The first round is being proposed.</EmptyState>
  return <div className="overflow-x-auto rounded-lg border border-border">
    <table className="w-full min-w-[32rem] text-small">
      <thead className="bg-muted/50 text-left text-[11px] text-muted-foreground">
        <tr>
          <th className="w-9 px-2 py-1.5 font-medium">#</th><th className="px-2 py-1.5 font-medium">Candidate</th><th className="w-16 px-2 py-1.5 text-right font-medium">Score</th>
          <th className="px-2 py-1.5 font-medium">Values</th><th className="w-24 px-2 py-1.5 font-medium">Status</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(({ trial }, rank) => {
          const on = selected === trial.candidate
          return <tr key={trial.candidate} tabIndex={0} data-merge={`trial:${trial.candidate}`} aria-selected={on} onClick={() => onSelect(trial.candidate)}
            onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(trial.candidate) } }}
            className={cn('cursor-pointer border-t border-border outline-none transition-colors duration-150 focus-visible:bg-accent', on ? 'bg-primary/10' : 'hover:bg-muted/40')}>
            <td className="px-2 py-1.5 tabular-nums text-muted-foreground">{trial.score != null ? rank + 1 : '–'}</td>
            <td className="px-2 py-1.5"><span className="flex items-center gap-1.5"><span className="truncate" title={names.get(trial.candidate)}>{names.get(trial.candidate) ?? 'removed'}</span>
              {run.best === trial.candidate ? <Badge tone="warn">best</Badge> : null}<span className="text-[10px] text-muted-foreground">R{trial.round + 1}</span></span></td>
            <td className="px-2 py-1.5 text-right tabular-nums font-medium" title={Object.entries(trial.scores).map(([prompt, score]) => `${prompt}: ${score.toFixed(2)}`).join('\n') || undefined}>{trial.score != null ? trial.score.toFixed(2) : '–'}</td>
            <td className="px-2 py-1.5">
              <span className="flex items-end gap-1">
                {run.dimensions.map((dimension, at) => {
                  const value = trial.values[at]
                  const span = dimension.max - dimension.min
                  const fraction = value == null ? 0 : span > 0 ? Math.min(1, Math.max(0, (value - dimension.min) / span)) : 0.5
                  return <span key={at} className="relative h-5 w-2.5 overflow-hidden rounded-sm bg-muted" title={`${dimension.target}${dimension.node ? ` (${dimension.node})` : ''}: ${value != null ? value.toFixed(3) : '–'}  [${dimension.min} – ${dimension.max}]`}>
                    <span className="absolute inset-x-0 bottom-0 bg-primary transition-[height] duration-150" style={{ height: `${Math.max(6, fraction * 100)}%` }} />
                  </span>
                })}
              </span>
            </td>
            <td className="px-2 py-1.5"><StatusBadge state={trial.status} tones={TRIAL_TONES} />{trial.note ? <span className="sr-only">{trial.note}</span> : null}</td>
          </tr>
        })}
      </tbody>
    </table>
  </div>
}

function RenderStrip({ view, candidate }: { view: MergeExperimentView; candidate: string }) {
  const renders = view.renders.filter((render) => render.column.kind === 'candidate' && render.column.id === candidate && render.status === 'complete')
  if (!renders.length) return <p className="text-small text-muted-foreground">No finished renders for this candidate yet.</p>
  return <ul className="flex gap-2 overflow-x-auto pb-1">
    {renders.map((render) => <li key={render.id} data-merge={`render:${render.id}`} className="relative size-28 shrink-0 overflow-hidden rounded-md border border-border bg-muted">
      <img src={mergeRenderUrl(view.experiment.id, render.id, 224)} alt={render.prompt} title={render.prompt} loading="lazy" className="size-full object-cover" />
      {render.score != null ? <span className="absolute right-1 bottom-1 rounded bg-background/85 px-1 text-[10px] tabular-nums">{render.score.toFixed(1)}</span> : null}
    </li>)}
  </ul>
}

function RunView({ run, view }: { run: MergeOptimization; view: MergeExperimentView }) {
  const queryClient = useQueryClient()
  const { run: act, busy, error } = useAction()
  const [selected, setSelected] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const { experiment } = view
  const shown = selected ?? run.best
  const best = run.best ? experiment.candidates.find((candidate) => candidate.id === run.best) ?? null : null
  const active = run.status === 'running' || run.status === 'stopping'
  const done = settled(run)
  const bestScore = run.trials.find((trial) => trial.candidate === run.best)?.score ?? null

  const after = <T,>(work: () => Promise<T>) => act(async () => { const result = await work(); refreshMerge(queryClient); return result })
  const applyBest = () => after(async () => {
    const applied = await applyMergeOptimizationBest({ data: { id: experiment.id, optimization: run.id } }) as { view?: typeof experiment.view } | undefined
    await setMergeView({ data: { id: experiment.id, view: { ...(applied?.view ?? experiment.view), tab: 'build' } } })
  })

  return <div className="space-y-4" data-merge={`optimize:${run.id}`}>
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="min-w-0 truncate font-serif text-ui font-semibold" title={run.name}>{run.name}</h3>
        <StatusBadge state={run.status} tones={TONES} />
        <span className="text-small text-muted-foreground">{ago(run.createdAt)} · {plural(run.dimensions.length, 'dimension')} · {plural(run.prompts.length, 'prompt')} · seed {run.seed}</span>
        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          {active ? <Button size="sm" variant="outline" disabled={busy || run.status === 'stopping'} onClick={() => void after(() => stopMergeOptimization({ data: { id: experiment.id, optimization: run.id } }))}><Square className="size-3.5" />{run.status === 'stopping' ? 'Stopping…' : 'Stop'}</Button> : null}
          <Button size="sm" disabled={!best || busy} onClick={() => void applyBest()}><Hammer className="size-3.5" />Apply best</Button>
          <Button size="sm" variant="outline" disabled={!best || busy} onClick={() => best && void after(() => forkMergeCandidate({ data: { id: experiment.id, candidate: best.id } }))}><GitFork className="size-3.5" />Fork</Button>
          <Button size="sm" variant="outline" disabled={!best || best.status !== 'ready'} onClick={() => setSaving(true)}><Save className="size-3.5" />Save best…</Button>
          <Button size="sm" variant="ghost" disabled={active} aria-label="Delete this run" title={active ? 'Stop the run first' : 'Delete this run (its candidates stay)'} onClick={() => setDeleting(true)}><Trash2 className="size-3.5" /></Button>
        </div>
      </div>
      <p className="text-small text-muted-foreground">{run.goal}</p>
      <div className="flex items-center gap-3">
        <div className="flex-1"><Progress fraction={run.budget ? Math.min(1, done / run.budget) : 0} size="sm" label={`${done} of ${run.budget} candidates`} /></div>
        <span className="shrink-0 text-small tabular-nums text-muted-foreground">{done}/{run.budget}{bestScore != null ? ` · best ${bestScore.toFixed(2)}` : ''}</span>
      </div>
      {run.error ? <p role="alert" className="text-small text-destructive">{run.error}</p> : null}
      {error ? <p role="alert" className="text-small text-destructive">{error}</p> : null}
    </div>

    <Chart run={run} />
    <Leaderboard run={run} view={view} selected={shown} onSelect={setSelected} />

    {shown ? <section aria-label="Renders" className="space-y-1.5">
      <p className="text-small font-medium">Renders of {experiment.candidates.find((candidate) => candidate.id === shown)?.name ?? 'this candidate'}{shown === run.best ? ' (best)' : ''}</p>
      <RenderStrip view={view} candidate={shown} />
    </section> : null}

    <MergeSaveDialog experiment={experiment} candidate={saving ? best : null} renders={view.renders} onClose={() => setSaving(false)} />
    {deleting ? <ConfirmDialog open onOpenChange={(open) => { if (!open) setDeleting(false) }} title="Delete this run?" destructive confirmLabel="Delete"
      description="The run and its leaderboard go. The candidates it made stay in the experiment." onConfirm={() => deleteMergeOptimization({ data: { id: experiment.id, optimization: run.id } }).then(() => refreshMerge(queryClient))} /> : null}
  </div>
}

/**
 * Optimize: the judge-scored auto-merge. A list of runs on the left; the open run shows its score chart (every trial and the
 * best so far), leaderboard, the best candidate's renders and the actions Stop, Apply best, Fork and Save best. The builder
 * starts a run. The run is a background loop on the server; this view follows its file events.
 */
export function OptimizeTab({ view, builderOpen }: { view: MergeExperimentView; builderOpen?: boolean }) {
  const { experiment } = view
  const runs = experiment.optimizations ?? []
  const [stored, remember] = usePluginRemembered(`merge.optimize.run.${experiment.id}`, '')
  const [building, setBuilding] = useState(Boolean(builderOpen))
  const current = runs.find((run) => run.id === stored) ?? runs[runs.length - 1] ?? null
  const showBuilder = building || (!runs.length && builderOpen !== false)

  return <div data-merge="optimize" className="grid min-h-0 gap-4 lg:grid-cols-[17rem_minmax(0,1fr)]">
    <aside aria-label="Optimizer runs" className="space-y-2">
      <div className="flex items-center gap-2">
        <h2 className="font-serif text-ui font-semibold">Runs</h2>
        <Button size="sm" className="ml-auto" onClick={() => setBuilding(true)}><Plus className="size-3.5" />New run</Button>
      </div>
      {runs.length
        ? <ul className="space-y-1.5">
          {[...runs].reverse().map((run) => {
            const on = !showBuilder && current?.id === run.id
            const score = run.trials.find((trial) => trial.candidate === run.best)?.score
            return <li key={run.id}><button type="button" aria-pressed={on} onClick={() => { remember(run.id); setBuilding(false) }}
              className={cn('w-full space-y-1 rounded-lg border bg-card/60 p-2.5 text-left outline-none transition-colors duration-150 focus-visible:ring-2 focus-visible:ring-ring/50', on ? 'border-primary ring-1 ring-primary/40' : 'border-border hover:border-primary/50')}>
              <span className="flex items-center gap-1.5"><span className="min-w-0 flex-1 truncate text-small font-medium">{run.name}</span><StatusBadge state={run.status} tones={TONES} /></span>
              <span className="line-clamp-2 block text-[11px] text-muted-foreground">{run.goal}</span>
              <span className="flex items-center gap-2 text-[10px] tabular-nums text-muted-foreground">
                <span>{settled(run)}/{run.budget}</span>{score != null ? <span>best {score.toFixed(2)}</span> : null}<span className="ml-auto">{ago(run.createdAt)}</span>
              </span>
              {run.status === 'running' ? <Progress fraction={run.budget ? settled(run) / run.budget : 0} size="xs" /> : null}
            </button></li>
          })}
        </ul>
        : <EmptyState variant="inline" title="No runs yet">An optimizer run searches the weights for the look you describe.</EmptyState>}
    </aside>
    <div className="min-w-0">
      {showBuilder
        ? <OptimizeBuilder view={view} onCancel={runs.length ? () => setBuilding(false) : undefined} onStarted={(id) => { remember(id); setBuilding(false) }} />
        : current
          ? <RunView key={current.id} run={current} view={view} />
          : <EmptyState title="Start an optimizer run" action={<Button onClick={() => setBuilding(true)}><Plus className="size-4" />New run</Button>}>
            Describe the look you want, pick the weights it may change and let the picture judge score the merges.
          </EmptyState>}
    </div>
  </div>
}

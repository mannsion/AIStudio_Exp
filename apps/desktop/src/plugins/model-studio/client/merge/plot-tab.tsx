import { useQueryClient } from '@tanstack/react-query'
import { Grid2x2, Plus, Square, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { StatusBadge, ToggleChip, type BadgeTone } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { EmptyState } from '~/components/ui/empty-state'
import { Progress } from '~/components/ui/progress'
import { errorMessage, plural } from '~/lib/format'
import { usePluginRemembered } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import type { MergePlot } from '../../contracts/merge'
import { dropMergeCandidates, forkMergeCandidate, setMergeView, type MergeExperimentView } from './api'
import { cancelMergePlot, deleteMergePlot } from './api-runs'
import { refreshMerge } from './hooks'
import { PlotBuilder } from './plot-builder'
import { PlotGrid, plotProgress, plotPrompts, type PlotGridMode, type PlotGridSize } from './plot-grid'
import { MergeSaveDialog } from './save-dialog'

const PLOT_TONES: Record<string, BadgeTone> = { running: 'accent', complete: 'good', failed: 'bad', cancelled: 'muted' }
const axesOf = (plot: MergePlot) => plot.y ? `${plot.x.label} × ${plot.y.label}` : plot.x.label

/**
 * The XY Plot tab: the experiment's plots on the left (name, axes, grid, status with its progress), and on the right either the
 * builder for a new one or the chosen plot's grid with a prompt switcher. A cell's menu forks its candidate into Build, saves it
 * or drops it from memory; a click compares it with its neighbour. `builderOpen` opens the builder (the bottom bar's "XY…").
 */
export function PlotTab({ view, builderOpen }: { view: MergeExperimentView; builderOpen?: boolean }) {
  const { experiment, renders } = view
  const id = experiment.id
  const queryClient = useQueryClient()
  const plots = useMemo(() => [...(experiment.plots ?? [])].sort((a, b) => b.createdAt - a.createdAt), [experiment.plots])
  const [remembered, remember] = usePluginRemembered(`merge.plot.${id}`, '')
  const [sizeText, setSize] = usePluginRemembered('merge.plot.size', 'M')
  const size: PlotGridSize = sizeText === 'S' || sizeText === 'L' ? sizeText : 'M'
  const [creating, setCreating] = useState(builderOpen ?? false)
  const [mode, setMode] = useState<PlotGridMode>('pictures')
  const [promptPick, setPromptPick] = useState('')
  const [removing, setRemoving] = useState<MergePlot | null>(null)
  const [saving, setSaving] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => { if (builderOpen) setCreating(true) }, [builderOpen])

  const plot = plots.find((item) => item.id === remembered) ?? plots[0] ?? null
  const building = creating || plot === null
  const prompts = useMemo(() => plot ? plotPrompts(view, plot) : [], [view, plot])
  const prompt = prompts.find((item) => item.id === promptPick) ?? prompts[0] ?? null
  const progress = plot ? plotProgress(view, plot) : null

  const guard = (work: Promise<unknown>) => { work.then(() => setError(null), (cause: unknown) => setError(errorMessage(cause))).finally(() => refreshMerge(queryClient)) }
  const fork = (candidate: string) => guard(forkMergeCandidate({ data: { id, candidate } })
    .then(() => setMergeView({ data: { id, view: { ...experiment.view, candidate, tab: 'build' } } })))
  const drop = (candidate: string) => guard(dropMergeCandidates({ data: { id, candidates: [candidate] } }))

  return <div className="grid h-full min-h-0 gap-4 p-4 lg:grid-cols-[17rem_minmax(0,1fr)]" data-merge="tab:plot">
    <aside className="flex min-h-0 flex-col gap-2" aria-label="XY plots">
      <div className="flex items-center gap-2">
        <h3 className="font-serif text-ui font-semibold">XY plots</h3>
        <span className="text-small text-muted-foreground tabular-nums">{plots.length}</span>
        <Button type="button" size="sm" variant={building ? 'secondary' : 'outline'} className="ml-auto" onClick={() => setCreating(true)}><Plus className="size-3.5" />New plot</Button>
      </div>
      {plots.length ? <ul className="min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-0.5">
        {plots.map((item) => {
          const state = plotProgress(view, item)
          const chosen = !building && item.id === plot?.id
          return <li key={item.id}>
            <div className={cn('group relative rounded-lg border bg-card transition-colors duration-150', chosen ? 'border-primary/60 bg-primary/5' : 'border-border hover:border-primary/40')} data-merge={`plot:${item.id}`}>
              <button type="button" onClick={() => { remember(item.id); setCreating(false); setPromptPick('') }} aria-current={chosen} className="block w-full min-w-0 rounded-lg p-2.5 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring/50">
                <span className="flex items-center gap-2"><span className="min-w-0 flex-1 truncate text-ui font-medium">{item.name}</span><StatusBadge state={item.status} tones={PLOT_TONES} /></span>
                <span className="mt-0.5 block truncate text-small text-muted-foreground" title={axesOf(item)}>{axesOf(item)}</span>
                <span className="mt-1 flex items-center gap-2 text-[11px] text-muted-foreground tabular-nums">
                  {item.x.values.length}{item.y ? ` × ${item.y.values.length}` : ''} · {plural(state.total, 'render')}
                  {item.status === 'running' ? <span className="ml-auto">{state.done} done</span> : state.failed ? <span className="ml-auto text-destructive">{state.failed} failed</span> : null}
                </span>
                {item.status === 'running' ? <Progress fraction={state.total ? state.done / state.total : null} size="xs" className="mt-1.5" label={`${item.name} progress`} /> : null}
              </button>
              <span className="absolute top-1.5 right-1.5 hidden gap-0.5 group-focus-within:flex group-hover:flex">
                {item.status === 'running' ? <Button type="button" variant="ghost" size="icon-sm" className="size-6 bg-card" aria-label={`Stop ${item.name}`} title="Stop the queued work"
                  onClick={() => guard(cancelMergePlot({ data: { id, plot: item.id } }))}><Square className="size-3" /></Button> : null}
                <Button type="button" variant="ghost" size="icon-sm" className="size-6 bg-card" aria-label={`Delete ${item.name}`} title="Delete the plot (its candidates stay)" onClick={() => setRemoving(item)}><Trash2 className="size-3" /></Button>
              </span>
            </div>
          </li>
        })}
      </ul> : <p className="text-small text-muted-foreground">No plots yet. A plot varies one or two numbers of the recipe across a grid and draws every cell.</p>}
    </aside>

    <section className="flex min-h-0 min-w-0 flex-col gap-3" aria-label={building ? 'New XY plot' : 'XY plot'}>
      <ErrorLine message={error} variant="banner" onClear={() => setError(null)} />
      {building ? <>
        <div className="flex items-center gap-2">
          <h3 className="font-serif text-ui font-semibold">New XY plot</h3>
          <span className="text-small text-muted-foreground">Change one or two things across a grid and see every result together.</span>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto pr-1">
          <PlotBuilder view={view} onStarted={(started) => { remember(started.id); setCreating(false); setPromptPick('') }} onCancel={plot ? () => setCreating(false) : undefined} />
        </div>
      </> : plot && progress ? <>
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="min-w-0 truncate font-serif text-ui font-semibold">{plot.name}</h3>
          <StatusBadge state={plot.status} tones={PLOT_TONES} />
          <span className="min-w-0 truncate text-small text-muted-foreground">{axesOf(plot)} · {progress.done} of {plural(progress.total, 'render')}{progress.failed ? ` · ${progress.failed} failed` : ''}</span>
          <div className="ml-auto flex flex-wrap items-center gap-1.5">
            <div role="radiogroup" aria-label="Show" className="flex gap-0.5 rounded-md border border-border bg-muted/40 p-0.5">
              {(['pictures', 'scores'] as const).map((value) => <button key={value} type="button" role="radio" aria-checked={mode === value} onClick={() => setMode(value)} title={value === 'pictures' ? 'The pictures' : 'The mean of your scores per cell'}
                className={cn('h-5 rounded px-2 text-[11px] capitalize outline-none focus-visible:ring-2 focus-visible:ring-ring/50', mode === value ? 'bg-background font-medium text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground')}>{value}</button>)}
            </div>
            <div role="radiogroup" aria-label="Cell size" className="flex gap-0.5 rounded-md border border-border bg-muted/40 p-0.5">
              {(['S', 'M', 'L'] as const).map((value) => <button key={value} type="button" role="radio" aria-checked={size === value} onClick={() => setSize(value)}
                className={cn('h-5 w-6 rounded text-[11px] outline-none focus-visible:ring-2 focus-visible:ring-ring/50', size === value ? 'bg-background font-medium text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground')}>{value}</button>)}
            </div>
          </div>
        </div>
        {plot.status === 'running' ? <Progress fraction={progress.total ? progress.done / progress.total : null} size="sm" label="Plot progress" /> : null}
        {plot.error ? <ErrorLine message={plot.error} variant="banner" /> : null}
        {prompts.length > 1 ? <div className="flex flex-wrap items-center gap-1.5" role="radiogroup" aria-label="Prompt shown">
          <span className="text-small text-muted-foreground">Prompt</span>
          {prompts.map((item, index) => <ToggleChip key={item.id} active={item.id === prompt?.id} onClick={() => setPromptPick(item.id)} title={item.prompt} className="max-w-56 text-small" data-merge={`prompt:${item.id}`}>{index + 1} · {item.prompt.trim().slice(0, 32)}</ToggleChip>)}
        </div> : prompt ? <p className="truncate text-small text-muted-foreground" title={prompt.prompt}>{prompt.prompt}</p> : null}
        <PlotGrid view={view} plot={plot} promptId={prompt?.id ?? ''} mode={mode} size={size} onFork={fork} onSave={setSaving} onDrop={drop} />
      </> : <EmptyState icon={Grid2x2} title="Pick a plot">Choose one on the left, or start a new one.</EmptyState>}
    </section>

    <ConfirmDialog open={removing !== null} onOpenChange={(open) => { if (!open) setRemoving(null) }} title={`Delete ${removing?.name ?? 'the plot'}?`} destructive confirmLabel="Delete"
      description="The plot goes; its candidates and renders stay on the Candidates and Test tabs."
      onConfirm={async () => { if (removing) await deleteMergePlot({ data: { id, plot: removing.id } }); refreshMerge(queryClient) }} />
    <MergeSaveDialog experiment={experiment} candidate={experiment.candidates.find((item) => item.id === saving) ?? null} renders={renders} onClose={() => setSaving(null)} />
  </div>
}

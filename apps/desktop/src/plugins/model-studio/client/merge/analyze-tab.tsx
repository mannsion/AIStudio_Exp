import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Ban, Check, GitCompareArrows, Layers, Layers3, PieChart, Plus, Trash2, Wand2 } from 'lucide-react'
import { type ReactNode, useMemo, useState } from 'react'
import { Badge, StatusBadge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Progress } from '~/components/ui/progress'
import { Segmented } from '~/components/ui/segmented'
import { Tip } from '~/components/ui/tooltip'
import { ago, errorMessage } from '~/lib/format'
import { usePluginRemembered } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import type { MergeAnalysis, MergeAnalysisSpec, MergeCompareResult, MergeContributionResult, MergeDecomposeResult, MergeSource } from '~/plugins/model-studio/contracts/merge'
import { aggregateCompare, aggregateContribution, aggregateDecompose, decomposeToRecipe, similarityMatrix, suggestions } from '~/plugins/model-studio/domain/merge/analysis'
import { type ArchitectureView, architectureView } from '~/plugins/model-studio/domain/merge/architectures'
import { operationsOf, updateOperation } from '~/plugins/model-studio/domain/merge/graph'
import { applyPreset, setBand } from '~/plugins/model-studio/domain/merge/matrix'
import { AnalysisDialog } from './analysis-dialog'
import { cancelMergeAnalysis, deleteMergeAnalysis, type MergeExperimentView, mergeAnalysisResultQuery, setMergeView } from './api'
import { HeatGrid } from './charts/heat-grid'
import { LineChart } from './charts/line-chart'
import { SimilarityMatrix } from './charts/similarity-matrix'
import { StackedBars } from './charts/stacked-bars'
import { useRecipeEditor } from './hooks'
import { formatPercent, SourceBadge, sourceColor } from './theme'

const KIND_ICON = { compare: GitCompareArrows, decompose: PieChart, contribution: Layers } as const
const KIND_LABEL = { compare: 'Compare', decompose: 'Decompose', contribution: 'Contribution' } as const
const STATUS_TONES = { queued: 'muted', running: 'accent', complete: 'good', failed: 'bad', cancelled: 'muted' } as const

type Metric = 'rel' | 'cos' | 'tnorm' | 'conflict'
const METRIC_LABEL: Record<Metric, string> = { rel: 'Relative difference', cos: 'Cosine', tnorm: 'Task-vector size', conflict: 'Sign conflict' }
const METRIC_HINT: Record<Metric, string> = {
  rel: '‖S − anchor‖ / ‖anchor‖: how far the member moved from the anchor, 0 = identical',
  cos: 'cosine with the anchor: 1 = the same direction',
  tnorm: '‖S − base‖ / ‖base‖: how much the member changed from the base',
  conflict: 'the share of elements whose changes disagree in sign among the members',
}

const fixed = (digits: number) => (v: number) => v.toFixed(digits)
const percent = (v: number) => `${Math.round(v * 100)}%`

const membersOf = (spec: MergeAnalysisSpec): string[] =>
  spec.kind === 'compare' ? spec.members : spec.kind === 'decompose' ? [spec.target, ...spec.parents] : spec.members

/** A titled block of the main panel: title, a muted hint, actions on the right, then the content. */
function Panel({ title, hint, actions, children, className }: { title: ReactNode; hint?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={cn('rounded-xl border border-border bg-card', className)}>
    <header className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-border px-3 py-2">
      <h3 className="font-serif text-ui font-semibold">{title}</h3>
      {hint ? <p className="min-w-0 flex-1 text-[11px] text-muted-foreground">{hint}</p> : <span className="flex-1" />}
      {actions}
    </header>
    <div className="p-3">{children}</div>
  </section>
}

function Skeleton() {
  return <div className="space-y-3" aria-busy="true" aria-label="Loading the analysis">
    {[96, 224, 160].map((h) => <div key={h} className="animate-pulse rounded-xl bg-muted" style={{ height: h }} />)}
  </div>
}

// ---- The tab ---------------------------------------------------------------------------------------------------------

/**
 * Analyze: measure how the experiment's models relate. A list of analyses on the left (new ones start from a dialog); the chosen
 * one on the right as charts and suggestions you can apply to the recipe.
 */
export function AnalyzeTab({ view, onOpenBuild }: { view: MergeExperimentView; onOpenBuild: () => void }) {
  const { experiment } = view
  const client = useQueryClient()
  const analyses = useMemo(() => [...(experiment.analyses ?? [])].sort((a, b) => b.createdAt - a.createdAt), [experiment.analyses])
  const [remembered, remember] = usePluginRemembered(`merge.analysis.${experiment.id}`, '')
  const [dialog, setDialog] = useState(false)
  const current = analyses.find((item) => item.id === remembered) ?? analyses[0] ?? null
  const refresh = () => client.invalidateQueries({ queryKey: ['merge-experiment', experiment.id] })
  const cancel = useMutation({ mutationFn: (analysis: string) => cancelMergeAnalysis({ data: { id: experiment.id, analysis } }), onSuccess: refresh })
  const remove = useMutation({ mutationFn: (analysis: string) => deleteMergeAnalysis({ data: { id: experiment.id, analysis } }), onSuccess: refresh })
  const sources = experiment.sources

  if (experiment.mergeKind === 'lora') {
    return <EmptyState icon={GitCompareArrows} title="Analyses compare model files">LoRA experiments merge adapters; open a model experiment to compare, decompose or trace what its merge is made of.</EmptyState>
  }

  return <div className="grid min-h-0 gap-3 lg:grid-cols-[18rem_minmax(0,1fr)]">
    <aside className="flex min-h-0 flex-col gap-2" aria-label="Analyses">
      <div className="flex items-center gap-2">
        <h2 className="flex-1 font-serif text-ui font-semibold">Analyses <span className="font-sans text-small font-normal text-muted-foreground tabular-nums">{analyses.length}</span></h2>
        <Button size="sm" onClick={() => setDialog(true)}><Plus className="size-3.5" />New analysis</Button>
      </div>
      {analyses.length === 0
        ? <p className="rounded-lg border border-dashed border-border p-3 text-small text-muted-foreground">Nothing measured yet. Compare your models to see where they differ.</p>
        : <ul className="space-y-1.5 overflow-y-auto">
          {analyses.map((item) => {
            const Icon = KIND_ICON[item.spec.kind]
            const active = item.id === current?.id
            const live = item.status === 'queued' || item.status === 'running'
            return <li key={item.id}>
              <div className={cn('group rounded-lg border p-2 transition-colors duration-150', active ? 'border-primary bg-primary/5' : 'border-border hover:bg-accent/60')}>
                <button type="button" onClick={() => remember(item.id)} className="block w-full text-left" aria-current={active}>
                  <span className="flex items-center gap-1.5"><Icon className="size-3.5 shrink-0 text-muted-foreground" /><span className="min-w-0 flex-1 truncate text-small font-medium">{item.name}</span></span>
                  <span className="mt-1 flex flex-wrap items-center gap-1">
                    {membersOf(item.spec).slice(0, 8).map((id) => <SourceBadge key={id} id={id} size="xs" />)}
                    {item.spec.kind === 'contribution' ? <Badge>{experiment.candidates.find((c) => c.id === (item.spec as Extract<MergeAnalysisSpec, { kind: 'contribution' }>).candidate)?.name ?? 'candidate'}</Badge> : null}
                  </span>
                  <span className="mt-1.5 flex items-center gap-2 text-[11px] text-muted-foreground">
                    <StatusBadge state={item.status} tones={STATUS_TONES} />
                    <span className="tabular-nums">{ago(item.createdAt)}</span>
                  </span>
                </button>
                {live ? <div className="mt-1.5 space-y-1">
                  <Progress size="xs" label={`${item.name} progress`} fraction={item.progress && item.progress.max > 0 ? item.progress.value / item.progress.max : null} />
                  <p className="truncate text-[10px] text-muted-foreground tabular-nums">{item.progress ? `${item.progress.stage} · ${item.progress.value}/${item.progress.max}` : 'Waiting for the engine'}</p>
                </div> : null}
                <div className="mt-1 flex justify-end gap-0.5 opacity-0 transition-opacity duration-150 group-focus-within:opacity-100 group-hover:opacity-100">
                  {live ? <Tip label="Cancel"><Button variant="ghost" size="icon-sm" aria-label="Cancel analysis" onClick={() => cancel.mutate(item.id)}><Ban className="size-3.5" /></Button></Tip> : null}
                  <Tip label="Delete"><Button variant="ghost" size="icon-sm" aria-label="Delete analysis" disabled={live} onClick={() => remove.mutate(item.id)}><Trash2 className="size-3.5" /></Button></Tip>
                </div>
              </div>
            </li>
          })}
        </ul>}
      {cancel.error || remove.error ? <p role="alert" className="text-small text-destructive">{errorMessage(cancel.error ?? remove.error)}</p> : null}
    </aside>

    <div className="min-w-0 space-y-3">
      {current ? <AnalysisView key={current.id} analysis={current} view={view} sources={sources} onOpenBuild={onOpenBuild} />
        : <EmptyState icon={Layers3} title="Compare, decompose or trace" action={<Button onClick={() => setDialog(true)}><Plus className="size-4" />New analysis</Button>}>
          See which blocks your models disagree on, what a merged model is made of, or which source a candidate ended up closest to.
        </EmptyState>}
    </div>
    <AnalysisDialog open={dialog} onOpenChange={setDialog} view={view} onStarted={(analysis) => remember(analysis.id)} />
  </div>
}

// ---- One analysis ----------------------------------------------------------------------------------------------------

function AnalysisView({ analysis, view, sources, onOpenBuild }: { analysis: MergeAnalysis; view: MergeExperimentView; sources: MergeSource[]; onOpenBuild: () => void }) {
  const { experiment } = view
  const complete = analysis.status === 'complete'
  const result = useQuery({ ...mergeAnalysisResultQuery(experiment.id, analysis.id), enabled: complete })
  const component = analysis.spec.component
  const arch = useMemo(() => experiment.architecture ? architectureView(experiment.architecture, component, experiment.blocks[component] ?? []) : null, [experiment.architecture, experiment.blocks, component])
  const client = useQueryClient()
  const show = useMutation({
    mutationFn: (overlay: NonNullable<typeof experiment.view.overlay>) => setMergeView({ data: { id: experiment.id, view: { ...experiment.view, tab: 'build', overlay } } }),
    onSuccess: async () => { await client.invalidateQueries({ queryKey: ['merge-experiment', experiment.id] }); onOpenBuild() },
  })

  if (analysis.status === 'queued' || analysis.status === 'running') {
    return <Panel title={analysis.name} hint={analysis.status === 'queued' ? 'Waiting for the merge engine' : 'Reading the models tensor by tensor'}>
      <Progress size="md" label="Analysis progress" fraction={analysis.progress && analysis.progress.max > 0 ? analysis.progress.value / analysis.progress.max : null} />
      <p className="mt-2 text-small text-muted-foreground tabular-nums">{analysis.progress ? `${analysis.progress.stage} · ${analysis.progress.value} of ${analysis.progress.max}` : 'Starting'}</p>
    </Panel>
  }
  if (analysis.status === 'failed' || analysis.status === 'cancelled') {
    return <EmptyState icon={Ban} title={analysis.status === 'failed' ? 'The analysis failed' : 'The analysis was cancelled'}>{analysis.error ?? 'Start it again from New analysis.'}</EmptyState>
  }
  if (result.isPending) return <Skeleton />
  if (result.error || !result.data || !arch) {
    return <EmptyState icon={Ban} title="The result could not be read">{result.error ? errorMessage(result.error) : 'Its file is gone or the architecture is unknown. Run the analysis again.'}</EmptyState>
  }
  const data = result.data
  const showOverlay = (metric: NonNullable<NonNullable<typeof experiment.view.overlay>['metric']>, source: string | null) =>
    show.mutate({ analysis: analysis.id, metric, source })
  return <div className="space-y-3">
    <p className="text-[11px] text-muted-foreground tabular-nums">{analysis.name} · read {percent(data.sample)} of each tensor in {data.seconds.toFixed(1)} s{analysis.finishedAt ? ` · ${ago(analysis.finishedAt)}` : ''}</p>
    {data.kind === 'compare' ? <CompareView analysis={analysis} result={data} arch={arch} sources={sources} view={view} onShow={showOverlay} onOpenBuild={onOpenBuild} />
      : data.kind === 'decompose' ? <DecomposeView analysis={analysis} result={data} arch={arch} sources={sources} view={view} onShow={showOverlay} onOpenBuild={onOpenBuild} />
        : <ContributionView result={data} arch={arch} view={view} />}
    {show.error ? <p role="alert" className="text-small text-destructive">{errorMessage(show.error)}</p> : null}
  </div>
}

type ShowOverlay = (metric: 'rel' | 'cos' | 'conflict' | 'tnorm' | 'coef' | 'r2', source: string | null) => void
type ViewProps<R> = { analysis: MergeAnalysis; result: R; arch: ArchitectureView; sources: MergeSource[]; view: MergeExperimentView; onShow: ShowOverlay; onOpenBuild: () => void }

/** x positions of the architecture's blocks, the band shading and the block-label ticks of a chart. */
function blockAxis(arch: ArchitectureView) {
  const index = new Map(arch.blocks.map((block, i) => [block.id, i]))
  const bands = arch.bands.map((band) => {
    const at = band.blocks.map((id) => index.get(id)).filter((i): i is number => i !== undefined)
    return { from: Math.min(...at), to: Math.max(...at), label: band.label }
  }).filter((band) => Number.isFinite(band.from))
  const every = Math.max(1, Math.ceil(arch.blocks.length / 14))
  const ticks = arch.blocks.map((block, i) => ({ x: i, label: block.label })).filter((tick) => tick.x % every === 0)
  return { index, bands, ticks }
}

// ---- Compare ---------------------------------------------------------------------------------------------------------

function CompareView({ analysis, result, arch, sources, view, onShow, onOpenBuild }: ViewProps<MergeCompareResult>) {
  const others = result.members.filter((id) => id !== result.anchor)
  const [memberChoice, setMember] = useState('')
  const member = others.includes(memberChoice) ? memberChoice : others[0] ?? ''
  const [metric, setMetric] = useState<Metric>('rel')
  const [matrixKind, setMatrixKind] = useState<'weights' | 'task'>('weights')
  const agg = useMemo(() => aggregateCompare(result, arch), [result, arch])
  const matrix = useMemo(() => similarityMatrix(result), [result])
  const axis = useMemo(() => blockAxis(arch), [arch])
  const metrics = (['rel', 'cos', ...(result.base ? ['tnorm', 'conflict'] : [])] as Metric[])
  const pick = (stat: { rel: Record<string, number>; cos: Record<string, number>; tnorm?: Record<string, number>; conflict?: number } | undefined, who: string): number | null =>
    !stat ? null : metric === 'conflict' ? stat.conflict ?? null : stat[metric]?.[who] ?? null

  const series = (metric === 'conflict' ? [''] : others).map((who) => ({
    id: who || 'conflict', label: who ? `${who} vs ${result.anchor}` : 'Sign conflict', color: who ? sourceColor(who) : 'var(--color-primary)',
    points: arch.blocks.flatMap((block, x) => { const y = pick(agg.blocks[block.id], who); return y === null ? [] : [{ x, y }] }),
  }))
  const gridRows = arch.elements.filter((element) => arch.blocks.some((block) => agg.cells[block.id]?.[element.id]))
    .map((element) => ({ id: element.id, label: element.label }))
  const gridCols = arch.blocks.map((block) => ({ id: block.id, label: block.label, group: arch.bands.find((band) => band.id === block.band)?.label }))
  const cosLow = useMemo(() => {
    let lo = 1
    for (const block of arch.blocks) for (const element of arch.elements) { const v = agg.cells[block.id]?.[element.id]?.cos[member]; if (v !== undefined) lo = Math.min(lo, v) }
    return lo
  }, [agg, arch, member])
  const top = useMemo(() => {
    const score = (key: MergeCompareResult['keys'][number]) => metric === 'conflict' ? key.conflict ?? 0 : metric === 'cos' ? 1 - (key.cos[member] ?? 1) : (metric === 'tnorm' ? key.tnorm?.[member] : key.rel[member]) ?? 0
    return [...result.keys].sort((a, b) => score(b) - score(a)).slice(0, 25).map((key) => ({ key, score: score(key) }))
  }, [result, metric, member])
  const topMax = Math.max(1e-9, ...top.map((item) => item.score))
  const advice = useMemo(() => suggestions(result, arch, sources), [result, arch, sources])

  return <>
    <Panel title="How alike they are" hint="Cosine of every pair; the closer to 1, the more the weights point the same way."
      actions={result.base ? <Segmented label="Matrix of" value={matrixKind} options={[{ value: 'weights', label: 'Weights' }, { value: 'task', label: 'Task vectors' }]} onChange={setMatrixKind} /> : undefined}>
      <SimilarityMatrix members={matrix.members} values={matrixKind === 'task' && matrix.tcos ? matrix.tcos : matrix.cos} label={matrixKind === 'task' && matrix.tcos ? 'task-vector cosine' : 'weights cosine'} />
    </Panel>

    <Panel title="Where they differ" hint={METRIC_HINT[metric]}
      actions={<Segmented label="Metric" value={metric} options={metrics.map((m) => ({ value: m, label: m === 'rel' ? 'Rel Δ' : m === 'cos' ? 'Cos' : m === 'tnorm' ? '‖τ‖' : 'Conflict' }))} onChange={setMetric} />}>
      <LineChart series={series} bands={axis.bands} xTicks={axis.ticks} yLabel={METRIC_LABEL[metric]} format={fixed(metric === 'cos' ? 4 : 3)} />
      <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-muted-foreground">
        {series.map((item) => <span key={item.id} className="inline-flex items-center gap-1.5"><span className="h-0.5 w-4 rounded" style={{ background: item.color }} />{item.label}</span>)}
      </div>
    </Panel>

    <Panel title="Blocks × elements" hint={`${METRIC_LABEL[metric]}${metric === 'conflict' ? '' : ` of ${member} against ${result.anchor}`}; hover a cell for the exact number.`}
      actions={<>
        {metric !== 'conflict' && others.length > 1 ? <div className="flex gap-1">{others.map((who) => <button key={who} type="button" aria-pressed={who === member} onClick={() => setMember(who)} className={cn('rounded-md border p-0.5', who === member ? 'border-primary' : 'border-transparent opacity-60 hover:opacity-100')}><SourceBadge id={who} size="sm" /></button>)}</div> : null}
        <Button size="sm" variant="outline" onClick={() => onShow(metric, metric === 'conflict' ? null : member)}><Layers3 className="size-3.5" />Show on the weight matrix</Button>
      </>}>
      <HeatGrid rows={gridRows} columns={gridCols} value={(row, col) => pick(agg.cells[col]?.[row], member)} scale={metric === 'cos' ? 'unit' : 'magnitude'}
        normalize={metric === 'cos' ? (v) => Math.max(0, Math.min(1, (v - cosLow) / Math.max(1e-9, 1 - cosLow))) : undefined}
        format={fixed(metric === 'cos' ? 5 : 4)} unit={METRIC_LABEL[metric]} />
    </Panel>

    {result.base && metric !== 'conflict' ? <Panel title="Where a consensus merge will fight" hint="The share of elements whose task vectors disagree in sign among the members; TIES and DARE exist for these.">
      <HeatGrid rows={gridRows} columns={gridCols} value={(row, col) => agg.cells[col]?.[row]?.conflict ?? null} scale="magnitude" format={(v) => percent(v)} unit="conflict" />
    </Panel> : null}

    <Panel title="Most different tensors" hint={`The 25 tensors ranked by ${METRIC_LABEL[metric].toLowerCase()}${metric === 'conflict' ? '' : ` for ${member}`}.`}>
      <ul className="divide-y divide-border/60">
        {top.map(({ key, score }) => <li key={key.key} className="flex items-center gap-2 py-1">
          <span className="min-w-0 flex-1 truncate font-mono text-[11px]" title={key.key}>{key.key}</span>
          <span className="hidden w-24 shrink-0 text-right text-[10px] text-muted-foreground tabular-nums sm:block" title={`shape ${key.shape.join('×')}`}>{key.shape.join('×')}</span>
          <span className="h-2 w-28 shrink-0 rounded-sm bg-muted"><span className="block h-full rounded-sm bg-amber-500/80" style={{ width: `${Math.max(2, (score / topMax) * 100)}%` }} /></span>
          <span className="w-16 shrink-0 text-right text-[11px] tabular-nums">{score.toFixed(4)}</span>
        </li>)}
      </ul>
    </Panel>

    <Suggestions advice={advice} arch={arch} view={view} onOpenBuild={onOpenBuild} component={analysis.spec.component} />
  </>
}

// ---- Suggestions -----------------------------------------------------------------------------------------------------

function Suggestions({ advice, arch, view, onOpenBuild, component }: {
  advice: ReturnType<typeof suggestions>; arch: ArchitectureView; view: MergeExperimentView; onOpenBuild: () => void; component: string
}) {
  const editor = useRecipeEditor(view.experiment.id)
  const [applied, setApplied] = useState<Set<string>>(new Set())
  if (!advice.length) return null
  const model = editor.recipe?.model
  const graph = model && (model.mode === 'merge' || model.mode === 'graph') ? model : null
  const ops = graph ? operationsOf(graph) : []
  const target = ops.find((op) => op.id === editor.selected) ?? ops.find((op) => graph?.mode === 'graph' && op.id === graph.output) ?? ops[0] ?? null
  const reason = component !== 'model' ? 'Suggestions edit the diffusion model\'s weights.' : !target ? 'The recipe has no merge operation to edit yet.' : null

  const apply = (item: (typeof advice)[number]) => {
    if (!item.apply || !target) return
    const change = item.apply
    editor.update((recipe) => {
      const part = recipe.model
      if (part.mode !== 'merge' && part.mode !== 'graph') return recipe
      let weights = target.weights
      if (change.preset) weights = applyPreset(arch, weights, change.preset, change.value ?? 1)
      if (change.band) weights = setBand(arch, weights, change.band, change.value ?? 1)
      return { ...recipe, model: updateOperation(part, target.id, { weights }) }
    }, item.title)
    setApplied((set) => new Set(set).add(item.id))
  }
  return <Panel title="What to try" hint={target ? <>Applies to <b className="font-medium text-foreground">{target.label}</b>, the {editor.selected === target.id ? 'selected' : 'output'} operation; undo with Ctrl/⌘+Z.</> : 'Based only on these numbers.'}>
    <ul className="grid gap-2 md:grid-cols-2">
      {advice.map((item) => <li key={item.id} className="flex flex-col gap-1.5 rounded-lg border border-border bg-background p-3">
        <div className="flex items-start gap-2"><Wand2 className="mt-0.5 size-3.5 shrink-0 text-primary" /><p className="text-small font-medium">{item.title}</p></div>
        <p className="text-[11px] leading-snug text-muted-foreground">{item.detail}</p>
        {item.apply ? <div className="mt-auto flex items-center gap-2 pt-1">
          <Tip label={reason ?? 'Writes it into the operation\'s α matrix'}>
            <span><Button size="sm" variant={applied.has(item.id) ? 'secondary' : 'outline'} disabled={Boolean(reason)} onClick={() => apply(item)}>
              {applied.has(item.id) ? <><Check className="size-3.5" />Applied</> : 'Apply to the selected operation'}</Button></span>
          </Tip>
          {applied.has(item.id) ? <Button size="sm" variant="link" onClick={onOpenBuild}>Open Build</Button> : null}
        </div> : null}
      </li>)}
    </ul>
  </Panel>
}

// ---- Decompose -------------------------------------------------------------------------------------------------------

type DecompositionBlock = { coef: Record<string, number>; r2: number }

function DecomposeView({ result, arch, sources, view, onShow, onOpenBuild }: ViewProps<MergeDecomposeResult>) {
  const editor = useRecipeEditor(view.experiment.id)
  const agg = useMemo(() => {
    const found = aggregateDecompose(result, arch) as unknown as { blocks?: Record<string, DecompositionBlock> } & Record<string, DecompositionBlock>
    return found.blocks ?? found
  }, [result, arch])
  const label = (id: string) => sources.find((s) => s.id === id)?.name ?? id
  const bars = arch.blocks.filter((block) => agg[block.id]).map((block) => ({
    id: block.id, label: block.label, marker: agg[block.id]!.r2,
    parts: result.parents.map((id) => ({ id, value: agg[block.id]!.coef[id] ?? 0, color: sourceColor(id), label: `${id} · ${label(id)}` })),
  }))
  const worst = [...bars].sort((a, b) => a.marker - b.marker).slice(0, 6)
  const { overall } = result
  const rebuild = () => {
    editor.update((recipe) => ({ ...recipe, model: decomposeToRecipe(result, arch, sources) }), 'Rebuild from a decomposition')
    onOpenBuild()
  }
  return <>
    <Panel title="What it is made of" hint={`${label(result.target)} measured from ${label(result.base)}, least squares per tensor.`}
      actions={<Button size="sm" onClick={rebuild} disabled={!editor.recipe}><Wand2 className="size-3.5" />Rebuild as a recipe</Button>}>
      <p className="flex flex-wrap items-center gap-x-1.5 gap-y-1 text-ui tabular-nums">
        <SourceBadge id={result.target} size="sm" /><span className="font-medium">≈</span><SourceBadge id={result.base} size="sm" />
        {result.parents.map((id) => <span key={id} className="inline-flex items-center gap-1">
          <span className="text-muted-foreground">{(overall.coef[id] ?? 0) < 0 ? '−' : '+'}</span><span className="font-medium">{Math.abs(overall.coef[id] ?? 0).toFixed(2)}</span><span className="text-muted-foreground">·</span><SourceBadge id={id} size="xs" /><span className="text-muted-foreground">τ</span>
        </span>)}
        <span className="text-muted-foreground">· explains</span><span className="font-semibold">{formatPercent(overall.r2)}</span>
      </p>
      <p className="mt-1 text-[11px] text-muted-foreground">τ is a parent's change from the base. The rest is what no parent explains: training the target did on its own.</p>
    </Panel>
    <Panel title="Coefficients per block" hint="Stacked bars: how much of each parent's change the block took. The diamond is how much of the block's change they explain (R²)."
      actions={<Button size="sm" variant="outline" onClick={() => onShow('r2', null)}><Layers3 className="size-3.5" />Show on the weight matrix</Button>}>
      <StackedBars bars={bars} format={fixed(2)} markerLabel="Explained (R²)" />
      <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-muted-foreground">
        {result.parents.map((id) => <span key={id} className="inline-flex items-center gap-1.5"><span className="size-2.5 rounded-sm" style={{ background: sourceColor(id) }} />{id} · {label(id)}</span>)}
        <span className="inline-flex items-center gap-1.5"><span className="size-2.5 rotate-45 border border-foreground bg-background" />R²</span>
      </div>
    </Panel>
    <Panel title="Worst explained blocks" hint="Where the parents say little: the target changed there on its own, so a rebuilt recipe will not match.">
      <ul className="space-y-1">
        {worst.map((bar) => <li key={bar.id} className="flex items-center gap-2 text-small">
          <span className="w-24 shrink-0 truncate">{bar.label}</span>
          <span className="h-2 flex-1 rounded-sm bg-muted"><span className="block h-full rounded-sm bg-amber-500/80" style={{ width: `${Math.max(2, Math.min(1, bar.marker) * 100)}%` }} /></span>
          <span className="w-12 shrink-0 text-right tabular-nums">{formatPercent(bar.marker)}</span>
        </li>)}
      </ul>
    </Panel>
  </>
}

// ---- Contribution ----------------------------------------------------------------------------------------------------

type ContributionBlock = { rel: Record<string, number>; cos: Record<string, number>; closest: string }

/** Each member's share of closeness (1 / rel, normalized) in one block. */
function shares(rel: Record<string, number>, members: string[]): Record<string, number> {
  const closeness = Object.fromEntries(members.map((id) => [id, 1 / Math.max(1e-9, rel[id] ?? Infinity)]))
  const total = members.reduce((sum, id) => sum + closeness[id]!, 0) || 1
  return Object.fromEntries(members.map((id) => [id, closeness[id]! / total]))
}

function ContributionView({ result, arch, view }: { result: MergeContributionResult; arch: ArchitectureView; view: MergeExperimentView }) {
  const agg = useMemo(() => {
    const found = aggregateContribution(result, arch) as unknown as { blocks?: Record<string, ContributionBlock> } & Record<string, ContributionBlock>
    return found.blocks ?? found
  }, [result, arch])
  const axis = useMemo(() => blockAxis(arch), [arch])
  const name = view.experiment.candidates.find((c) => c.id === result.candidate)?.name ?? result.candidate
  const rows = arch.blocks.filter((block) => agg[block.id]).map((block) => ({ block, share: shares(agg[block.id]!.rel, result.members), stat: agg[block.id]! }))
  const wins = Object.fromEntries(result.members.map((id) => [id, rows.filter((row) => row.stat.closest === id).length]))
  const lead = [...result.members].sort((a, b) => wins[b]! - wins[a]!)[0]
  const bandLead = arch.bands.map((band) => {
    const inBand = rows.filter((row) => band.blocks.includes(row.block.id))
    const mean = (id: string) => inBand.reduce((sum, row) => sum + row.share[id]!, 0) / Math.max(1, inBand.length)
    const best = [...result.members].sort((a, b) => mean(b) - mean(a))[0]!
    return inBand.length ? `${band.label.toLowerCase()} blocks lean to ${best} (${percent(mean(best))})` : null
  }).filter(Boolean)
  const two = result.members.length === 2 ? result.members as [string, string] : null

  return <>
    <Panel title="Who it ended up closest to" hint={`${name} against ${result.members.join(', ')}, block by block.`}>
      <p className="text-ui">{rows.length
        ? <><b>{name}</b> is closest to <SourceBadge id={lead!} size="xs" /> in {wins[lead!]} of {rows.length} blocks{result.members.filter((id) => id !== lead).map((id) => `, ${id} in ${wins[id]}`).join('')}. {bandLead.length ? `${bandLead.join('; ').replace(/^./, (c) => c.toUpperCase())}.` : ''}</>
        : 'No block had numbers to compare.'}</p>
    </Panel>
    {two ? <Panel title="Closer to one or the other" hint={`Share of closeness: ← ${two[0]} … ${two[1]} →. Hover a bar for the exact distances.`}>
      <div className="mb-1.5 flex items-center justify-between text-[11px] text-muted-foreground"><span className="inline-flex items-center gap-1"><span aria-hidden>←</span>closer to <SourceBadge id={two[0]} size="xs" /></span><span className="inline-flex items-center gap-1">closer to <SourceBadge id={two[1]} size="xs" /><span aria-hidden>→</span></span></div>
      <ul className="space-y-0.5">
        {rows.map(({ block, share, stat }) => {
          const d = share[two[1]]! - share[two[0]]!
          return <li key={block.id}>
            <Tip label={<span className="tabular-nums">{block.label}: rel {two[0]} {stat.rel[two[0]]?.toFixed(4)} · {two[1]} {stat.rel[two[1]]?.toFixed(4)} · cos {two[0]} {stat.cos[two[0]]?.toFixed(5)} · {two[1]} {stat.cos[two[1]]?.toFixed(5)}</span>}>
              <div className="flex items-center gap-2 rounded px-1 text-small transition-colors duration-150 hover:bg-accent/60">
                <span className="w-24 shrink-0 truncate text-[11px] text-muted-foreground">{block.label}</span>
                <span className="relative h-3.5 flex-1 rounded-sm bg-muted/60">
                  <span className="absolute inset-y-0 left-1/2 w-px bg-border" />
                  <span className="absolute inset-y-0.5 rounded-sm transition-[width] duration-200" style={{ background: sourceColor(d < 0 ? two[0] : two[1]), left: d < 0 ? `${50 + d * 50}%` : '50%', width: `${Math.abs(d) * 50}%` }} />
                </span>
                <span className="w-12 shrink-0 text-right text-[11px] tabular-nums">{d >= 0 ? '+' : '−'}{Math.abs(d * 100).toFixed(0)}%</span>
              </div>
            </Tip>
          </li>
        })}
      </ul>
    </Panel> : <Panel title="Closeness per source" hint="Each source's share of closeness in each block; the three or more shares add to 100%.">
      <LineChart bands={axis.bands} xTicks={axis.ticks} yLabel="share of closeness" format={percent}
        series={result.members.map((id) => ({ id, label: id, color: sourceColor(id), points: rows.map((row) => ({ x: arch.blocks.indexOf(row.block), y: row.share[id]! })) }))} />
      <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-muted-foreground">{result.members.map((id) => <span key={id} className="inline-flex items-center gap-1.5"><span className="h-0.5 w-4 rounded" style={{ background: sourceColor(id) }} />{id}</span>)}</div>
    </Panel>}
  </>
}

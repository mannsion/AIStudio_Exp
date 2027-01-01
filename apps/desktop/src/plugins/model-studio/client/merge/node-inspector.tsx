import * as Popover from '@radix-ui/react-popover'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Activity, Bookmark, CircleAlert, EyeOff, Layers, ListTree, Regex, SlidersHorizontal, TriangleAlert } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Segmented } from '~/components/ui/segmented'
import { Select } from '~/components/ui/select'
import { Tabs, type TabItem } from '~/components/ui/tabs'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import type {
  ComponentRecipe, MergeCompareResult, MergeMethodId, MergeOpNode, MergeOverlay, MergeSource, MergeWeights,
} from '~/plugins/model-studio/contracts/merge'
import { componentStrip, type ArchitectureView } from '~/plugins/model-studio/domain/merge/architectures'
import { overlayValues, type OverlayMetric } from '~/plugins/model-studio/domain/merge/analysis'
import { setOperation, setOutput } from '~/plugins/model-studio/domain/merge/graph'
import { MERGE_METHODS, methodDefaults, methodSpec } from '~/plugins/model-studio/domain/merge/methods'
import { mergePresetsQuery, saveMergePreset } from './api'
import { InputsEditor } from './inputs-editor'
import { MatrixEditor, type MatrixOverlay } from './matrix-editor'
import { MethodPicker, ParamsEditor } from './method-picker'
import { RulesEditor } from './rules-editor'
import { OpGlyph, formatAlpha } from './theme'
import { TensorInspector } from './tensor-inspector'

type Graph = Extract<ComponentRecipe, { mode: 'graph' }>
export type InspectorTab = 'operation' | 'weights' | 'rules' | 'tensors'
export type GraphProblem = { node: string | null; problem: string; level: 'error' | 'warning' }
type Tensor = { key: string; shape: number[] | null; quantized: string | null }

const TABS: { id: InspectorTab; label: string; icon: TabItem['icon']; key: string }[] = [
  { id: 'operation', label: 'Operation', icon: SlidersHorizontal, key: '1' },
  { id: 'weights', label: 'Weights', icon: Layers, key: '2' },
  { id: 'rules', label: 'Rules', icon: Regex, key: '3' },
  { id: 'tensors', label: 'Tensors', icon: ListTree, key: '4' },
]
const OVERLAY_METRICS: { id: OverlayMetric; label: string; scale: 'magnitude' | 'unit'; base: boolean }[] = [
  { id: 'rel', label: 'Difference (rel)', scale: 'magnitude', base: false },
  { id: 'cos', label: 'Similarity (cos)', scale: 'unit', base: false },
  { id: 'tnorm', label: 'Change from base', scale: 'magnitude', base: true },
  { id: 'conflict', label: 'Sign conflicts', scale: 'magnitude', base: true },
]

/** Saved weight maps for this architecture: apply one to the operation, or keep the current one under a name. */
function PresetsMenu({ view, weights, onApply }: { view: ArchitectureView; weights: MergeWeights; onApply: (weights: MergeWeights) => void }) {
  const queryClient = useQueryClient()
  const library = useQuery(mergePresetsQuery)
  const data = library.data as unknown as { presets?: { id: string; name: string; architecture: string; component: string; weights: MergeWeights }[] } | undefined
  const presets = (data?.presets ?? (Array.isArray(data) ? data : [])).filter((preset) => preset.architecture === view.architecture && preset.component === 'model')
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  const save = async () => {
    const trimmed = name.trim()
    if (!trimmed || busy) return
    setBusy(true)
    setProblem(null)
    try {
      await saveMergePreset({ data: { name: trimmed, architecture: view.architecture, component: 'model', weights } })
      await queryClient.invalidateQueries({ queryKey: mergePresetsQuery.queryKey })
      setName('')
    } catch (error) { setProblem(error instanceof Error ? error.message : 'The preset could not be saved.') } finally { setBusy(false) }
  }
  return <Popover.Root>
    <Tip label="Saved weight maps"><Popover.Trigger asChild><Button variant="outline" size="xs"><Bookmark className="size-3" />Presets{presets.length ? <span className="tabular-nums text-muted-foreground">{presets.length}</span> : null}</Button></Popover.Trigger></Tip>
    <Popover.Portal>
      <Popover.Content align="end" sideOffset={6} className="z-50 w-72 space-y-2 rounded-md border border-border bg-popover p-2.5 text-popover-foreground shadow-lg">
        <p className="font-serif text-ui font-semibold">Weight presets</p>
        {library.isPending
          ? <div className="space-y-1.5">{[0, 1, 2].map((at) => <div key={at} className="h-7 animate-pulse rounded bg-muted" />)}</div>
          : presets.length
            ? <ul className="max-h-48 space-y-0.5 overflow-y-auto">
              {presets.map((preset) => <li key={preset.id}>
                <Popover.Close asChild>
                  <button type="button" onClick={() => onApply(preset.weights)} className="flex w-full items-center justify-between gap-2 rounded px-2 py-1.5 text-left text-small outline-none hover:bg-accent focus-visible:bg-accent">
                    <span className="truncate">{preset.name}</span><span className="shrink-0 text-[10px] text-muted-foreground">apply</span>
                  </button>
                </Popover.Close>
              </li>)}
            </ul>
            : <p className="text-small text-muted-foreground">Nothing saved for {view.architecture} yet. Name the current weights below to keep them.</p>}
        <form className="flex gap-1.5" onSubmit={(event) => { event.preventDefault(); void save() }}>
          <Input value={name} onChange={(event) => setName(event.target.value)} placeholder="Save these weights as…" aria-label="Preset name" className="h-8 text-small" />
          <Button type="submit" size="sm" disabled={!name.trim() || busy}>Save</Button>
        </form>
        {problem ? <p className="text-[11px] text-destructive">{problem}</p> : null}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

/** Where the operation's problems are listed (errors first). */
function Problems({ items }: { items: GraphProblem[] }) {
  if (!items.length) return null
  return <ul className="space-y-1">
    {[...items].sort((a, b) => Number(a.level === 'warning') - Number(b.level === 'warning')).map((item, at) => <li key={at}
      className={cn('flex items-start gap-1.5 rounded-md px-2 py-1.5 text-[11px] leading-snug', item.level === 'error' ? 'bg-destructive/10 text-destructive' : 'bg-amber-500/10 text-amber-700 dark:text-amber-400')}>
      {item.level === 'error' ? <CircleAlert className="mt-px size-3 shrink-0" /> : <TriangleAlert className="mt-px size-3 shrink-0" />}{item.problem}
    </li>)}
  </ul>
}

/**
 * The inspector of one recipe operation: Operation (method, parameters, inputs with their curves and base), Weights (the
 * α matrix with an analysis overlay, saved presets), Rules (regex rules) and Tensors (every tensor with its resolved α).
 * Alt+1–4 or Alt+←/→ switch tabs from anywhere in it.
 */
export function NodeInspector({
  graph, node, sources, view, tensors, analysis, traceOverlay = null, onChange, onTab, tab, overlay, onOverlay, problems = [], strip, onFocusCell, onAddOperation,
}: {
  graph: Graph
  /** The selected operation (or its id); null shows the empty state. */
  node: MergeOpNode | string | null
  sources: readonly MergeSource[]
  /** The model component's blocks and elements; null before the experiment has a model. */
  view: ArchitectureView | null
  /** The layout source's tensors (names for rule matches, rows for the Tensors tab). */
  tensors?: Tensor[] | null
  /** The compare analysis the matrix overlay reads from, if one is chosen. */
  analysis: MergeCompareResult | null
  /** A trace laid over the matrix (the Activations panel's "Show on the weight matrix"); it takes the place of an analysis. */
  traceOverlay?: MatrixOverlay | null
  onChange: (graph: Graph) => void
  onTab?: (tab: InspectorTab) => void
  /** Controlled tab; else the inspector remembers its own. */
  tab?: InspectorTab
  overlay?: MergeOverlay | null
  onOverlay?: (overlay: MergeOverlay) => void
  problems?: GraphProblem[]
  /** Key prefixes to strip from tensor names (default: the architecture's). */
  strip?: string[]
  /** A row of the Tensors tab was picked: its block and element (the inspector switches to Weights first). */
  onFocusCell?: (block: string, element: string) => void
  onAddOperation?: () => void
}) {
  const current = typeof node === 'string' ? graph.nodes.find((item) => item.id === node) ?? null : node
  const [own, setOwn] = useState<InspectorTab>('operation')
  const active = tab ?? own
  const select = (next: InspectorTab) => { setOwn(next); onTab?.(next) }
  const [display, setDisplay] = useState<'alpha' | 'overlay' | 'split'>('split')
  const [name, setName] = useState('')
  const root = useRef<HTMLDivElement>(null)
  useEffect(() => { setName(current?.label ?? '') }, [current?.id, current?.label])

  const spec = current ? methodSpec(current.method) : null
  const mine = current ? problems.filter((item) => item.node === current.id) : []
  const patch = (change: Partial<MergeOpNode>) => { if (current) onChange(setOperation(graph, current.id, change) as Graph) }

  const names = useMemo(() => (tensors ?? []).map((item) => item.key), [tensors])
  const stripped = strip ?? (view ? componentStrip(view.architecture, 'model') : [])
  const metric = OVERLAY_METRICS.find((item) => item.id === overlay?.metric)
  const analysisOverlay = useMemo(() => {
    if (!analysis || !view || !metric) return null
    const source = overlay?.source && analysis.members.includes(overlay.source) ? overlay.source : analysis.members.find((member) => member !== analysis.anchor) ?? analysis.members[0]!
    const values = overlayValues(analysis, view, metric.id, source)
    return { values, scale: metric.scale, label: `${metric.label} · ${source}` }
  }, [analysis, view, metric, overlay?.source])
  const overlayData: MatrixOverlay | null = traceOverlay ?? analysisOverlay

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!event.altKey || event.ctrlKey || event.metaKey) return
    const at = TABS.findIndex((item) => item.id === active)
    const index = event.key === 'ArrowRight' ? (at + 1) % TABS.length : event.key === 'ArrowLeft' ? (at - 1 + TABS.length) % TABS.length : TABS.findIndex((item) => item.key === event.key)
    if (index < 0) return
    event.preventDefault()
    select(TABS[index]!.id)
  }

  if (!current || !spec) {
    return <div data-merge="inspector" className="grid h-full place-items-center p-4">
      <EmptyState icon={SlidersHorizontal} title="No merge step yet"
        action={onAddOperation ? <Button size="sm" onClick={onAddOperation}>Add a merge step</Button> : undefined}>
        A merge step blends the models wired into it. Add one, then drag lines from the models into it on the canvas.
      </EmptyState>
    </div>
  }

  const isOutput = graph.output === current.id
  const customRules = current.weights.rules?.length ?? 0
  const setMethod = (id: MergeMethodId) => {
    if (id === current.method) return
    const next = MERGE_METHODS[id]
    patch({ method: id, params: methodDefaults(id), inputs: current.inputs.slice(0, next.inputs.max) })
  }

  return <div ref={root} data-merge="inspector" onKeyDown={onKeyDown} className="flex h-full min-h-0 flex-col">
    <header className="space-y-2 border-b border-border/70 px-3 pb-2 pt-3">
      <div className="flex items-center gap-2">
        <span className="grid size-7 shrink-0 place-items-center rounded-md bg-primary/10 text-primary"><OpGlyph method={current.method} /></span>
        <div className="min-w-0 flex-1">
          <input value={name} aria-label="Operation name" spellCheck={false} onChange={(event) => setName(event.target.value)}
            onBlur={() => { const next = name.trim(); if (next && next !== current.label) patch({ label: next }); else setName(current.label) }}
            onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); if (event.key === 'Escape') { setName(current.label); event.currentTarget.blur() } }}
            className="w-full truncate rounded bg-transparent px-1 -mx-1 font-serif text-ui font-semibold outline-none transition-colors hover:bg-accent/50 focus:bg-accent/60 focus-visible:ring-2 focus-visible:ring-ring/50" />
          <p className="truncate text-[11px] text-muted-foreground">{spec.label} · {current.id}</p>
        </div>
        {isOutput
          ? <Badge tone="good" shape="pill">Output</Badge>
          : <Tip label="Make this operation the recipe’s result"><Button variant="outline" size="xs" onClick={() => onChange(setOutput(graph, current.id) as Graph)}>Set as output</Button></Tip>}
      </div>
      <Problems items={mine} />
      <Tabs ariaLabel="Inspector" variant="underline" value={active} onChange={select} className="-mx-3 h-8 gap-3.5"
        items={TABS.map((item) => ({ id: item.id, label: <Tip label={`${item.label}`} keys={`Alt+${item.key}`}><span>{item.label}</span></Tip>, icon: item.icon, badge: item.id === 'rules' && customRules ? customRules : undefined }))} />
    </header>

    <div className="min-h-0 flex-1 overflow-y-auto px-3 py-3">
      {active === 'operation'
        ? <div className="space-y-4">
          <section aria-label="Method" className="space-y-2">
            <h3 className="font-serif text-ui font-semibold">Method</h3>
            <MethodPicker value={current.method} onSelect={setMethod} />
          </section>
          {spec.params.length
            ? <section aria-label="Settings" className="space-y-2">
              <h3 className="font-serif text-ui font-semibold">Settings</h3>
              <ParamsEditor spec={spec} params={current.params} onChange={(params) => patch({ params })} />
            </section>
            : null}
          <section aria-label="Inputs" className="space-y-2">
            <h3 className="font-serif text-ui font-semibold">Inputs</h3>
            <InputsEditor graph={graph} node={current} sources={sources} view={view} onChange={onChange} />
          </section>
        </div>
        : null}

      {active === 'weights'
        ? view
          ? <div data-merge="matrix" className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="min-w-0">
                <h3 className="font-serif text-ui font-semibold">α · {spec.alphaLabel}</h3>
                <p className="text-[11px] text-muted-foreground">Per block and element. Default outside blocks: <span className="tabular-nums">{formatAlpha(current.weights.default)}</span></p>
              </div>
              <PresetsMenu view={view} weights={current.weights} onApply={(weights) => patch({ weights })} />
            </div>
            {customRules
              ? <button type="button" onClick={() => select('rules')} className="flex w-full items-center gap-2 rounded-md border border-primary/30 bg-primary/5 px-2.5 py-1.5 text-left text-[11px] outline-none hover:bg-primary/10 focus-visible:ring-2 focus-visible:ring-ring/50">
                <Regex className="size-3 shrink-0 text-primary" />{customRules} custom {customRules === 1 ? 'rule comes' : 'rules come'} first and override the matrix · <span className="text-primary underline-offset-2 hover:underline">Open Rules</span>
              </button>
              : null}
            {traceOverlay && onOverlay
              ? <div className="flex flex-wrap items-center gap-2 rounded-md border border-primary/30 bg-primary/5 p-2" data-merge="trace-overlay">
                <Activity className="size-3.5 shrink-0 text-primary" />
                <span className="min-w-0 flex-1 truncate text-[11px] font-medium" title={traceOverlay.label}>{traceOverlay.label}</span>
                <div className="w-44"><Segmented label="Matrix display" value={display} onChange={setDisplay} options={[{ value: 'alpha', label: 'α' }, { value: 'split', label: 'Both' }, { value: 'overlay', label: 'Overlay' }]} /></div>
                <Button size="xs" variant="ghost" onClick={() => onOverlay({ analysis: null, metric: null, source: null, trace: null, mask: null, baseline: null })}><EyeOff className="size-3" />Hide</Button>
              </div>
              : analysis && onOverlay
              ? <div className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-background/50 p-2">
                <span className="text-[11px] font-medium text-muted-foreground">Show</span>
                <Select aria-label="Overlay metric" value={metric?.id ?? ''} className="h-7 w-auto text-small" containerClassName="w-auto"
                  onChange={(event) => onOverlay({ analysis: overlay?.analysis ?? null, source: overlay?.source ?? null, ...overlay, metric: (event.target.value || null) as MergeOverlay['metric'] })}>
                  <option value="">Nothing</option>
                  {OVERLAY_METRICS.filter((item) => !item.base || analysis.base).map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
                </Select>
                {metric
                  ? <>
                    <Select aria-label="Overlay model" value={overlayData ? overlay?.source ?? '' : ''} className="h-7 w-auto text-small" containerClassName="w-auto"
                      onChange={(event) => onOverlay({ analysis: overlay?.analysis ?? null, metric: overlay?.metric ?? null, ...overlay, source: event.target.value || null })}>
                      {analysis.members.filter((member) => member !== analysis.anchor).map((member) => <option key={member} value={member}>of {member}</option>)}
                    </Select>
                    <div className="ml-auto w-44"><Segmented label="Matrix display" value={display} onChange={setDisplay} options={[{ value: 'alpha', label: 'α' }, { value: 'split', label: 'Both' }, { value: 'overlay', label: 'Overlay' }]} /></div>
                  </>
                  : null}
              </div>
              : null}
            <MatrixEditor view={view} weights={current.weights} alphaLabel={spec.alphaLabel} alphaRange={spec.alphaRange}
              overlay={overlayData} display={overlayData ? display : 'alpha'} onChange={(weights) => patch({ weights })} />
          </div>
          : <EmptyState icon={Layers} title="No weights yet">Add a model to the experiment so its blocks can be weighted.</EmptyState>
        : null}

      {active === 'rules'
        ? view
          ? <div data-merge="rules"><RulesEditor weights={current.weights} view={view} tensorNames={names} strip={stripped} onChange={(weights) => patch({ weights })} /></div>
          : <EmptyState icon={Regex} title="No rules yet">Add a model to the experiment first.</EmptyState>
        : null}

      {active === 'tensors'
        ? view && tensors?.length
          ? <div data-merge="tensors">
            <TensorInspector tensors={tensors.map((item) => ({ name: item.key, shape: item.shape ?? [], ...(item.quantized ? { dtype: item.quantized } : {}) }))} view={view} weights={current.weights} analysis={analysis}
              onFocus={(block, element) => { select('weights'); onFocusCell?.(block, element) }} />
          </div>
          : <EmptyState icon={ListTree} title={tensors ? 'No tensors' : 'Reading tensors…'}>
            {tensors ? 'The base model has no tensors to list.' : 'The list appears once the first model has been read.'}
          </EmptyState>
        : null}
    </div>
  </div>
}

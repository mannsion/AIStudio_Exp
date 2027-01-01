import { useQuery } from '@tanstack/react-query'
import { Plus } from 'lucide-react'
import { type RefObject, useEffect, useMemo, useRef, useState } from 'react'
import { Resizer } from '~/components/dock/resizer'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Select } from '~/components/ui/select'
import { cn } from '~/lib/utils'
import type { ComponentRecipe, LoraMergeMethodId, MergeCompareResult, MergeMethodId, MergeRecipe, MergeSource } from '~/plugins/model-studio/contracts/merge'
import { addOperation, toGraph, validateGraph } from '~/plugins/model-studio/domain/merge/graph'
import { LORA_MERGE_METHODS } from '~/plugins/model-studio/domain/merge/methods'
import { emptyWeights } from '~/plugins/model-studio/domain/merge/matrix'
import { type MergeExperimentView, mergeAnalysisResultQuery } from './api'
import { PanelHead, ParamRows } from './components-card'
import { type GraphCanvasApi, GraphCanvas } from './graph-canvas'
import { architectureViews, useRecipeEditor, useViewPatch } from './hooks'
import { IngredientsStrip } from './ingredients'
import { MatrixEditor } from './matrix-editor'
import { type InspectorTab, NodeInspector } from './node-inspector'
import { useTraceOverlay } from './trace-overlay'
import { INSPECTOR_HEIGHT, INSPECTOR_WIDTH, useCanvasViewport, useInspectorHeight, useInspectorTab, useInspectorWidth } from './state'

type Graph = Extract<ComponentRecipe, { mode: 'graph' }>

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))

type Layout = 'wide' | 'mid' | 'narrow'
/** Three panes from 1280 px, the inspector under the canvas from 1024, stacked below; changes state only when the layout changes. */
function useLayout(): [RefObject<HTMLDivElement | null>, Layout] {
  const ref = useRef<HTMLDivElement>(null)
  const [layout, setLayout] = useState<Layout>('wide')
  useEffect(() => {
    const element = ref.current
    if (!element) return
    const read = (width: number) => setLayout(width >= 1280 ? 'wide' : width >= 1024 ? 'mid' : 'narrow')
    read(element.clientWidth)
    const observer = new ResizeObserver((entries) => read(entries[0]!.contentRect.width))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return [ref, layout]
}

/** A LoRA experiment has no graph: one method over its LoRAs, with the weights it is applied with. */
function LoraMergePanel({ view }: { view: MergeExperimentView }) {
  const experiment = view.experiment
  const editor = useRecipeEditor(experiment.id)
  const views = useMemo(() => architectureViews(experiment.architecture, experiment.blocks), [experiment.architecture, experiment.blocks])
  const recipe = editor.recipe
  const lora = recipe?.lora ?? null
  const loras = experiment.sources.filter((source) => source.feeds === 'lora')
  if (!recipe || !lora) return <div className="grid flex-1 place-items-center p-6"><EmptyState title="Add the LoRAs to merge">Pick two or more LoRAs above. The method and the weights show up here.</EmptyState></div>
  const spec = LORA_MERGE_METHODS[lora.method]
  const set = (change: Partial<NonNullable<MergeRecipe['lora']>>, label?: string) => editor.update((current) => current.lora ? { ...current, lora: { ...current.lora, ...change } } : current, label)
  const matrixView = views.model ?? null
  return <div className="grid min-h-0 flex-1 gap-4 overflow-y-auto p-4 xl:grid-cols-[22rem_minmax(0,1fr)]">
    <section className="space-y-3" data-merge="inspector">
      <PanelHead title="Method" hint="How the LoRAs are combined." />
      <Select aria-label="LoRA merge method" value={lora.method} className="h-8" data-merge="method"
        onChange={(event) => {
          const next = LORA_MERGE_METHODS[event.target.value as LoraMergeMethodId]
          set({ method: next.id, params: Object.fromEntries(next.params.map((param) => [param.name, param.default])), base: next.needsBase ? lora.base ?? loras[0]?.id ?? null : null, weights: matrixView ? emptyWeights(matrixView, next.alphaDefault) : lora.weights })
        }}>
        {Object.values(LORA_MERGE_METHODS).map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
      </Select>
      <p className="text-small text-muted-foreground">{spec.description}</p>
      {spec.needsBase
        ? <Select aria-label="Base LoRA" value={lora.base ?? ''} className="h-8" onChange={(event) => set({ base: event.target.value || null })}>
          <option value="">Choose the base</option>
          {loras.map((source) => <option key={source.id} value={source.id}>{source.id} · {source.name}</option>)}
        </Select>
        : null}
      <ParamRows spec={spec} params={lora.params} onChange={(params) => set({ params }, 'params')} />
    </section>
    <section className="min-w-0 space-y-3" data-merge="matrix">
      <PanelHead title="Weights" hint={`How strongly the method applies at each block and element (${spec.alphaLabel}).`} />
      {matrixView
        ? <MatrixEditor view={matrixView} weights={lora.weights} alphaLabel={spec.alphaLabel} alphaRange={spec.alphaRange} onChange={(weights) => set({ weights }, 'weights')} />
        : null}
    </section>
  </div>
}

/**
 * The Build tab: the ingredients strip over the recipe graph canvas and its inspector. Three panes from 1280 px (the
 * inspector's width is dragged and remembered), the inspector under the canvas from 1024, everything stacked below that.
 * The recipe is edited through the shared recipe editor, so every change is undoable and saved a moment later; a recipe that
 * is one merge shows as a one-operation graph and is saved as a graph once the canvas changes it.
 */
export function BuildTab({ view, staged = null, onAdd, onRemove, onReplace, onOpenCard, onAddOperation: onPickOperation, readOnly = false }: {
  view: MergeExperimentView
  /** The recipe as Bit is performing the agent's changes; when given, the canvas shows it instead of the working recipe. */
  staged?: MergeRecipe | null
  onAdd: (feeds: 'model' | 'lora') => void
  onRemove: (source: string) => void
  /** Puts another model behind a source's letter (the page opens the picker). */
  onReplace: (source: MergeSource) => void
  onOpenCard: (source: MergeSource) => void
  /** The inspector's "Add an operation" (the page opens the palette on the methods). */
  onAddOperation?: () => void
  /** The agent is working: the canvas shows but does not take edits. */
  readOnly?: boolean
}) {
  const experiment = view.experiment
  const editor = useRecipeEditor(experiment.id)
  const patch = useViewPatch(experiment.id)
  const [rootRef, layout] = useLayout()
  const [width, setWidth] = useInspectorWidth()
  const [height, setHeight] = useInspectorHeight()
  const [inspectorTab, setInspectorTab] = useInspectorTab(experiment.id)
  const [viewport, setViewport] = useCanvasViewport(experiment.id)
  const canvasApi = useRef<GraphCanvasApi>(null)
  const paneWidth = useRef(width)
  const paneHeight = useRef(height)
  const pane = useRef<HTMLElement>(null)
  useEffect(() => { paneWidth.current = width }, [width])
  useEffect(() => { paneHeight.current = height }, [height])

  // the F key (the page sends it as a command) fits the canvas
  useEffect(() => {
    const onCommand = (event: Event) => {
      if ((event as CustomEvent<{ command?: string }>).detail?.command !== 'fit' || !canvasApi.current) return
      canvasApi.current.fit()
      event.preventDefault()
    }
    window.addEventListener('merge:command', onCommand)
    return () => window.removeEventListener('merge:command', onCommand)
  }, [])

  const views = useMemo(() => architectureViews(experiment.architecture, experiment.blocks), [experiment.architecture, experiment.blocks])
  const recipe = staged ?? editor.recipe
  const lora = experiment.mergeKind === 'lora'
  const graph = useMemo<Graph | null>(() => {
    if (lora || !recipe) return null
    try { return toGraph(recipe.model, experiment.sources) as Graph } catch { return null }
  }, [lora, recipe?.model, experiment.sources]) // eslint-disable-line react-hooks/exhaustive-deps
  const problems = useMemo(() => graph ? validateGraph(graph, experiment.sources) : [], [graph, experiment.sources])
  const wired = useMemo(() => graph ? new Set(graph.nodes.flatMap((node) => [node.base, ...node.inputs.map((input) => input.ref)]).filter((ref): ref is string => Boolean(ref))) : null, [graph])
  // with nothing picked the result step is in focus, so the settings panel is never an empty box
  const node = graph?.nodes.find((item) => item.id === editor.selected)
    ?? (graph && 'output' in graph ? graph.nodes.find((item) => item.id === graph.output) : undefined) ?? graph?.nodes.at(-1) ?? null
  const candidate = experiment.candidates.find((item) => item.id === experiment.view.candidate)

  const overlay = experiment.view.overlay
  const result = useQuery({ ...mergeAnalysisResultQuery(experiment.id, overlay?.analysis ?? ''), enabled: Boolean(overlay?.analysis) })
  const analysis: MergeCompareResult | null = result.data?.kind === 'compare' ? result.data : null
  const traceOverlay = useTraceOverlay(experiment, view.renders, views.model ?? null)

  const setGraph = (next: Graph) => editor.update((current) => ({ ...current, model: next }), 'graph')
  const onAddOperation = (method: MergeMethodId, at: { x: number; y: number }) => {
    if (!graph) return
    const added = addOperation(graph, method, views.model ?? null, at)
    setGraph(added.graph as Graph)
    editor.select(added.id)
  }

  const noSources = !experiment.sources.some((source) => source.feeds === 'model')
  const canvas = graph
    ? <GraphCanvas graph={graph} sources={experiment.sources} view={views.model ?? null} selected={node?.id ?? null} problems={problems} readOnly={readOnly}
      outputStatus={candidate ? `${candidate.name} · ${candidate.status}` : undefined} apiRef={canvasApi} viewport={viewport} onViewport={setViewport}
      onSelect={editor.select} onChange={setGraph} onAddOperation={onAddOperation} />
    : null
  const inspector = graph
    ? <NodeInspector graph={graph} node={node} sources={experiment.sources} view={views.model ?? null} tensors={view.tensors?.model ?? []} analysis={analysis} traceOverlay={traceOverlay} problems={problems}
      tab={inspectorTab as InspectorTab} onTab={setInspectorTab} overlay={overlay ?? null} onOverlay={(next) => patch({ overlay: next })} onAddOperation={onPickOperation} onChange={setGraph} />
    : null

  return <div ref={rootRef} className={cn('flex min-h-0 flex-1 flex-col', layout === 'narrow' && 'overflow-y-auto')}>
    <IngredientsStrip experiment={experiment} wiredIds={wired} mergeInfo={view.mergeInfo} readOnly={readOnly} onReplace={onReplace}
      onAdd={() => onAdd(lora ? 'lora' : 'model')} onRemove={onRemove} onOpenCard={onOpenCard} />
    {lora ? <LoraMergePanel view={view} />
      : noSources
        ? <div className="grid flex-1 place-items-center p-6">
          <EmptyState title="Start with a model" action={<Button onClick={() => onAdd('model')}><Plus className="size-4" />Add a model</Button>}>
            The first model decides the architecture and its blocks. Add a second to blend with it, then wire them on the canvas.
          </EmptyState>
        </div>
        : layout === 'wide'
          ? <div className="flex min-h-0 flex-1">
            <div className="relative min-h-0 min-w-0 flex-1">{canvas}</div>
            <Resizer orientation="x" className="bg-border/60" onDelta={(delta) => {
              paneWidth.current = clamp(paneWidth.current - delta, INSPECTOR_WIDTH.min, INSPECTOR_WIDTH.max)
              if (pane.current) pane.current.style.width = `${paneWidth.current}px`
            }} onEnd={() => setWidth(paneWidth.current)} />
            <aside ref={pane} aria-label="Inspector" className="min-h-0 shrink-0 overflow-y-auto bg-card/40" style={{ width }}>{inspector}</aside>
          </div>
          : layout === 'mid'
            ? <div className="flex min-h-0 flex-1 flex-col">
              <div className="relative min-h-48 flex-1">{canvas}</div>
              <Resizer orientation="y" className="bg-border/60" onDelta={(delta) => {
                paneHeight.current = clamp(paneHeight.current - delta, INSPECTOR_HEIGHT.min, INSPECTOR_HEIGHT.max)
                if (pane.current) pane.current.style.height = `${paneHeight.current}px`
              }} onEnd={() => setHeight(paneHeight.current)} />
              <aside ref={pane} aria-label="Inspector" className="shrink-0 overflow-y-auto border-t border-border bg-card/40" style={{ height }}>{inspector}</aside>
            </div>
            : <>
              <div className="relative h-[26rem] shrink-0 border-b border-border">{canvas}</div>
              <aside aria-label="Inspector" className="bg-card/40">{inspector}</aside>
            </>}
  </div>
}

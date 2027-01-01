import { type QueryClient, useQuery, useQueryClient } from '@tanstack/react-query'
import type { MergeMethodSpec } from '../../domain/merge/methods'
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { errorMessage } from '~/lib/format'
import { withTabSession } from '~/lib/session/tab-session'
import type {
  ComponentRecipe, MergeAnalysisSpec, MergeArchitectureId, MergeCandidate, MergeCandidateOrigin, MergeComponent, MergeExperiment, MergePreset, MergeRecipe, MergeRender, MergeSaveForm, MergeSweepSpec,
  MergeTab, MergeTestColumn, MergeTestPrompt, MergeWeights, MergeMethodId } from '~/plugins/model-studio/contracts/merge'
import { architectureView } from '~/plugins/model-studio/domain/merge/architectures'
import { emptyWeights } from '~/plugins/model-studio/domain/merge/matrix'
import { type MERGE_METHODS, methodDefaults } from '~/plugins/model-studio/domain/merge/methods'
import { useWorkspaceStoreId } from '../library/hooks'
import {
  addMergeSource, cancelMergeAnalysis, cancelMergeRender, createMergeExperiment, deleteMergeAnalysis, deleteMergeCandidate, deleteMergeExperiment, deleteMergePreset, deleteMergeRenders, dropMergeCandidates,
  exportMergeCandidate, forkMergeCandidate, importMergeRecipe, mergeCandidate, mergeExperimentQuery, mergeLibraryQuery, mergePresetsQuery, mergeResidencyQuery, removeMergeSource, replaceMergeSource, renameMergeCandidate,
  renameMergeExperiment, renderMergeTests, saveMergeCandidate, saveMergePreset, setCurrentMergeExperiment, setMergeTests, setMergeView, startMergeAnalysis, sweepMerge, updateMergeRecipe,
} from './api'
import { traceMergeRender } from './api-trace'

export type { MergeExperimentView } from './api'

/** The pieces of the Merge Exp page that are read from the domain: one method, one architecture view. */
/** A method of either catalog (model merges, LoRA merges): the editor shows both alike. */
export type MergeMethod = MergeMethodSpec<string>
export type MergeView = ReturnType<typeof architectureView>
export type MergedComponent = Extract<ComponentRecipe, { mode: 'merge' }>

const busy = (data: { experiment: MergeExperiment; renders: readonly MergeRender[] } | undefined) =>
  Boolean(data?.experiment.candidates.some((item) => item.status === 'queued' || item.status === 'merging') || data?.renders.some((item) => item.status === 'queued' || item.status === 'running')
    || data?.experiment.analyses?.some((item) => item.status === 'queued' || item.status === 'running') || data?.experiment.plots?.some((item) => item.status === 'running')
    || data?.experiment.optimizations?.some((item) => item.status === 'running' || item.status === 'stopping'))

export function useMergeLibrary() {
  return useQuery({ ...mergeLibraryQuery, enabled: Boolean(useWorkspaceStoreId()) })
}

/** An experiment with its renders and the RAM state; refetched while it merges or renders (progress), else by events. */
export function useMergeExperiment(id: string) {
  const ready = Boolean(useWorkspaceStoreId())
  return useQuery({ ...mergeExperimentQuery(id), enabled: Boolean(id) && ready, refetchInterval: (query) => busy(query.state.data) ? 1500 : false })
}

/** The merge engine's RAM, read now and then (the engine drops entries by itself when ComfyUI needs the memory). */
export function useMergeResidency() {
  return useQuery({ ...mergeResidencyQuery, enabled: Boolean(useWorkspaceStoreId()), refetchInterval: 5000 })
}

/** The kept weights maps (presets) of the user, newest last. */
export function useMergePresets(): MergePreset[] {
  const query = useQuery({ ...mergePresetsQuery, enabled: Boolean(useWorkspaceStoreId()) })
  return useMemo(() => {
    const data = query.data as MergePreset[] | { presets?: MergePreset[] } | undefined
    return Array.isArray(data) ? data : data?.presets ?? []
  }, [query.data])
}

/** After a change: every query of Merge Exp is refetched (the library, the open experiment, the RAM state, source listings). */
export function refreshMerge(queryClient: QueryClient) {
  void queryClient.invalidateQueries({ predicate: (query) => String(query.queryKey[0]).startsWith('merge') })
}

/** The server functions of one experiment, each refreshing what shows it. Recipe and test edits are not here: they save from drafts. */
export function useMergeActions(id: string) {
  const queryClient = useQueryClient()
  return useMemo(() => {
    const done = <T,>(work: Promise<T>): Promise<T> => work.finally(() => refreshMerge(queryClient))
    return {
      create: (name: string, mergeKind: 'model' | 'lora', architecture: MergeArchitectureId | null = null) => done(createMergeExperiment({ data: { name, mergeKind, architecture } })),
      rename: (name: string) => done(renameMergeExperiment({ data: { id, name } })),
      remove: (experiment: string) => done(deleteMergeExperiment({ data: { id: experiment } })),
      setCurrent: (experiment: string) => setCurrentMergeExperiment({ data: { id: experiment } }),
      addSource: (record: string, feeds: 'model' | 'text_encoder' | 'vae' | 'lora') => done(addMergeSource({ data: { id, record, feeds } })),
      removeSource: (source: string) => done(removeMergeSource({ data: { id, source } })),
      replaceSource: (source: string, record: string) => done(replaceMergeSource({ data: { id, source, record } })),
      mergeNow: (name?: string, lineage?: { parent?: string | null; origin?: MergeCandidateOrigin }) =>
        done(mergeCandidate({ data: { id, ...(name ? { name } : {}), ...(lineage?.parent !== undefined ? { parent: lineage.parent } : {}), ...(lineage?.origin ? { origin: lineage.origin } : {}) } })),
      sweep: (sweep: MergeSweepSpec, render: boolean) => done(sweepMerge({ data: { id, sweep, render } })),
      deleteCandidate: (candidate: string) => done(deleteMergeCandidate({ data: { id, candidate } })),
      renameCandidate: (candidate: string, name: string) => done(renameMergeCandidate({ data: { id, candidate, name } })),
      /** Starts a new line from a candidate: the working recipe becomes its recipe and it is the candidate in view. */
      fork: (candidate: string) => done(forkMergeCandidate({ data: { id, candidate } })),
      /** Reads a recipe export into this experiment (it adds the sources the text names when the library has them). */
      importRecipe: (text: string) => done(importMergeRecipe({ data: { id, text } })),
      exportCandidate: (candidate: string) => exportMergeCandidate({ data: { id, candidate } }),
      /** Drops candidates from RAM: the ones named, or all of an experiment's. */
      drop: (options: { experiment?: string; candidates?: string[]; all?: boolean }) =>
        done(dropMergeCandidates({ data: { id: options.experiment ?? id, ...(options.candidates ? { candidates: options.candidates } : {}), ...(options.all ? { all: true } : {}) } })),
      renderTests: (columns: MergeTestColumn[], prompts: MergeTestPrompt[]) => done(renderMergeTests({ data: { id, columns, prompts: prompts.map((prompt) => prompt.id) } })),
      /** Queues every render the experiment's own columns and prompts are missing. */
      renderMissing: () => done(renderMergeTests({ data: { id } })),
      cancelRender: (render: string) => done(cancelMergeRender({ data: { id, render } })),
      deleteRenders: (renders: string[]) => done(deleteMergeRenders({ data: { id, renders } })),
      traceRender: (render: string) => done(traceMergeRender({ data: { id, render } })),
      startAnalysis: (spec: MergeAnalysisSpec, name?: string) => done(startMergeAnalysis({ data: { id, ...(name ? { name } : {}), spec } })),
      cancelAnalysis: (analysis: string) => done(cancelMergeAnalysis({ data: { id, analysis } })),
      deleteAnalysis: (analysis: string) => done(deleteMergeAnalysis({ data: { id, analysis } })),
      savePreset: (name: string, architecture: MergeArchitectureId, component: MergeComponent, weights: MergeWeights) => done(saveMergePreset({ data: { name, architecture, component, weights } })),
      deletePreset: (preset: string) => done(deleteMergePreset({ data: { preset } })),
      save: (form: MergeSaveForm) => done(saveMergeCandidate({ data: { id, form } })),
      setView: (view: MergeExperiment['view']) => done(setMergeView({ data: { id, view } })),
    }
  }, [id, queryClient])
}

/** A test render's picture (a thumbnail of `thumb` pixels when given). */
export const mergeRenderUrl = (experiment: string, render: string, thumb?: number) =>
  withTabSession(`/api/studio/merge/${encodeURIComponent(experiment)}/renders/${encodeURIComponent(render)}${thumb ? `?thumb=${thumb}` : ''}`)

/** A library model's preview picture (404 when Weightroom has none: the card then draws its letter tile). */
export { mergeModelPreviewUrl } from './api'

/** Saves the recipe (a draft's saver). */
export const saveRecipe = (id: string, recipe: MergeRecipe) => updateMergeRecipe({ data: { id, recipe } })
/** Saves the test prompts, setup and columns (a draft's saver). */
export const saveTests = (id: string, tests: MergeExperiment['tests']) => setMergeTests({ data: { id, prompts: tests.prompts, setup: tests.setup, columns: tests.columns } })

/**
 * A value edited at once and saved a moment later: edits show immediately, the save follows `delay` ms after the last one
 * (`flush` sends it now, before an action that reads it from the server), and the server's value is taken back whenever no
 * edit is waiting or on its way. Leaving the page sends a waiting edit.
 */
export function useDraft<T>(server: T, save: (value: T) => Promise<unknown>, delay = 400) {
  const [value, setValue] = useState(server)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const latest = useRef(value)
  const dirty = useRef(false)
  const flying = useRef(0)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const saver = useRef(save)
  saver.current = save

  useEffect(() => {
    if (dirty.current || flying.current > 0) return
    latest.current = server
    setValue(server)
  }, [server])

  const flush = useCallback(async () => {
    if (timer.current !== null) { clearTimeout(timer.current); timer.current = null }
    if (!dirty.current) return
    dirty.current = false
    flying.current += 1
    setSaving(true)
    try {
      await saver.current(latest.current)
      setError(null)
    } catch (cause) {
      setError(errorMessage(cause))
    } finally {
      flying.current -= 1
      if (flying.current === 0) setSaving(false)
    }
  }, [])

  const update = useCallback((next: T | ((current: T) => T)) => {
    const resolved = typeof next === 'function' ? (next as (current: T) => T)(latest.current) : next
    latest.current = resolved
    dirty.current = true
    setValue(resolved)
    if (timer.current !== null) clearTimeout(timer.current)
    timer.current = setTimeout(() => { timer.current = null; void flush() }, delay)
  }, [delay, flush])

  useEffect(() => () => { void flush() }, [flush])
  return { value, update, flush, saving, error }
}

// ---- The page's view state kept with the experiment ----------------------------------------

const viewTimers = new Map<string, ReturnType<typeof setTimeout>>()
const viewPending = new Map<string, Partial<MergeExperiment['view']>>()

type ExperimentData = { experiment: MergeExperiment; renders: MergeRender[] }

/**
 * Changes part of `experiment.view` (the open tab, the selected operation, the candidate in view, the overlay): every reader of
 * the experiment query sees it at once, and one save follows the last change. Parts changed together or one after the other
 * are merged over the newest view, so two panels never undo each other's choice.
 */
export function patchView(queryClient: QueryClient, id: string, patch: Partial<MergeExperiment['view']>): void {
  const key = ['merge-experiment', id]
  queryClient.setQueryData<ExperimentData | undefined>(key, (old) => old ? { ...old, experiment: { ...old.experiment, view: { ...old.experiment.view, ...patch } } } : old)
  viewPending.set(id, { ...viewPending.get(id), ...patch })
  const waiting = viewTimers.get(id)
  if (waiting) clearTimeout(waiting)
  viewTimers.set(id, setTimeout(() => {
    viewTimers.delete(id)
    const pending = viewPending.get(id)
    viewPending.delete(id)
    const latest = queryClient.getQueryData<ExperimentData>(key)?.experiment.view
    if (!pending || !latest) return
    void setMergeView({ data: { id, view: { ...latest, ...pending } } }).catch(() => undefined)
  }, 250))
}

/** `patchView` bound to a query client and an experiment, stable. */
export function useViewPatch(id: string) {
  const queryClient = useQueryClient()
  return useCallback((patch: Partial<MergeExperiment['view']>) => patchView(queryClient, id, patch), [queryClient, id])
}

/** The open tab of the experiment (remembered with it) and its setter. */
export function useMergeTab(id: string): [MergeTab, (tab: MergeTab) => void] {
  const query = useQuery({ ...mergeExperimentQuery(id), enabled: false })
  const patch = useViewPatch(id)
  const tab = query.data?.experiment.view.tab ?? 'build'
  return [tab, useCallback((next: MergeTab) => patch({ tab: next }), [patch])]
}

// ---- The recipe editor: one working recipe per experiment, with undo ------------------------

const HISTORY_MAX = 100
/** Edits with the same label within this many ms (a slider drag, typing) are one step of history. */
const COALESCE_MS = 700
const SAVE_DELAY_MS = 400

type EditorSnapshot = { recipe: MergeRecipe | null; canUndo: boolean; canRedo: boolean; saving: boolean; error: string | null }

/**
 * The working recipe of one experiment, shared by every tab (a module-level store, so switching tabs loses no history):
 * edits show at once and are saved a moment after the last; undo and redo walk the last 100 steps. The server's recipe is taken
 * in whenever no edit is waiting (the agent or the plot builder changed it elsewhere).
 */
class RecipeStore {
  private snap: EditorSnapshot = { recipe: null, canUndo: false, canRedo: false, saving: false, error: null }
  private past: MergeRecipe[] = []
  private future: MergeRecipe[] = []
  private listeners = new Set<() => void>()
  private dirty = false
  private flying = 0
  private timer: ReturnType<typeof setTimeout> | null = null
  private lastLabel = ''
  private lastAt = 0
  private seeded = false
  private serverText = ''
  constructor(private readonly id: string) {}

  subscribe = (listener: () => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener) } }
  get = () => this.snap
  private emit(patch: Partial<EditorSnapshot>) {
    this.snap = { ...this.snap, ...patch }
    for (const listener of [...this.listeners]) listener()
  }

  /** The server's recipe: the first one seeds the store at once (no re-render needed), later ones replace the draft when nothing is waiting. */
  sync = (server: MergeRecipe | null) => {
    if (this.dirty || this.flying > 0) return
    const text = server ? JSON.stringify(server) : ''
    if (this.seeded && text === this.serverText) return
    this.serverText = text
    if (!this.seeded) { this.seeded = true; this.snap = { ...this.snap, recipe: server }; return }
    this.emit({ recipe: server })
  }

  /** Seeds the first render, before any effect ran. */
  seed = (server: MergeRecipe | null) => { if (!this.seeded && server) this.sync(server) }

  update = (change: (recipe: MergeRecipe) => MergeRecipe, label?: string) => {
    const current = this.snap.recipe
    if (!current) return
    const next = change(current)
    if (next === current) return
    const now = Date.now()
    if (!(label && label === this.lastLabel && now - this.lastAt < COALESCE_MS && this.past.length)) {
      this.past.push(current)
      if (this.past.length > HISTORY_MAX) this.past.shift()
    }
    this.future = []
    this.lastLabel = label ?? ''
    this.lastAt = now
    this.change(next)
  }

  undo = () => {
    const current = this.snap.recipe
    const previous = this.past.pop()
    if (!current || !previous) return
    this.future.push(current)
    this.lastLabel = ''
    this.change(previous)
  }

  redo = () => {
    const current = this.snap.recipe
    const next = this.future.pop()
    if (!current || !next) return
    this.past.push(current)
    this.lastLabel = ''
    this.change(next)
  }

  private change(recipe: MergeRecipe) {
    this.dirty = true
    this.emit({ recipe, canUndo: this.past.length > 0, canRedo: this.future.length > 0 })
    if (this.timer !== null) clearTimeout(this.timer)
    this.timer = setTimeout(() => { this.timer = null; void this.flush() }, SAVE_DELAY_MS)
  }

  /** Sends a waiting edit now (before an action that reads the recipe from the server). */
  flush = async () => {
    if (this.timer !== null) { clearTimeout(this.timer); this.timer = null }
    if (!this.dirty || !this.snap.recipe) return
    this.dirty = false
    this.flying += 1
    this.emit({ saving: true })
    try {
      await saveRecipe(this.id, this.snap.recipe)
      this.emit({ error: null })
    } catch (cause) {
      this.emit({ error: errorMessage(cause) })
    } finally {
      this.flying -= 1
      if (this.flying === 0) this.emit({ saving: false })
    }
  }
}

const editors = new Map<string, RecipeStore>()
const editorOf = (id: string): RecipeStore => {
  let store = editors.get(id)
  if (!store) { store = new RecipeStore(id); editors.set(id, store) }
  return store
}

/** Sends a waiting edit and forgets the experiment's history (the page leaving the experiment). */
export function releaseRecipeEditor(id: string): void {
  const store = editors.get(id)
  editors.delete(id)
  void store?.flush()
}

export type RecipeEditor = {
  recipe: MergeRecipe | null
  /** Changes the working recipe; edits with the same `label` close together are one step of undo. */
  update: (change: (recipe: MergeRecipe) => MergeRecipe, label?: string) => void
  undo: () => void
  redo: () => void
  canUndo: boolean
  canRedo: boolean
  /** The selected graph operation (remembered with the experiment as `view.node`). */
  selected: string | null
  select: (id: string | null) => void
  flush: () => Promise<void>
  saving: boolean
  error: string | null
}

/** The working recipe of an experiment: the one way every tab changes it (debounced save, 100 steps of undo, the selected operation). */
export function useRecipeEditor(experimentId: string): RecipeEditor {
  const store = editorOf(experimentId)
  const query = useMergeExperiment(experimentId)
  const server = query.data?.experiment.recipe ?? null
  store.seed(server)
  useEffect(() => { store.sync(server) }, [store, server])
  const snap = useSyncExternalStore(store.subscribe, store.get, store.get)
  const patch = useViewPatch(experimentId)
  const select = useCallback((id: string | null) => patch({ node: id }), [patch])
  return {
    recipe: snap.recipe, update: store.update, undo: store.undo, redo: store.redo, canUndo: snap.canUndo, canRedo: snap.canRedo,
    selected: query.data?.experiment.view.node ?? null, select, flush: store.flush, saving: snap.saving, error: snap.error,
  }
}

// ---- What the engine is doing -------------------------------------------------------------

export type EngineStatus = { state: 'idle' | 'merging' | 'rendering' | 'analyzing' | 'optimizing'; label: string; fraction: number | null }

/** One line for the header chip: the merge in progress with its percent, else the renders left, the analysis, the optimizer run. */
export function engineStatus(experiment: MergeExperiment, renders: readonly MergeRender[]): EngineStatus {
  const merging = experiment.candidates.find((item) => item.status === 'merging') ?? experiment.candidates.find((item) => item.status === 'queued')
  if (merging) {
    const fraction = merging.status === 'merging' && merging.progress && merging.progress.max > 0 ? merging.progress.value / merging.progress.max : null
    return { state: 'merging', label: `${merging.status === 'merging' ? 'merging' : 'queued'} ${merging.name}${fraction === null ? '' : ` ${Math.round(fraction * 100)}%`}`, fraction }
  }
  const optimizing = experiment.optimizations?.find((item) => item.status === 'running' || item.status === 'stopping')
  if (optimizing) {
    const done = optimizing.trials.filter((trial) => trial.status === 'done' || trial.status === 'failed').length
    return { state: 'optimizing', label: `optimizing ${done}/${optimizing.budget}`, fraction: optimizing.budget > 0 ? done / optimizing.budget : null }
  }
  const rendering = renders.filter((item) => item.status === 'running' || item.status === 'queued')
  if (rendering.length) {
    const running = rendering.find((item) => item.status === 'running')
    const fraction = running?.progress && running.progress.max > 0 ? running.progress.value / running.progress.max : null
    return { state: 'rendering', label: `rendering ${rendering.length} ${rendering.length === 1 ? 'picture' : 'pictures'}${fraction === null ? '' : ` ${Math.round(fraction * 100)}%`}`, fraction }
  }
  const analysing = experiment.analyses?.find((item) => item.status === 'running' || item.status === 'queued')
  if (analysing) {
    const fraction = analysing.progress && analysing.progress.max > 0 ? analysing.progress.value / analysing.progress.max : null
    return { state: 'analyzing', label: `analyzing ${analysing.name}${fraction === null ? '' : ` ${Math.round(fraction * 100)}%`}`, fraction }
  }
  return { state: 'idle', label: 'engine idle', fraction: null }
}

/** The architecture view of each component of an experiment (the grid of blocks and elements α is painted on). */
export function architectureViews(architecture: MergeArchitectureId | null, blocks: MergeExperiment['blocks']): Partial<Record<MergeComponent, MergeView>> {
  const out: Partial<Record<MergeComponent, MergeView>> = {}
  if (architecture) for (const component of ['model', 'text_encoder', 'vae'] as const) out[component] = architectureView(architecture, component, blocks[component] ?? [])
  return out
}

// ---- Recipe edits (pure) ------------------------------------------------------------------

export const isMerge = (component: ComponentRecipe): component is MergedComponent => component.mode === 'merge'

/** Average and consensus methods read each input's weight; the others use α alone. */
export const usesInputWeights = (spec: MergeMethod) => spec.group === 'average' || spec.group === 'consensus'

/** The sources that can feed a component: its own files, or (a checkpoint holds all three) the model files. */
export function componentPool(experiment: MergeExperiment, component: MergeComponent): string[] {
  const checkpoint = experiment.architecture === 'sdxl'
  return experiment.sources.filter((source) => checkpoint ? source.feeds === 'model' : source.feeds === component).map((source) => source.id)
}

/**
 * Puts a merged component's sources in the shape its method needs: a base only when the method takes one (a source that is
 * not an input), at least the minimum inputs (filled from unused sources), at most the maximum, nothing the experiment lost.
 */
export function reshape(component: MergedComponent, spec: MergeMethod, ids: readonly string[]): MergedComponent {
  const known = new Set(ids)
  const inputs = component.inputs.filter((input, index, all) => known.has(input.source) && all.findIndex((other) => other.source === input.source) === index)
  let base = spec.needsBase && component.base && known.has(component.base) ? component.base : null
  let kept = inputs.filter((input) => input.source !== base)
  if (spec.needsBase && !base) {
    base = ids.find((id) => !kept.some((input) => input.source === id)) ?? kept.pop()?.source ?? null
    kept = kept.filter((input) => input.source !== base)
  }
  for (const id of ids) {
    if (kept.length >= spec.inputs.min) break
    if (id !== base && !kept.some((input) => input.source === id)) kept.push({ source: id, weight: 1 })
  }
  return { ...component, base, inputs: kept.slice(0, spec.inputs.max) }
}

export type SourceRole = 'base' | 'input' | 'off'

/** A source's place in a merged component. */
export function roleOf(component: MergedComponent, source: string): SourceRole {
  return component.base === source ? 'base' : component.inputs.some((input) => input.source === source) ? 'input' : 'off'
}

/** Gives a source a role (the old base becomes an input when a new one takes its place), then reshapes. */
export function withRole(component: MergedComponent, spec: MergeMethod, ids: readonly string[], source: string, role: SourceRole): MergedComponent {
  const previous = component.inputs.find((input) => input.source === source)
  let inputs = component.inputs.filter((input) => input.source !== source)
  let base = component.base === source ? null : component.base
  if (role === 'base') {
    if (base && base !== source) inputs = [...inputs, { source: base, weight: 1 }]
    base = source
  }
  if (role === 'input') inputs = [...inputs, { source, weight: previous?.weight ?? 1 }]
  return reshape({ ...component, base, inputs }, spec, ids)
}

/** Whether every α of the weights is the one value (an untouched flat start). */
const flat = (weights: MergeWeights, value: number) => weights.default === value && Object.values(weights.matrix).every((row) => Object.values(row).every((cell) => cell === value))

/** Switches a merged component to another method: its defaults, its sources reshaped, a flat α moved to the new method's default. */
export function withMethod(component: MergedComponent, spec: MergeMethod, previous: MergeMethod | null, ids: readonly string[]): MergedComponent {
  const moved = previous && flat(component.weights, previous.alphaDefault)
    ? { default: spec.alphaDefault, matrix: Object.fromEntries(Object.entries(component.weights.matrix).map(([block, row]) => [block, Object.fromEntries(Object.keys(row).map((element) => [element, spec.alphaDefault]))])) }
    : component.weights
  const method = spec.id as MergeMethodId
  return reshape({ ...component, method, params: methodDefaults(method), weights: moved }, spec, ids)
}

/** A component newly set to merge: the method's defaults over the first sources, flat at the method's α. */
export function newMerge(spec: MergeMethod, ids: readonly string[], view: MergeView | null): MergedComponent {
  const weights = view ? emptyWeights(view, spec.alphaDefault) : { default: spec.alphaDefault, matrix: {} }
  const method = spec.id as MergeMethodId
  return reshape({ mode: 'merge', method, base: null, inputs: [], params: methodDefaults(method), weights }, spec, ids)
}

/** The range α is edited in: a share runs 0 to 1, a strength (λ) up to 2. */
export const alphaRange = (spec: MergeMethod) => spec.group === 'difference' || spec.group === 'consensus' ? { min: 0, max: 2 } : { min: 0, max: 1 }

// ---- Estimates and summaries --------------------------------------------------------------

const bytesPer = (precision: string | null, quantized: string | null) => quantized || /fp8|int8|nvfp4|q[2-8]/i.test(precision ?? '') ? 1 : /32/.test(precision ?? '') ? 4 : 2
const dtypeBytes = { bf16: 2, fp16: 2, fp32: 4 } as const

/**
 * About how much RAM a candidate takes: the anchor of each merged or kept component, as large as the dtype makes it
 * (a quantized source grows when dequantized), halved by the INT8 preview. An estimate for the Merge button, not a promise.
 * A graph's anchor is the first source it reads.
 */
export function estimateRam(experiment: MergeExperiment, recipe: MergeRecipe): number | null {
  if (recipe.kind === 'lora') return null
  let total = 0
  for (const component of [recipe.model, recipe.textEncoder, recipe.vae]) {
    if (component.mode === 'engine') continue
    const id = component.mode === 'keep' ? component.source
      : component.mode === 'graph' ? graphAnchor(component, experiment)
        : component.base ?? component.inputs[0]?.source
    const source = experiment.sources.find((item) => item.id === id)
    if (!source) continue
    total += source.size / bytesPer(source.precision, source.quantized) * dtypeBytes[recipe.output.dtype]
  }
  return total && recipe.output.preview === 'int8' ? total * 0.5 : total || null
}

/** The source a graph's layout follows: from the output operation through its base or first input until a source letter. */
function graphAnchor(graph: Extract<ComponentRecipe, { mode: 'graph' }>, experiment: MergeExperiment): string | undefined {
  const letters = new Set(experiment.sources.map((source) => source.id))
  let ref: string | null | undefined = graph.output
  for (let hops = 0; hops < 64 && ref; hops++) {
    if (letters.has(ref)) return ref
    const node = graph.nodes.find((item) => item.id === ref)
    if (!node) return undefined
    ref = node.base ?? node.inputs[0]?.ref
  }
  return undefined
}

/** The seconds the newest finished merge took, to tell what the next one costs. */
export function lastMergeSeconds(candidates: readonly MergeCandidate[]): number | null {
  return candidates.findLast((item) => item.report?.seconds)?.report?.seconds ?? null
}

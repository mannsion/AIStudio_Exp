import { useQueryClient } from '@tanstack/react-query'
import { Merge, Plus, Redo2, Undo2, CircleHelp } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useAgentSession } from '~/components/agent-chat/agent-panel'
import { PresenceLayer, useBitSettings, useToolEntries } from '~/components/bit'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { ItemCard, NewCard } from '~/components/library/item-card'
import { LibraryGrid, LibraryPage } from '~/components/library/library-page'
import { EmptyState } from '~/components/ui/empty-state'
import { Tip } from '~/components/ui/tooltip'
import { stopAgentSession } from '~/lib/agents/api'
import { ago, errorMessage, plural } from '~/lib/format'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import type { ComponentRecipe, MergeArchitectureId, MergeCandidate, MergeLibrary, MergeMethodId, MergePreset, MergeRecipe, MergeSource, MergeTab } from '~/plugins/model-studio/contracts/merge'
import { addOperation, removeOperation, setOperation, toGraph } from '~/plugins/model-studio/domain/merge/graph'
import { MERGE_METHODS } from '~/plugins/model-studio/domain/merge/methods'
import { validateRecipe } from '~/plugins/model-studio/domain/merge/recipe'
import { MERGE_ENGINES, MERGE_HREF, mergeHref } from '../library/tree'
import { MERGE_PROFILE } from './agent-dock'
import type { MergeExperimentView } from './api'
import { AnalyzeTab } from './analyze-tab'
import { MERGE_BIT } from './bit/adapter'
import { useMergeStage } from './bit/use-merge-stage'
import { BottomBar } from './bottom-bar'
import { BuildTab } from './build-tab'
import { CandidatesTab } from './candidates-tab'
import { buildCommands, CommandPalette, type PaletteCommand } from './command-palette'
import { ARCHITECTURE_LABEL, ImportRecipeDialog, MergeHeader, NewExperimentDialog } from './header'
import {
  architectureViews, engineStatus, isMerge, refreshMerge, releaseRecipeEditor, useMergeActions, useMergeExperiment, useMergeLibrary, useMergePresets, useMergeResidency, useMergeTab, useRecipeEditor,
  useViewPatch, withRole,
} from './hooks'
import { ModelCardSheet } from './model-card-sheet'
import { OptimizeTab } from './optimize-tab'
import { PlotTab } from './plot-tab'
import { MergeSaveDialog } from './save-dialog'
import { formatKeys, ShortcutsOverlay, useMergeShortcuts } from './shortcuts'
import { SourcePicker, type SourceFeeds } from './source-picker'
import { experimentOfPath, sendMergeCommand, useRecentActions, useRememberedExperiment } from './state'
import { MergeTabs, type TabCounts } from './tabs'
import { TestTab } from './test-tab'
import { Skeleton } from './theme'

const EMPTY: never[] = []

/** A source the user just added joins the recipe: a model as an input of a single merge (a graph is wired on the canvas), a LoRA at full strength. */
function useAutoJoin(experiment: MergeExperimentView['experiment'] | null, change: (update: (recipe: MergeRecipe) => MergeRecipe, label?: string) => void) {
  const known = useRef(new Set(experiment?.sources.map((source) => source.id) ?? []))
  const pending = useRef<SourceFeeds | null>(null)
  const sources = experiment?.sources
  useEffect(() => {
    if (!sources) return
    const fresh = sources.filter((source) => !known.current.has(source.id))
    known.current = new Set(sources.map((source) => source.id))
    if (!fresh.length || !pending.current) return
    pending.current = null
    change((current) => {
      let next = current
      for (const source of fresh) {
        if (source.feeds === 'model' && isMerge(next.model)) next = { ...next, model: withRole(next.model, MERGE_METHODS[next.model.method], sources.filter((item) => item.feeds === 'model').map((item) => item.id), source.id, 'input') }
        else if (source.feeds === 'lora' && !next.loras.some((item) => item.source === source.id)) next = { ...next, loras: [...next.loras, { source: source.id, strength: 1, clipStrength: 1, weights: null }] }
      }
      return next
    }, 'sources')
  }, [sources, change])
  return pending
}

/** The open experiment: header, tabs, the tab in front and the bottom bar, with the dialogs and the keys that belong to the page. */
function Workbench({ id, library }: { id: string; library: NonNullable<ReturnType<typeof useMergeLibrary>['data']> }) {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const policies = usePolicies()
  const bit = useBitSettings()
  const query = useMergeExperiment(id)
  const residencyQuery = useMergeResidency()
  const actions = useMergeActions(id)
  const editor = useRecipeEditor(id)
  const presets = useMergePresets()
  const patch = useViewPatch(id)
  const [liveTab, setLiveTab] = useMergeTab(id)
  const [recent, noteRecent] = useRecentActions()

  const agent = useAgentSession(MERGE_PROFILE, id)
  const entries = useToolEntries(MERGE_PROFILE, id)
  const turnRunning = Boolean(agent.view.data?.turn?.running)
  const staged = useMergeStage(id, query.data, { agentRunning: turnRunning, animate: bit.on })
  const shown = staged.shown
  const stopAgent = useCallback(async () => {
    const owner = agent.view.data?.sessionId
    if (owner) await stopAgentSession({ data: { sessionId: owner } })
    await agent.refresh()
  }, [agent])

  // what the page shows: the agent's changes as Bit performs them, the user's own at once
  const view = useMemo<MergeExperimentView | undefined>(() => {
    const data = query.data
    if (!data) return undefined
    if (!shown) return data
    return {
      ...data, renders: shown.renders,
      experiment: { ...data.experiment, sources: shown.sources, candidates: shown.candidates, analyses: shown.analyses, plots: shown.plots, optimizations: shown.optimizations },
    }
  }, [query.data, shown])
  const experiment = view?.experiment ?? null
  const renders = view?.renders ?? EMPTY
  const residency = residencyQuery.data ?? query.data?.residency
  const tab: MergeTab = turnRunning && shown?.tab ? shown.tab : liveTab
  const stagedRecipe = useMemo<MergeRecipe | null>(() => {
    const recipe = query.data?.experiment.recipe
    if (!turnRunning || !shown || !recipe || !shown.operations.length) return null
    return { ...recipe, output: shown.output.settings ?? recipe.output, model: { mode: 'graph', nodes: shown.operations, output: shown.output.node ?? shown.operations[0]!.id } satisfies ComponentRecipe }
  }, [turnRunning, shown, query.data?.experiment.recipe])

  const [picker, setPicker] = useState<SourceFeeds | null>(null)
  const [replacing, setReplacing] = useState<MergeSource | null>(null)
  const [card, setCard] = useState<string | null>(null)
  const [saving, setSaving] = useState<string | null>(null)
  const [importing, setImporting] = useState(false)
  const [creating, setCreating] = useState(false)
  const [shortcuts, setShortcuts] = useState(false)
  const [palette, setPalette] = useState<{ open: boolean; query: string }>({ open: false, query: '' })
  const [builder, setBuilder] = useState<'plot' | 'optimize' | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [inFlight, setInFlight] = useState(false)
  const guard = useCallback((work: Promise<unknown>) => { work.catch((cause) => setNotice(errorMessage(cause))) }, [])
  const pendingJoin = useAutoJoin(experiment, editor.update)
  useEffect(() => () => releaseRecipeEditor(id), [id])

  const setTab = useCallback((next: MergeTab) => { setLiveTab(next); setBuilder((current) => next === 'plot' || next === 'optimize' ? current : null) }, [setLiveTab])
  const views = useMemo(() => architectureViews(experiment?.architecture ?? null, experiment?.blocks ?? {}), [experiment?.architecture, experiment?.blocks])
  const recipe = editor.recipe
  const problems = useMemo(() => experiment ? recipe ? validateRecipe(experiment, recipe) : ['Add a model to start.'] : [], [experiment, recipe])
  const status = useMemo(() => experiment ? engineStatus(experiment, renders) : { state: 'idle' as const, label: 'engine idle', fraction: null }, [experiment, renders])
  const names = useMemo(() => Object.fromEntries((experiment?.candidates ?? []).map((candidate) => [candidate.id, candidate.name])), [experiment?.candidates])
  const merging = inFlight || status.state === 'merging'
  const selectedCandidate = experiment?.view.candidate ?? null
  const candidate = experiment?.candidates.find((item) => item.id === selectedCandidate) ?? null

  const counts = useMemo<TabCounts>(() => ({
    analyze: experiment?.analyses?.length, test: renders.length, plot: experiment?.plots?.length, optimize: experiment?.optimizations?.length, candidates: experiment?.candidates.length,
  }), [experiment, renders.length])
  const running = useMemo(() => {
    const set = new Set<MergeTab>()
    if (experiment?.analyses?.some((item) => item.status === 'running' || item.status === 'queued')) set.add('analyze')
    if (renders.some((item) => item.status === 'running' || item.status === 'queued')) set.add('test')
    if (experiment?.plots?.some((item) => item.status === 'running')) set.add('plot')
    if (experiment?.optimizations?.some((item) => item.status === 'running' || item.status === 'stopping')) set.add('optimize')
    if (experiment?.candidates.some((item) => item.status === 'merging' || item.status === 'queued')) set.add('candidates')
    return set
  }, [experiment, renders])

  // ---- the working graph ---------------------------------------------------------------
  const graphOf = useCallback(() => recipe && experiment ? toGraph(recipe.model, experiment.sources) as Extract<ComponentRecipe, { mode: 'graph' }> : null, [recipe, experiment])
  const operations = useMemo(() => {
    if (!recipe || !experiment || experiment.mergeKind === 'lora') return []
    try { return (graphOf()?.nodes ?? []).map((node) => ({ id: node.id, label: node.label || MERGE_METHODS[node.method].label, method: node.method })) } catch { return [] }
  }, [graphOf, recipe, experiment])
  const selectedOperation = operations.find((operation) => operation.id === editor.selected) ?? null

  // ---- actions -------------------------------------------------------------------------
  async function merge() {
    if (merging || turnRunning || problems.length) return
    setInFlight(true)
    try {
      await editor.flush()
      await actions.mergeNow()
    } catch (cause) {
      setNotice(errorMessage(cause))
    } finally { setInFlight(false) }
  }
  async function pick(record: string, feeds: SourceFeeds) {
    await editor.flush()
    if (replacing) {
      await actions.replaceSource(replacing.id, record)
      setReplacing(null)
      return
    }
    pendingJoin.current = feeds
    await actions.addSource(record, feeds)
  }
  const openReplace = (source: MergeSource) => { if (!turnRunning) { setReplacing(source); setPicker(source.feeds as SourceFeeds) } }
  async function removeSource(source: string) {
    try {
      await editor.flush()
      await actions.removeSource(source)
    } catch (cause) { setNotice(errorMessage(cause)) }
  }
  const openPicker = (feeds?: SourceFeeds) => { if (!turnRunning) setPicker(feeds ?? (experiment?.mergeKind === 'lora' ? 'lora' : 'model')) }
  const dropAll = useCallback(() => {
    const owners = new Set([id, ...(residency?.entries ?? []).map((entry) => entry.experiment).filter((value): value is string => Boolean(value))])
    void Promise.all([...owners].map((owner) => actions.drop({ experiment: owner, all: true }))).finally(() => refreshMerge(queryClient))
  }, [actions, id, residency, queryClient])
  const selectCandidate = (next: string) => patch({ candidate: next })
  const loadCandidate = (item: MergeCandidate) => { editor.update(() => item.recipe, 'load'); selectCandidate(item.id); setTab('build') }
  const forkCandidate = (item: MergeCandidate) => { guard(actions.fork(item.id).then(() => { selectCandidate(item.id); setTab('build') })) }
  const stepCandidate = (step: -1 | 1) => {
    const list = experiment?.candidates ?? []
    if (!list.length) return
    const at = list.findIndex((item) => item.id === selectedCandidate)
    const next = list[at < 0 ? (step > 0 ? 0 : list.length - 1) : Math.min(list.length - 1, Math.max(0, at + step))]
    if (next) selectCandidate(next.id)
  }
  const removeSelected = () => {
    if (turnRunning || tab !== 'build' || !selectedOperation) return
    const graph = graphOf()
    if (!graph) return
    editor.update((current) => ({ ...current, model: removeOperation(graph, selectedOperation.id) as ComponentRecipe }), 'graph')
    editor.select(null)
  }
  const applyPreset = (preset: MergePreset) => {
    const graph = graphOf()
    if (!graph || !selectedOperation) return
    editor.update((current) => ({ ...current, model: setOperation(graph, selectedOperation.id, { weights: preset.weights }) as ComponentRecipe }), 'preset')
    setTab('build')
  }
  const analysisSpec = () => {
    const members = experiment?.sources.filter((source) => source.feeds === 'model').map((source) => source.id) ?? []
    const sample = (policies.studio.merge as { analysisSample?: number }).analysisSample ?? 0.25
    return { members, sample }
  }
  const analyze = (kind: 'compare' | 'decompose' | 'contribution') => {
    setTab('analyze')
    const { members, sample } = analysisSpec()
    if (kind === 'compare' && members.length >= 2) guard(actions.startAnalysis({ kind: 'compare', component: 'model', members, anchor: members[0]!, base: null, sample }, 'Compare all'))
    else if (kind === 'contribution' && candidate?.status === 'ready') guard(actions.startAnalysis({ kind: 'contribution', component: 'model', candidate: candidate.id, members, sample }, `${candidate.name} against its sources`))
  }
  const traceRender = () => {
    const done = renders.filter((item) => item.status === 'complete')
    const best = done.findLast((item) => item.column.kind === 'candidate' && item.column.id === selectedCandidate) ?? done.at(-1)
    if (!best) { setNotice('There is no finished render to trace yet. Render the test prompts first (R).'); return }
    guard(actions.traceRender(best.id))
  }
  const focusSearch = () => {
    const field = [...document.querySelectorAll<HTMLElement>('[data-merge-search]')].find((element) => element.offsetParent !== null)
    if (field) field.focus()
    else sendMergeCommand('focus-search')
  }
  const fit = () => {
    if (sendMergeCommand('fit')) return
    document.querySelector<HTMLElement>('[data-merge="canvas"] [aria-label^="Fit"]')?.click()
  }
  const openBuilder = (which: 'plot' | 'optimize') => { if (problems.length || turnRunning) return; setBuilder(which); setLiveTab(which) }
  const undo = () => { if (!turnRunning) editor.undo() }
  const redo = () => { if (!turnRunning) editor.redo() }

  useMergeShortcuts({
    tab: setTab,
    palette: (query) => setPalette({ open: true, query: query ?? '' }),
    shortcuts: () => setShortcuts(true),
    merge: () => void merge(),
    undo, redo,
    addModel: () => openPicker(),
    addOperation: () => { if (experiment?.mergeKind === 'model' && !turnRunning) { setTab('build'); setPalette({ open: true, query: 'add merge step ' }) } },
    remove: removeSelected,
    candidate: stepCandidate,
    renderMissing: () => guard(actions.renderMissing()),
    trace: traceRender,
    compare: () => { if (tab !== 'test') setTab('test'); setTimeout(() => sendMergeCommand('compare'), 60) },
    save: () => { if (candidate?.status === 'ready') setSaving(candidate.id) },
    fit,
    focusSearch,
    escape: () => { if (tab === 'build' && editor.selected) editor.select(null) },
  })

  const commands = useMemo<PaletteCommand[]>(() => buildCommands({
    experiment, experiments: library.experiments, presets, operations, selectedOperation: selectedOperation?.id ?? null, mergeBlocked: problems[0] ?? (turnRunning ? 'The agent is working' : null),
    actions: {
      addModel: () => openPicker(),
      addOperation: (method: MergeMethodId) => {
        const graph = graphOf()
        if (!graph) return
        const added = addOperation(graph, method, views.model ?? null)
        editor.update((current) => ({ ...current, model: added.graph as ComponentRecipe }), 'graph')
        editor.select(added.id)
        setTab('build')
      },
      merge: () => void merge(),
      plot: () => openBuilder('plot'),
      optimize: () => openBuilder('optimize'),
      analyze,
      renderMissing: () => guard(actions.renderMissing()),
      traceRender,
      saveCandidate: () => { if (candidate) setSaving(candidate.id) },
      exportCandidate: () => setTab('candidates'),
      importRecipe: () => setImporting(true),
      applyPreset,
      dropAll,
      newExperiment: () => setCreating(true),
      goTab: setTab,
      selectOperation: (operation) => { editor.select(operation); setTab('build') },
      selectCandidate: (next) => { selectCandidate(next); setTab('candidates') },
      openSource: (source) => { const found = experiment?.sources.find((item) => item.id === source); if (found) setCard(found.record) },
      openExperiment: (next) => { void actions.setCurrent(next); void host.navigation.open(mergeHref(next)) },
      undo, redo,
      shortcuts: () => setShortcuts(true),
    },
  // the actions close over the newest state when the palette is built; it is rebuilt when what it lists changes
  }), [experiment, library.experiments, presets, operations, selectedOperation?.id, problems, turnRunning, candidate, recipe, renders]) // eslint-disable-line react-hooks/exhaustive-deps

  const selectionLabel = tab === 'build' ? selectedOperation?.label ?? null
    : tab === 'test' || tab === 'candidates' || tab === 'plot' ? candidate?.name ?? null : null
  const cardSource: MergeSource | null = experiment?.sources.find((source) => source.record === card) ?? null
  const openBuild = useCallback(() => setTab('build'), [setTab])
  const progress = status.state === 'merging' ? { label: status.fraction === null ? 'Merging' : `Merging ${Math.round(status.fraction * 100)}%`, fraction: status.fraction } : null

  const body = !view || !experiment
    ? query.isPending
      ? <div className="space-y-3 p-4" aria-busy><Skeleton className="h-24 w-full" /><Skeleton className="h-64 w-full" /></div>
      : <ErrorLine variant="page" message={errorMessage(query.error ?? 'This experiment could not be opened.')} onRetry={() => void query.refetch()} />
    : tab === 'build' ? <BuildTab view={view} staged={stagedRecipe} readOnly={turnRunning} onAdd={openPicker} onAddOperation={() => setPalette({ open: true, query: 'add merge step ' })} onRemove={(source) => void removeSource(source)} onReplace={openReplace} onOpenCard={(source) => setCard(source.record)} />
      : tab === 'analyze' ? <AnalyzeTab view={view} onOpenBuild={openBuild} />
        : tab === 'test' ? <TestTab view={view} />
          : tab === 'plot' ? <PlotTab view={view} builderOpen={builder === 'plot'} />
            : tab === 'optimize' ? <OptimizeTab view={view} builderOpen={builder === 'optimize'} />
              : <CandidatesTab view={view} onOpenBuild={openBuild} />

  return <div data-merge-root className="@container/merge flex h-full min-h-0 flex-col overflow-hidden bg-background">
    <MergeHeader library={library} experiment={experiment} residency={residency} names={names} engine={status} tab={tab} selection={selectionLabel} onNotice={setNotice}
      onCrumb={(crumb) => { if (crumb === 'tab') { if (tab === 'build') editor.select(null) } else if (tab === 'build') setTab('build') }}
      onSwitch={(next) => { void actions.setCurrent(next); void host.navigation.open(mergeHref(next)) }}
      onDrop={(entry) => { if (entry.candidate) void actions.drop({ experiment: entry.experiment ?? id, candidates: [entry.candidate] }) }} onDropAll={dropAll}
      onPalette={() => setPalette({ open: true, query: '' })} onShortcuts={() => setShortcuts(true)} onImport={() => setImporting(true)} />
    <MergeTabs value={tab} onChange={setTab} counts={counts} running={running}>
      <Tip label="Undo the last recipe edit" keys={formatKeys('Mod+z')}><Button variant="ghost" size="icon-sm" aria-label="Undo" disabled={!editor.canUndo || turnRunning} onClick={undo}><Undo2 className="size-3.5" /></Button></Tip>
      <Tip label="Redo" keys={formatKeys('Mod+Shift+z')}><Button variant="ghost" size="icon-sm" aria-label="Redo" disabled={!editor.canRedo || turnRunning} onClick={redo}><Redo2 className="size-3.5" /></Button></Tip>
      <Tip label="Keyboard shortcuts" keys="?"><Button variant="ghost" size="icon-sm" aria-label="Keyboard shortcuts" onClick={() => setShortcuts(true)}><CircleHelp className="size-3.5" /></Button></Tip>
    </MergeTabs>
    {notice || editor.error
      ? <ErrorLine variant="banner" message={notice ?? editor.error} onClear={notice ? () => setNotice(null) : undefined} className="mx-3 mt-2" />
      : null}
    <div id="merge-tabpanel" role="tabpanel" aria-labelledby={`merge-tab-${tab}`} className="relative flex min-h-0 flex-1 flex-col overflow-y-auto">{body}</div>
    {experiment
      ? <BottomBar experiment={experiment} recipe={recipe} views={views} problems={problems} merging={merging} progress={progress} residency={residency} selectedCandidate={selectedCandidate} readOnly={turnRunning}
        onChange={editor.update} onAddSource={openPicker} onRemoveSource={(source) => void removeSource(source)}
        onMerge={() => void merge()} onPlot={() => openBuilder('plot')} onOptimize={() => openBuilder('optimize')}
        onSelectCandidate={selectCandidate} onLoadCandidate={loadCandidate} onForkCandidate={forkCandidate}
        onDropCandidate={(item) => guard(actions.drop({ candidates: [item.id] }))} onSaveCandidate={(item) => setSaving(item.id)} onMoreCandidates={() => setTab('candidates')} />
      : null}

    {experiment ? <SourcePicker open={picker !== null} onOpenChange={(open) => { if (!open) { setPicker(null); setReplacing(null) } }} experiment={experiment} feeds={picker ?? 'model'} onPick={pick} replacing={replacing} /> : null}
    <ModelCardSheet source={cardSource} onClose={() => setCard(null)} />
    {experiment ? <MergeSaveDialog experiment={experiment} candidate={experiment.candidates.find((item) => item.id === saving) ?? null} renders={renders} onClose={() => setSaving(null)} /> : null}
    <ImportRecipeDialog open={importing} onOpenChange={setImporting} onImport={async (text) => {
      await editor.flush()
      const imported = await actions.importRecipe(text)
      if (imported.warnings.length) setNotice(imported.warnings.join(' '))
      setTab('build')
    }} />
    <NewExperimentDialog open={creating} onOpenChange={setCreating} />
    <ShortcutsOverlay open={shortcuts} onOpenChange={setShortcuts} />
    <CommandPalette open={palette.open} onOpenChange={(open) => setPalette((current) => ({ ...current, open }))} commands={commands} recent={recent} initialQuery={palette.query} onRun={(command) => noteRecent(command.id)} />
    <PresenceLayer adapter={MERGE_BIT} stage={staged.stage} entries={entries} enabled={bit.on} turnRunning={turnRunning} task={Boolean(experiment?.optimizations?.some((item) => item.status === 'running'))} speed={bit.speed} onStopAgent={stopAgent} />
  </div>
}

/**
 * Merge Exp's home (`/studio/merge`, its tree item and tab): every experiment of the workspace, the newest first, and New
 * experiment; with `?engine=` (an engine's tree item) only that engine's experiments, and New makes one for that engine.
 */
function MergeHome({ library, engine }: { library: MergeLibrary; engine: MergeArchitectureId | null }) {
  const [creating, setCreating] = useState(false)
  const experiments = useMemo(() => library.experiments.filter((item) => !engine || item.architecture === engine).sort((a, b) => b.updatedAt - a.updatedAt), [library.experiments, engine])
  return <LibraryPage eyebrow={engine ? 'Merge Exp' : undefined} title={engine ? `${ARCHITECTURE_LABEL[engine]} merges` : 'Merge Exp'}
    intro={engine ? `Experiments that merge ${ARCHITECTURE_LABEL[engine]} models.` : 'Merge models in ComfyUI: wire a recipe, test it against its sources, trace which weights make a look, and save the merge you like into the library.'}
    actions={<Button onClick={() => setCreating(true)}><Plus className="size-4" />New experiment</Button>}>
    <LibraryGrid>
      {experiments.map((item) => <ItemCard key={item.id} id={item.id} href={mergeHref(item.id)} fallbackIcon={Merge} title={item.name}
        subtitle={`${item.architecture ? ARCHITECTURE_LABEL[item.architecture] : 'No model yet'} · ${item.mergeKind === 'lora' ? 'LoRA merge' : 'model merge'}`}
        meta={`${plural(item.candidates, 'candidate')} · ${ago(item.updatedAt)}`} />)}
      <NewCard label="New experiment" onClick={() => setCreating(true)} />
    </LibraryGrid>
    <NewExperimentDialog open={creating} onOpenChange={setCreating} architecture={engine} />
  </LibraryPage>
}

/**
 * /studio/merge and /studio/merge/$experimentId: Merge Exp's home (every experiment), or one experiment, which the path names
 * (the Merge agent in the dock follows it).
 */
export function MergePage() {
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const pathId = experimentOfPath(pathname)
  const search = usePluginHostSelector((state) => state.location.search)
  const wanted = new URLSearchParams(search).get('engine')
  const engine = (MERGE_ENGINES as readonly string[]).includes(wanted ?? '') ? wanted as MergeArchitectureId : null
  const library = useMergeLibrary()
  const actions = useMergeActions('')
  const [, remember] = useRememberedExperiment()
  const [creating, setCreating] = useState(false)
  const experiments = library.data?.experiments
  const id = pathId && experiments?.some((item) => item.id === pathId) ? pathId : ''
  const current = library.data?.current

  useEffect(() => {
    if (!experiments || !id) return
    remember(id)
    if (current !== id) void actions.setCurrent(id)
    // the path decides: the effect runs when the experiment shown or the library's current one changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, Boolean(experiments), current])

  if (library.error) return <ErrorLine variant="page" message={errorMessage(library.error)} onRetry={() => void library.refetch()} />
  if (!library.data) return <div className="space-y-3 p-4" aria-busy><Skeleton className="h-10 w-full" /><Skeleton className="h-10 w-1/2" /><Skeleton className="h-64 w-full" /></div>
  if (!pathId && (experiments?.length || engine)) return <MergeHome library={library.data} engine={engine} />
  if (!experiments?.length) {
    return <div className="grid h-full place-items-center p-6">
      <EmptyState icon={Merge} title="Merge models in ComfyUI" action={<Button onClick={() => setCreating(true)}>New experiment</Button>}>
        Pick the models to merge, wire them into a recipe graph, paint how strongly each step applies to each block, then test the result against its sources. A merge stays in RAM until you save it into the library.
      </EmptyState>
      <NewExperimentDialog open={creating} onOpenChange={setCreating} />
    </div>
  }
  if (!id) {
    return <div className="grid h-full place-items-center p-6">
      <EmptyState icon={Merge} title="This experiment is gone" action={<Button onClick={() => void host.navigation.open(mergeHref(experiments[0]!.id))}>Open {experiments[0]!.name}</Button>}>
        It was deleted, or belongs to another workspace. <a className="underline" href={MERGE_HREF} onClick={(event) => { event.preventDefault(); void host.navigation.open(MERGE_HREF) }}>Merge Exp</a> lists every experiment.
      </EmptyState>
    </div>
  }
  return <Workbench key={id} id={id} library={library.data} />
}

import * as Dialog from '@radix-ui/react-dialog'
import { Command, defaultFilter } from 'cmdk'
import {
  Activity, Boxes, CornerDownLeft, Download, FlaskConical, GitFork, Grid3x3, Images, Keyboard, type LucideIcon, Merge, Microscope, Plus, Redo2, Save, ScanSearch, Search, Sparkles, Target, Trash2, Undo2, Upload, Workflow,
} from 'lucide-react'
import { type KeyboardEvent, useEffect, useMemo, useState } from 'react'
import { cn } from '~/lib/utils'
import type { MergeExperiment, MergeLibrary, MergeMethodId, MergePreset, MergeTab } from '~/plugins/model-studio/contracts/merge'
import { MERGE_METHODS } from '~/plugins/model-studio/domain/merge/methods'
import { formatKeys } from './shortcuts'
import { TAB_META, TAB_ORDER } from './tabs'
import { glyphOf, SourceBadge } from './theme'

/** One thing the palette can do or go to. `unavailable` says why it cannot right now (it then shows muted and does nothing). */
export type PaletteCommand = {
  id: string
  title: string
  group: string
  icon: LucideIcon
  /** Extra words the search matches. */
  keywords?: string[]
  /** A key combination ("Mod+Enter") or key shown at the right. */
  keys?: string
  hint?: string
  /** One line under the title saying what it does (an operation's method). */
  detail?: string
  /** A small badge in front (a source letter). */
  badge?: string
  unavailable?: string | null
  run: () => void
}

/** What the palette needs to know about the page, and the page's actions it may run. */
export type CommandContext = {
  experiment: MergeExperiment | null
  experiments: MergeLibrary['experiments']
  presets: MergePreset[]
  /** The graph's operations (a model merge). */
  operations: { id: string; label: string; method: MergeMethodId }[]
  selectedOperation: string | null
  mergeBlocked: string | null
  actions: {
    addModel(): void
    addOperation(method: MergeMethodId): void
    merge(): void
    plot(): void
    optimize(): void
    analyze(kind: 'compare' | 'decompose' | 'contribution'): void
    renderMissing(): void
    traceRender(): void
    saveCandidate(): void
    exportCandidate(): void
    importRecipe(): void
    applyPreset(preset: MergePreset): void
    dropAll(): void
    newExperiment(): void
    goTab(tab: MergeTab): void
    selectOperation(id: string): void
    selectCandidate(id: string): void
    openSource(id: string): void
    openExperiment(id: string): void
    undo(): void
    redo(): void
    shortcuts(): void
  }
}

/** Every action and place of the page as palette commands. */
export function buildCommands(ctx: CommandContext): PaletteCommand[] {
  const { experiment, actions } = ctx
  const out: PaletteCommand[] = []
  if (!experiment) {
    out.push({ id: 'new', title: 'New experiment', group: 'Actions', icon: Plus, run: actions.newExperiment })
    for (const item of ctx.experiments) out.push({ id: `experiment:${item.id}`, title: item.name, group: 'Experiments', icon: FlaskConical, run: () => actions.openExperiment(item.id) })
    return out
  }
  const lora = experiment.mergeKind === 'lora'
  const modelCount = experiment.sources.filter((source) => source.feeds === 'model').length
  const hasReady = experiment.candidates.some((candidate) => candidate.status === 'ready')
  const selected = experiment.candidates.find((candidate) => candidate.id === experiment.view.candidate)
  const add = (command: PaletteCommand) => { out.push(command) }

  add({ id: 'merge', title: 'Merge the working recipe', group: 'Actions', icon: Merge, keys: 'Mod+Enter', keywords: ['candidate', 'run', 'build'], unavailable: ctx.mergeBlocked, run: actions.merge })
  add({ id: 'add-model', title: lora ? 'Add a LoRA' : 'Add a model', group: 'Actions', icon: Plus, keys: 'a', keywords: ['source', 'ingredient', 'weightroom', 'library'], run: actions.addModel })
  add({ id: 'undo', title: 'Undo the last recipe edit', group: 'Actions', icon: Undo2, keys: 'Mod+z', run: actions.undo })
  add({ id: 'redo', title: 'Redo', group: 'Actions', icon: Redo2, keys: 'Mod+Shift+z', run: actions.redo })
  add({ id: 'render-missing', title: 'Render the missing test pictures', group: 'Actions', icon: Images, keys: 'r', keywords: ['test', 'board', 'prompts'], run: actions.renderMissing })
  add({ id: 'plot', title: 'XY plot: sweep settings across a grid…', group: 'Actions', icon: Grid3x3, keywords: ['sweep', 'xy', 'grid', 'plot'], unavailable: lora ? 'Plots apply to model merges' : ctx.mergeBlocked, run: actions.plot })
  add({ id: 'optimize', title: 'Optimize: let a judge search for the best settings…', group: 'Actions', icon: Target, keywords: ['auto', 'search', 'evolution', 'judge'], unavailable: lora ? 'The optimizer works on model merges' : ctx.mergeBlocked, run: actions.optimize })
  add({ id: 'analyze-compare', title: 'Analyze: compare the models', group: 'Actions', icon: Microscope, keywords: ['difference', 'cosine', 'conflict', 'similarity'], unavailable: modelCount < 2 ? 'Needs two models' : null, run: () => actions.analyze('compare') })
  add({ id: 'analyze-decompose', title: 'Analyze: decompose a model into its parents…', group: 'Actions', icon: ScanSearch, keywords: ['least squares', 'coefficients', 'recipe from model'], unavailable: modelCount < 3 ? 'Needs a target, a base and a parent' : null, run: () => actions.analyze('decompose') })
  add({ id: 'analyze-contribution', title: 'Analyze: what the candidate kept from each model', group: 'Actions', icon: Activity, keywords: ['closest', 'contribution'], unavailable: selected?.status === 'ready' ? null : 'Select a ready candidate first', run: () => actions.analyze('contribution') })
  add({ id: 'trace', title: 'Trace the newest render: which weights it uses', group: 'Actions', icon: Activity, keys: 't', keywords: ['activations', 'weights that activate'], run: actions.traceRender })
  add({ id: 'save', title: 'Save the selected candidate to the library…', group: 'Actions', icon: Save, keys: 's', unavailable: selected?.status === 'ready' ? null : 'Select a ready candidate first', run: actions.saveCandidate })
  add({ id: 'export', title: 'Export the selected candidate…', group: 'Actions', icon: Download, keywords: ['recipe', 'json', 'workflow', 'comfyui'], unavailable: hasReady ? null : 'Merge a candidate first', run: actions.exportCandidate })
  add({ id: 'import', title: 'Import a recipe…', group: 'Actions', icon: Upload, keywords: ['paste', 'json'], run: actions.importRecipe })
  add({ id: 'drop', title: 'Drop every candidate from RAM', group: 'Actions', icon: Trash2, keywords: ['free', 'memory'], run: actions.dropAll })
  add({ id: 'new', title: 'New experiment', group: 'Actions', icon: Plus, run: actions.newExperiment })
  add({ id: 'shortcuts', title: 'Keyboard shortcuts', group: 'Actions', icon: Keyboard, keys: '?', run: actions.shortcuts })

  if (!lora) {
    for (const spec of Object.values(MERGE_METHODS)) {
      add({ id: `op:${spec.id}`, title: `Add merge step: ${spec.label}`, detail: spec.description, group: 'Add a merge step', icon: glyphOf(spec.id), keywords: [spec.group, spec.description, 'method', 'node', 'step', 'operation'], hint: spec.group, run: () => actions.addOperation(spec.id) })
    }
    for (const preset of ctx.presets) {
      add({ id: `preset:${preset.id}`, title: `Apply preset: ${preset.name}`, group: 'Presets', icon: Sparkles, keywords: ['weights', 'alpha'], unavailable: ctx.selectedOperation ? null : 'Select an operation first', run: () => actions.applyPreset(preset) })
    }
  }

  for (const tab of TAB_ORDER) add({ id: `tab:${tab}`, title: `Go to ${TAB_META[tab].label}`, group: 'Go to', icon: TAB_META[tab].icon, keys: String(TAB_ORDER.indexOf(tab) + 1), hint: TAB_META[tab].hint, run: () => actions.goTab(tab) })
  for (const operation of ctx.operations) add({ id: `node:${operation.id}`, title: `Operation: ${operation.label}`, group: 'Go to', icon: glyphOf(operation.method), keywords: [operation.id, MERGE_METHODS[operation.method]?.label ?? ''], hint: operation.id, run: () => actions.selectOperation(operation.id) })
  for (const candidate of experiment.candidates) add({ id: `candidate:${candidate.id}`, title: `Candidate: ${candidate.name}`, group: 'Go to', icon: GitFork, keywords: [candidate.status], hint: candidate.status, run: () => actions.selectCandidate(candidate.id) })
  for (const source of experiment.sources) add({ id: `source:${source.id}`, title: `Model: ${source.name}`, group: 'Go to', icon: Boxes, badge: source.id, keywords: [source.id, source.family ?? ''], hint: source.version ?? undefined, run: () => actions.openSource(source.id) })
  for (const analysis of experiment.analyses ?? []) add({ id: `analysis:${analysis.id}`, title: `Analysis: ${analysis.name}`, group: 'Go to', icon: Microscope, hint: analysis.spec.kind, run: () => actions.goTab('analyze') })
  for (const plot of experiment.plots ?? []) add({ id: `plot:${plot.id}`, title: `Plot: ${plot.name}`, group: 'Go to', icon: Grid3x3, hint: plot.status, run: () => actions.goTab('plot') })
  for (const run of experiment.optimizations ?? []) add({ id: `run:${run.id}`, title: `Optimizer run: ${run.name}`, group: 'Go to', icon: Target, hint: run.status, run: () => actions.goTab('optimize') })
  for (const item of ctx.experiments) if (item.id !== experiment.id) add({ id: `experiment:${item.id}`, title: `Experiment: ${item.name}`, group: 'Go to', icon: Workflow, hint: `${item.candidates} candidates`, run: () => actions.openExperiment(item.id) })
  return out
}

const GROUP_ORDER = ['Actions', 'Add a merge step', 'Presets', 'Go to', 'Experiments']

/**
 * Names first: what was typed found in a command's name (the words after "Add merge step: ", "Model: "…) outranks it found in
 * the whole title, which outranks cmdk's fuzzy match over the keywords ("weighted sum" puts Weighted sum above Task arithmetic,
 * whose description mentions a weighted sum).
 */
function filter(value: string, search: string, keywords?: string[]): number {
  const query = search.trim().toLowerCase()
  if (!query) return 1
  const title = value.replace(/^recent /, '').replace(/ ‹[^›]*›$/, '').toLowerCase()
  const colon = title.indexOf(': ')
  const name = colon >= 0 ? title.slice(colon + 2) : title
  if (name === query) return 1
  if (name.startsWith(query)) return 0.97
  if (title.startsWith(query)) return 0.93
  if (name.includes(query)) return 0.9
  if (title.includes(query)) return 0.86
  return defaultFilter(value, search, keywords) * 0.6
}

/**
 * Ctrl/⌘+K: fuzzy search over every action (merge, add a model or operation, plot, optimize, analyze, render, trace, save,
 * export, import, presets, drop RAM, new experiment) and place (tabs, operations, candidates, models, analyses, plots, runs,
 * experiments). Recent actions come first before anything is typed; Enter runs, Tab completes the highlighted title.
 */
export function CommandPalette({ open, onOpenChange, commands, recent, initialQuery = '', onRun }: {
  open: boolean
  onOpenChange: (open: boolean) => void
  commands: PaletteCommand[]
  recent: string[]
  initialQuery?: string
  onRun: (command: PaletteCommand) => void
}) {
  const [search, setSearch] = useState('')
  const [value, setValue] = useState('')
  useEffect(() => { if (open) { setSearch(initialQuery); setValue('') } }, [open, initialQuery])
  const key = (command: PaletteCommand) => `${command.title} ‹${command.id}›`
  const byKey = useMemo(() => new Map(commands.map((command) => [key(command), command])), [commands])
  const recents = useMemo(() => recent.map((id) => commands.find((command) => command.id === id)).filter((command): command is PaletteCommand => Boolean(command) && !command!.id.startsWith('node:')), [recent, commands])
  const groups = useMemo(() => GROUP_ORDER.map((group) => ({ group, items: commands.filter((command) => command.group === group) })).filter((entry) => entry.items.length), [commands])

  function run(command: PaletteCommand) {
    if (command.unavailable) return
    onOpenChange(false)
    onRun(command)
    // after the dialog has closed and returned focus
    setTimeout(command.run, 0)
  }
  function onKeyDown(event: KeyboardEvent) {
    if (event.key !== 'Tab' || event.shiftKey) return
    const command = byKey.get(value.replace(/^recent /, ''))
    if (!command) return
    event.preventDefault()
    setSearch(command.title)
  }

  const row = (command: PaletteCommand, prefix: string) => <Command.Item key={`${prefix}${command.id}`} value={`${prefix}${key(command)}`} keywords={[command.group, ...(command.keywords ?? [])]} disabled={Boolean(command.unavailable)} onSelect={() => run(command)}
    className="flex cursor-default items-center gap-2.5 rounded-md px-2.5 py-1.5 text-ui outline-none select-none data-[selected=true]:bg-accent data-[disabled=true]:opacity-50">
    {command.badge ? <SourceBadge id={command.badge} size="sm" /> : <command.icon className="size-4 shrink-0 text-muted-foreground" />}
    <span className="min-w-0 flex-1">
      <span className="block truncate">{command.title}</span>
      {command.detail ? <span className="block truncate text-[11px] text-muted-foreground">{command.detail}</span> : null}
    </span>
    {command.unavailable ? <span className="shrink-0 text-[11px] text-muted-foreground">{command.unavailable}</span>
      : command.hint ? <span className="hidden shrink-0 text-[11px] text-muted-foreground sm:inline">{command.hint}</span> : null}
    {command.keys ? <kbd className="shrink-0 rounded border border-border bg-muted/50 px-1 font-sans text-[10px] text-muted-foreground">{formatKeys(command.keys)}</kbd> : null}
  </Command.Item>

  return <Dialog.Root open={open} onOpenChange={onOpenChange}>
    <Dialog.Portal>
      <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40 data-[state=open]:animate-in data-[state=open]:fade-in-0" />
      <Dialog.Content aria-describedby={undefined} data-merge="palette-panel"
        className="fixed top-[12vh] left-1/2 z-50 w-[min(40rem,calc(100vw-2rem))] -translate-x-1/2 overflow-hidden rounded-xl border border-border bg-popover text-popover-foreground shadow-2xl outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95">
        <Dialog.Title className="sr-only">Command palette</Dialog.Title>
        <Command loop value={value} onValueChange={setValue} onKeyDown={onKeyDown} filter={filter} label="Command palette">
          <div className="flex items-center gap-2 border-b border-border px-3">
            <Search className="size-4 shrink-0 text-muted-foreground" />
            <Command.Input value={search} onValueChange={setSearch} placeholder="Type an action or a place…" className="h-11 min-w-0 flex-1 bg-transparent text-ui outline-none placeholder:text-muted-foreground" />
            <kbd className="shrink-0 rounded border border-border bg-muted/50 px-1 font-sans text-[10px] text-muted-foreground">Esc</kbd>
          </div>
          <Command.List className="max-h-[min(26rem,60vh)] overflow-y-auto p-1.5">
            <Command.Empty className="px-3 py-8 text-center text-small text-muted-foreground">Nothing matches. Try “merge”, “add”, “plot” or a model’s name.</Command.Empty>
            {!search && recents.length
              ? <Command.Group heading="Recent" className="[&_[cmdk-group-heading]]:px-2.5 [&_[cmdk-group-heading]]:py-1 [&_[cmdk-group-heading]]:text-[10px] [&_[cmdk-group-heading]]:font-medium [&_[cmdk-group-heading]]:uppercase [&_[cmdk-group-heading]]:tracking-wide [&_[cmdk-group-heading]]:text-muted-foreground">
                {recents.map((command) => row(command, 'recent '))}
              </Command.Group>
              : null}
            {groups.map(({ group, items }) => <Command.Group key={group} heading={group} className="[&_[cmdk-group-heading]]:px-2.5 [&_[cmdk-group-heading]]:py-1 [&_[cmdk-group-heading]]:text-[10px] [&_[cmdk-group-heading]]:font-medium [&_[cmdk-group-heading]]:uppercase [&_[cmdk-group-heading]]:tracking-wide [&_[cmdk-group-heading]]:text-muted-foreground">
              {items.map((command) => row(command, ''))}
            </Command.Group>)}
          </Command.List>
          <div className={cn('flex items-center gap-3 border-t border-border px-3 py-1.5 text-[10px] text-muted-foreground')}>
            <span className="inline-flex items-center gap-1"><CornerDownLeft className="size-3" />run</span>
            <span><kbd className="font-sans">Tab</kbd> complete</span>
            <span><kbd className="font-sans">↑ ↓</kbd> move</span>
            <span className="ml-auto">{commands.length} commands</span>
          </div>
        </Command>
      </Dialog.Content>
    </Dialog.Portal>
  </Dialog.Root>
}

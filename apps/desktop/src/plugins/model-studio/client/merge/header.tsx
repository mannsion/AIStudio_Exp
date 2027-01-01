import { Bot, ChevronRight, Command, Copy, FlaskConical, Keyboard, MemoryStick, Menu, Pencil, Plus, Trash2, Upload } from 'lucide-react'
import { type FormEvent, type ReactNode, useId, useRef, useState } from 'react'
import { BitDock, BitSwitch, useBitSettings } from '~/components/bit'
import { FormField } from '~/components/forms/field'
import { ActionMenu, type MenuEntry } from '~/components/ui/action-menu'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { Combobox } from '~/components/ui/combobox'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Segmented } from '~/components/ui/segmented'
import { Textarea } from '~/components/ui/textarea'
import { Tip } from '~/components/ui/tooltip'
import { errorMessage, plural } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { usePluginHost } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import type { MergeArchitectureId, MergeExperiment, MergeKind, MergeLibrary, MergeResidency, MergeTab } from '~/plugins/model-studio/contracts/merge'
import { recipeExport } from '~/plugins/model-studio/domain/merge/exchange'
import { mergeHref } from '../library/tree'
import { importMergeRecipe } from './api'
import { type EngineStatus, refreshMerge, useMergeActions } from './hooks'
import { RamMeter } from './ram-meter'
import { formatBytes } from './theme'
import { formatKeys } from './shortcuts'
import { TAB_META } from './tabs'
import { DeleteExperimentDialog } from './experiment-dialogs'
import { useQueryClient } from '@tanstack/react-query'

/** The architectures in plain words (the chip of an experiment). */
export const ARCHITECTURE_LABEL: Record<MergeArchitectureId, string> = {
  krea2: 'Krea 2', 'qwen-image-2.1': 'Qwen-Image 2.1', flux1: 'FLUX.1', 'flux3-klein': 'FLUX 3 Klein', sdxl: 'SDXL', generic: 'Other model',
}
export const KIND_LABEL: Record<MergeKind, string> = { model: 'Models', lora: 'LoRAs' }

function NameForm({ initial, label, submitLabel, onSubmit, onDone, extra }: {
  initial: string; label: string; submitLabel: string; onSubmit: (name: string) => Promise<unknown>; onDone: () => void; extra?: ReactNode
}) {
  const policies = usePolicies()
  const { busy, error, run } = useAction()
  const [name, setName] = useState(initial)
  const id = useId()
  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim()) return
    void run(async () => { await onSubmit(name.trim()); onDone() })
  }
  return <ModalForm onSubmit={submit} onCancel={onDone} submitLabel={submitLabel} busy={busy} disabled={!name.trim()} error={error}>
    <FormField size="sm" label={label} htmlFor={`${id}-name`}>
      <Input id={`${id}-name`} autoFocus value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} />
    </FormField>
    {extra}
  </ModalForm>
}

/** A one-field dialog: the name of something (an experiment, a candidate). */
export function NameDialog({ open, onOpenChange, title, description, label = 'Name', initial = '', submitLabel, onSubmit }: {
  open: boolean; onOpenChange: (open: boolean) => void; title: string; description?: string; label?: string; initial?: string; submitLabel: string; onSubmit: (name: string) => Promise<unknown>
}) {
  return <Modal open={open} onOpenChange={onOpenChange} title={title} description={description} width="sm">
    <NameForm initial={initial} label={label} submitLabel={submitLabel} onSubmit={onSubmit} onDone={() => onOpenChange(false)} />
  </Modal>
}

function NewExperimentForm({ architecture, onDone }: { architecture: MergeArchitectureId | null; onDone: () => void }) {
  const host = usePluginHost()
  const actions = useMergeActions('')
  const [kind, setKind] = useState<MergeKind>('model')
  const create = async (name: string) => {
    const experiment = await actions.create(name, kind, architecture)
    await host.navigation.open(mergeHref(experiment.id))
  }
  return <NameForm initial="" label="Name" submitLabel="Create experiment" onSubmit={create} onDone={onDone}
    extra={<FormField size="sm" label="What do you want to merge?" hint={kind === 'model' ? 'Checkpoints and diffusion models, with text encoders, VAEs and LoRA bakes as you need them.' : 'Several LoRAs into one LoRA (weighted, TIES, DARE, concatenated…).'}>
      <Segmented label="Merge kind" value={kind} onChange={setKind} options={[{ value: 'model', label: 'Models' }, { value: 'lora', label: 'LoRAs' }]} />
    </FormField>} />
}

/** New experiment: asks for a name and what is merged, creates it (for `architecture`'s engine when given: only its models can join) and opens it. */
export function NewExperimentDialog({ open, onOpenChange, architecture = null }: { open: boolean; onOpenChange: (open: boolean) => void; architecture?: MergeArchitectureId | null }) {
  return <Modal open={open} onOpenChange={onOpenChange} title={architecture ? `New ${ARCHITECTURE_LABEL[architecture]} merge` : 'New merge experiment'}
    description={architecture ? `Merges ${ARCHITECTURE_LABEL[architecture]} models: only they can be added to it.` : 'The first model you add decides the engine it merges for.'} width="sm">
    <NewExperimentForm architecture={architecture} onDone={() => onOpenChange(false)} />
  </Modal>
}

/** Import recipe: paste a recipe export (or choose its file); the models it names that the library has are added to the experiment. */
export function ImportRecipeDialog({ open, onOpenChange, onImport }: { open: boolean; onOpenChange: (open: boolean) => void; onImport: (text: string) => Promise<unknown> }) {
  return <Modal open={open} onOpenChange={onOpenChange} title="Import a recipe" description="A recipe export from another experiment or another machine. The models it names are added when the library has them (by hash, then by name)." width="lg">
    <ImportForm onImport={onImport} onDone={() => onOpenChange(false)} />
  </Modal>
}

function ImportForm({ onImport, onDone }: { onImport: (text: string) => Promise<unknown>; onDone: () => void }) {
  const { busy, error, run } = useAction()
  const [text, setText] = useState('')
  const file = useRef<HTMLInputElement>(null)
  return <ModalForm onSubmit={(event) => { event.preventDefault(); if (text.trim()) void run(async () => { await onImport(text); onDone() }) }} onCancel={onDone} submitLabel="Import" busy={busy} disabled={!text.trim()} error={error}
    extra={<>
      <input ref={file} type="file" accept=".json,application/json,text/plain" className="hidden" onChange={(event) => {
        const chosen = event.target.files?.[0]
        event.target.value = ''
        if (chosen) void chosen.text().then(setText).catch(() => undefined)
      }} />
      <Button type="button" variant="outline" size="sm" onClick={() => file.current?.click()}><Upload className="size-3.5" />Choose a file…</Button>
    </>}>
    <Textarea autoFocus value={text} onChange={(event) => setText(event.target.value)} rows={12} spellCheck={false} aria-label="Recipe JSON" placeholder='{ "kind": "aistudio-merge-recipe", … }' className="font-mono text-[11px]" />
  </ModalForm>
}

/** What the merge engine is doing now, in a line; a thin bar underneath shows the percent. */
function EngineChip({ status }: { status: EngineStatus }) {
  const active = status.state !== 'idle'
  return <span data-merge="engine" role="status" aria-live="polite" title={status.label}
    className={cn('relative inline-flex h-7 max-w-64 items-center gap-1.5 overflow-hidden rounded-md border px-2 text-small tabular-nums transition-colors duration-200', active ? 'border-primary/40 bg-primary/5 text-foreground' : 'border-border text-muted-foreground')}>
    <span aria-hidden className={cn('size-1.5 shrink-0 rounded-full', active ? 'animate-pulse bg-primary' : 'bg-muted-foreground/40')} />
    <span className="hidden truncate @[56rem]/merge:inline">{status.label}</span>
    {active ? <span aria-hidden className="absolute inset-x-0 bottom-0 h-0.5 bg-primary/15"><span className={cn('block h-full bg-primary transition-[width] duration-500', status.fraction === null && 'w-1/3 animate-pulse')} style={status.fraction === null ? undefined : { width: `${Math.round(status.fraction * 100)}%` }} /></span> : null}
  </span>
}

/**
 * The page's header: the experiment combobox (search, architecture and candidate counts), then the breadcrumb (tab › selection,
 * each part clickable), the architecture and kind chips, the engine's state, the RAM meter, the palette button, Bit's switch,
 * New and the experiment's menu (rename, duplicate, import recipe, delete). It stays in view while the tab below scrolls.
 */
export function MergeHeader({ library, experiment, residency, names, engine, tab, selection, onCrumb, onSwitch, onDrop, onDropAll, onPalette, onShortcuts, onImport, onNotice }: {
  library: MergeLibrary
  experiment: MergeExperiment | null
  residency: MergeResidency | null | undefined
  names: Record<string, string>
  engine: EngineStatus
  tab: MergeTab
  /** What is selected in the tab (an operation, a candidate…), named for the breadcrumb. */
  selection: string | null
  onCrumb: (crumb: 'tab' | 'selection') => void
  onSwitch: (id: string) => void
  onDrop: (entry: MergeResidency['entries'][number]) => void
  onDropAll: () => void
  onPalette: () => void
  onShortcuts: () => void
  onImport: () => void
  onNotice: (message: string) => void
}) {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const actions = useMergeActions(experiment?.id ?? '')
  const [creating, setCreating] = useState(false)
  const [renaming, setRenaming] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const bit = useBitSettings()
  const options = library.experiments.map((item) => ({
    value: item.id, label: item.name,
    detail: `${item.architecture ? ARCHITECTURE_LABEL[item.architecture] : 'empty'} · ${plural(item.candidates, 'candidate')}`,
  }))
  const Tab = TAB_META[tab]

  /** A copy: a new experiment of the same kind that reads this one's recipe export (the models it names are added by hash). */
  async function duplicate() {
    if (!experiment) return
    try {
      const copy = await actions.create(`${experiment.name} copy`, experiment.mergeKind)
      if (experiment.recipe) await importMergeRecipe({ data: { id: copy.id, text: recipeExport(experiment.recipe, experiment.sources) } })
      refreshMerge(queryClient)
      await host.navigation.open(mergeHref(copy.id))
    } catch (cause) {
      onNotice(errorMessage(cause))
    }
  }

  const experimentItems: MenuEntry[] = [
    { label: 'Rename…', icon: Pencil, onSelect: () => setRenaming(true) },
    { label: 'Duplicate', icon: Copy, onSelect: () => void duplicate() },
    { label: 'Import recipe…', icon: Upload, onSelect: onImport },
    { label: 'Keyboard shortcuts', icon: Keyboard, onSelect: onShortcuts },
    null,
    { label: 'Delete experiment…', icon: Trash2, destructive: true, onSelect: () => setDeleting(true) },
  ]

  return <header data-merge="header" className="flex h-11 shrink-0 items-center gap-2 border-b border-border bg-card px-3">
    <span className="hidden size-7 shrink-0 place-items-center rounded-md bg-primary/10 text-primary @[52rem]/merge:grid"><FlaskConical className="size-4" /></span>
    <nav aria-label="Breadcrumb" className="flex min-w-0 flex-1 items-center gap-1 overflow-hidden">
      <div className="w-56 min-w-28 shrink">
        <Combobox value={experiment?.id ?? ''} onChange={onSwitch} options={options} placeholder="Choose an experiment" searchPlaceholder="Find an experiment…" emptyText="No experiments" aria-label="Experiment" className="h-8" />
      </div>
      {experiment && selection
        ? <span className="hidden min-w-0 items-center gap-1 @[36rem]/merge:flex">
          <ChevronRight aria-hidden className="size-3.5 shrink-0 text-muted-foreground/60" />
          <button type="button" onClick={() => onCrumb('selection')} title={`${Tab.label} · ${selection}`} className="h-7 min-w-8 max-w-48 shrink-0 truncate rounded-md px-1.5 text-small font-medium outline-none transition-colors hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50">{selection}</button>
        </span>
        : null}
      {experiment
        ? <span className="ml-1 hidden shrink-0 items-center gap-1.5 @[36rem]/merge:flex">
          <Badge tone="accent" shape="pill" title={`${experiment.mergeKind === 'model' ? 'A model merge' : 'A LoRA merge'} for this engine: only its models can join${experiment.blocks.model ? ` (${experiment.blocks.model.length} blocks)` : ''}`}>
            <span className="hidden @[60rem]/merge:inline">Engine: </span>{experiment.architecture ? ARCHITECTURE_LABEL[experiment.architecture] : 'set by the first model'}{experiment.mergeKind === 'lora' ? ' · LoRA merge' : ''}
          </Badge>
          {experiment.engine ? null : experiment.architecture ? <Badge tone="warn" shape="pill" title="No image engine runs this architecture, so there are no test renders">no test renders</Badge> : null}
        </span>
        : null}
    </nav>
    <div className="flex shrink-0 items-center gap-1.5">
      <span className="hidden items-center gap-1.5 @[36rem]/merge:flex">
        <EngineChip status={engine} />
        <RamMeter residency={residency} names={names} experiment={experiment?.id} onDrop={onDrop} onDropAll={onDropAll} />
      </span>
      {/* on a narrow page the toolbar's buttons fold into ☰; the engine's state, RAM and Bit's dock stay in view */}
      <span className="hidden items-center gap-1.5 @[60rem]/merge:flex">
        <Tip label="Search every action and place" keys={formatKeys('Mod+k')}>
          <button type="button" onClick={onPalette} aria-label="Command palette" data-merge="palette"
            className="inline-flex h-7 items-center gap-1.5 rounded-md border border-border bg-background px-2 text-small text-muted-foreground outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">
            <Command className="size-3.5" /><span>Search</span><kbd className="rounded bg-muted px-1 font-sans text-[10px]">{formatKeys('Mod+k')}</kbd>
          </button>
        </Tip>
        <BitSwitch />
      </span>
      {/* the row keeps its height: the dock reaches into its padding */}
      <BitDock className="-my-1" />
      <span className="hidden items-center gap-1.5 @[60rem]/merge:flex">
        <Tip label="Start another experiment"><Button size="sm" variant="outline" aria-label="New experiment" onClick={() => setCreating(true)}><Plus className="size-3.5" />New</Button></Tip>
        {experiment ? <ActionMenu label="Experiment menu" items={experimentItems} /> : null}
      </span>
      <span className="flex @[60rem]/merge:hidden">
        <ActionMenu label="Menu" icon={Menu} items={[
          ...(experiment ? [{ label: `Engine: ${experiment.architecture ? ARCHITECTURE_LABEL[experiment.architecture] : 'set by the first model'} · ${engine.label}`, icon: FlaskConical, disabled: true, onSelect: () => undefined }] : []),
          ...(residency?.available ? [
            { label: `Merges in RAM: ${formatBytes(residency.used)} of ${formatBytes(residency.budget)}`, icon: MemoryStick, disabled: true, onSelect: () => undefined },
            { label: 'Drop every merge from RAM', icon: Trash2, disabled: !residency.entries.length, onSelect: onDropAll },
          ] : []),
          null,
          { label: `Search every action (${formatKeys('Mod+k')})`, icon: Command, onSelect: onPalette },
          { label: 'New experiment', icon: Plus, onSelect: () => setCreating(true) },
          { label: bit.on ? 'Hide Bit' : 'Show Bit', icon: Bot, onSelect: () => bit.setOn(!bit.on) },
          ...(experiment ? [null, ...experimentItems] : []),
        ]} />
      </span>
    </div>
    <NewExperimentDialog open={creating} onOpenChange={setCreating} />
    {experiment ? <NameDialog open={renaming} onOpenChange={setRenaming} title="Rename experiment" initial={experiment.name} submitLabel="Rename" onSubmit={(name) => actions.rename(name)} /> : null}
    <DeleteExperimentDialog experimentId={deleting && experiment ? experiment.id : null} onClose={() => setDeleting(false)} />
  </header>
}

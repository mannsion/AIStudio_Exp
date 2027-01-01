import { useQueryClient } from '@tanstack/react-query'
import { Grid2x2, Play, Plus, X } from 'lucide-react'
import { useId, useMemo, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { ToggleChip } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { ErrorLine } from '~/components/ui/alert'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { useAction } from '~/lib/hooks/use-action'
import { duration, errorMessage, plural } from '~/lib/format'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import type { MergeAxis, MergeAxisKind, MergePlot, MergeRecipe } from '../../contracts/merge'
import { architectureView } from '../../domain/merge/architectures'
import { axisChoices, axisValueLabel, planPlot } from '../../domain/merge/axes'
import { type MergeExperimentView } from './api'
import { startMergePlot } from './api-runs'
import { refreshMerge } from './hooks'

type Choice = ReturnType<typeof axisChoices>[number]

const KINDS: { kind: MergeAxisKind; label: string; hint: string }[] = [
  { kind: 'strength', label: 'Strength', hint: 'Scales every α of the operation: 0.5 halves the merge, 1 keeps it, 1.5 pushes further.' },
  { kind: 'default', label: 'Default α', hint: 'The α of everything the weight grid leaves alone.' },
  { kind: 'band', label: 'Band', hint: 'One band of blocks (early, middle, late…) set to each value.' },
  { kind: 'block', label: 'Block', hint: 'One block set to each value.' },
  { kind: 'element', label: 'Element', hint: 'One element (attention, mlp…) across every block set to each value.' },
  { kind: 'param', label: 'Setting', hint: 'A setting of the method (density, threshold…) at each value.' },
  { kind: 'input-weight', label: 'Input weight', hint: 'How strongly one input counts, at each value.' },
  { kind: 'preset', label: 'Preset', hint: 'Each weight preset applied to the grid, one cell per preset.' },
  { kind: 'method', label: 'Method', hint: 'Each merge method tried on the same inputs.' },
]
const QUICK = [0, 0.25, 0.5, 0.75, 1]
const choiceKey = (choice: Choice) => `${choice.kind}|${choice.node ?? ''}|${choice.target ?? ''}`
const round = (value: number) => Math.round(value * 10_000) / 10_000

/** Numbers typed as "0.5, 0.75 1" (commas, spaces or semicolons): the finite ones, once each, in the order given. */
function parseValues(text: string): number[] {
  const seen = new Set<number>()
  for (const part of text.split(/[\s,;]+/)) {
    if (!part) continue
    const value = Number(part)
    if (Number.isFinite(value)) seen.add(round(value))
  }
  return [...seen]
}
const spread = (from: number, to: number, count: number) => {
  const steps = Math.max(1, Math.round(count))
  return Array.from({ length: steps }, (_, i) => round(steps === 1 ? from : from + ((to - from) * i) / (steps - 1)))
}
const showNumbers = (values: number[]) => values.join(', ')

/** What one axis is being built from: the kind and target chosen, the numbers typed or the options picked. */
type Draft = { choice: string | null; text: string; picked: string[] }
const EMPTY: Draft = { choice: null, text: '', picked: [] }

function fresh(choice: Choice): Draft {
  if (choice.options) return { choice: choiceKey(choice), text: '', picked: [] }
  const [low, high] = choice.range ?? [0, 1]
  return { choice: choiceKey(choice), text: showNumbers(spread(low, high, 5)), picked: [] }
}
function valuesOf(choice: Choice | null, draft: Draft): (number | string)[] {
  if (!choice) return []
  if (choice.options) return draft.picked.filter((value) => choice.options!.includes(value))
  const values = parseValues(draft.text)
  return choice.range ? values.map((value) => Math.min(choice.range![1], Math.max(choice.range![0], value))).filter((value, i, all) => all.indexOf(value) === i) : values
}
function axisOf(choice: Choice | null, draft: Draft): MergeAxis | null {
  const values = valuesOf(choice, draft)
  return choice && values.length ? { kind: choice.kind, node: choice.node, target: choice.target, values, label: choice.label } : null
}

/** One axis: its kind, its target, its values (typed, quick-filled or picked) as chips. */
function AxisEditor({ title, hint, choices, draft, onChange, onRemove, ids }: {
  title: string; hint: string; choices: Choice[]; draft: Draft; onChange: (draft: Draft) => void; onRemove?: () => void; ids: string
}) {
  const choice = choices.find((item) => choiceKey(item) === draft.choice) ?? null
  const kinds = KINDS.filter((item) => choices.some((candidate) => candidate.kind === item.kind))
  const ofKind = choice ? choices.filter((item) => item.kind === choice.kind) : []
  const [from, setFrom] = useState(0)
  const [to, setTo] = useState(1)
  const [count, setCount] = useState(5)
  const typed = parseValues(draft.text)
  const clipped = choice?.range ? typed.some((value) => value < choice.range![0] || value > choice.range![1]) : false
  const values = valuesOf(choice, draft)
  const set = (numbers: number[]) => onChange({ ...draft, text: showNumbers(numbers) })
  const pickKind = (kind: MergeAxisKind) => {
    if (choice?.kind === kind) return
    const first = choices.find((item) => item.kind === kind)
    if (first) { onChange(fresh(first)); if (first.range) { setFrom(first.range[0]); setTo(first.range[1]) } }
  }

  return <fieldset className="space-y-2.5 rounded-lg border border-border bg-card p-3">
    <legend className="flex items-center gap-1.5 px-1 text-small font-medium">{title}<span className="font-normal text-muted-foreground">{hint}</span></legend>
    <div className="flex flex-wrap items-center gap-1.5">
      {kinds.map((item) => <ToggleChip key={item.kind} active={choice?.kind === item.kind} onClick={() => pickKind(item.kind)} title={item.hint} className="text-small">{item.label}</ToggleChip>)}
      {onRemove ? <Button type="button" variant="ghost" size="xs" className="ml-auto" onClick={onRemove}><X className="size-3" />Remove the {title.slice(0, 1)} axis</Button> : null}
    </div>
    {choice ? <>
      <p className="text-[11px] text-muted-foreground">{KINDS.find((item) => item.kind === choice.kind)?.hint}</p>
      {ofKind.length > 1 ? <FormField label={choice.kind === 'band' ? 'Which band' : choice.kind === 'block' ? 'Which block' : choice.kind === 'element' ? 'Which element' : choice.kind === 'param' ? 'Which setting' : choice.kind === 'input-weight' ? 'Which input' : 'Which'} size="sm" htmlFor={`${ids}-target`}>
        <Select id={`${ids}-target`} value={choiceKey(choice)} onChange={(event) => { const next = ofKind.find((item) => choiceKey(item) === event.target.value); if (next) onChange({ ...fresh(next) }) }} className="h-8">
          {ofKind.map((item) => <option key={choiceKey(item)} value={choiceKey(item)}>{item.label}</option>)}
        </Select>
      </FormField> : <p className="text-small font-medium">{choice.label}</p>}

      {choice.options ? <div className="space-y-1.5">
        <div className="flex flex-wrap gap-1.5">
          {choice.options.map((option) => <ToggleChip key={option} active={draft.picked.includes(option)} className="text-small"
            onClick={() => onChange({ ...draft, picked: draft.picked.includes(option) ? draft.picked.filter((item) => item !== option) : [...draft.picked, option] })}>{option}</ToggleChip>)}
        </div>
        <div className="flex gap-2">
          <Button type="button" variant="ghost" size="xs" onClick={() => onChange({ ...draft, picked: [...choice.options!] })}>Pick all</Button>
          <Button type="button" variant="ghost" size="xs" onClick={() => onChange({ ...draft, picked: [] })}>Clear</Button>
        </div>
      </div> : <>
        <FormField label="Values" size="sm" htmlFor={`${ids}-values`} hint={choice.range ? `Kept within ${choice.range[0]} to ${choice.range[1]}. Separate values with commas or spaces.` : 'Separate values with commas or spaces.'}
          error={clipped ? `Values outside ${choice.range![0]} to ${choice.range![1]} are pulled in.` : null}>
          <Input id={`${ids}-values`} value={draft.text} onChange={(event) => onChange({ ...draft, text: event.target.value })} inputMode="decimal" className="h-8 tabular-nums" />
        </FormField>
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-small text-muted-foreground">Quick fill</span>
          <Button type="button" variant="outline" size="xs" className="tabular-nums" onClick={() => set(choice.range ? QUICK.map((value) => Math.min(choice.range![1], Math.max(choice.range![0], value))).filter((value, i, all) => all.indexOf(value) === i) : QUICK)}>0 .25 .5 .75 1</Button>
          {choice.range ? <Button type="button" variant="outline" size="xs" className="tabular-nums" onClick={() => set(spread(choice.range![0], choice.range![1], 5))}>Full range</Button> : null}
          <span className="mx-1 h-4 w-px bg-border" />
          <NumberBox value={from} step={0.1} ariaLabel="Range start" onCommit={setFrom} className="w-16" />
          <span className="text-small text-muted-foreground">to</span>
          <NumberBox value={to} step={0.1} ariaLabel="Range end" onCommit={setTo} className="w-16" />
          <span className="text-small text-muted-foreground">in</span>
          <NumberBox value={count} min={1} max={25} integer ariaLabel="Steps" onCommit={setCount} className="w-12" />
          <span className="text-small text-muted-foreground">steps</span>
          <Button type="button" variant="outline" size="xs" onClick={() => set(spread(from, to, count))}>Fill</Button>
        </div>
      </>}

      {values.length ? <ul aria-label={`${title} values`} className="flex flex-wrap gap-1.5">
        {values.map((value) => <li key={String(value)} className="flex items-center gap-1 rounded bg-muted px-1.5 py-0.5 text-small tabular-nums">
          {axisValueLabel({ kind: choice.kind }, value)}
          <button type="button" aria-label={`Remove ${value}`} onClick={() => choice.options ? onChange({ ...draft, picked: draft.picked.filter((item) => item !== value) }) : set(values.filter((item) => item !== value) as number[])}
            className="text-muted-foreground outline-none hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring"><X className="size-3" /></button>
        </li>)}
      </ul> : <p className="text-[11px] text-muted-foreground">No values yet.</p>}
    </> : null}
  </fieldset>
}

/** About how long a plot takes, from what this experiment's merges and renders took so far (null until it has done both). */
function estimateSeconds(view: MergeExperimentView, cells: number, prompts: number): number | null {
  const merges = view.experiment.candidates.map((candidate) => candidate.report?.seconds ?? 0).filter((seconds) => seconds > 0)
  const drawn = view.renders.filter((render) => render.status === 'complete' && render.finishedAt !== null).map((render) => (render.finishedAt! - render.createdAt) / 1000).filter((seconds) => seconds > 0).sort((a, b) => a - b)
  if (!merges.length || !drawn.length) return null
  const merge = merges.reduce((sum, seconds) => sum + seconds, 0) / merges.length
  const draw = drawn[Math.floor(drawn.length * 0.25)]!
  return cells * (merge + prompts * draw)
}

/**
 * The XY plot builder: an X axis and an optional Y axis (what to change, which target, at which values), the prompts to draw,
 * the recipe to start from. Every cell becomes a candidate of the base recipe with the axis values applied and is rendered on
 * each chosen prompt. The count and a time estimate are live; plots over the policy's cell limit are refused here.
 */
export function PlotBuilder({ view, onStarted, onCancel }: {
  view: MergeExperimentView
  onStarted?: (plot: MergePlot) => void
  /** Shown as a Cancel button when given (the builder was opened over a list of plots). */
  onCancel?: () => void
}) {
  const { experiment } = view
  const ids = useId()
  const queryClient = useQueryClient()
  const action = useAction()
  const policies = usePolicies()
  const cellsMax = policies.studio.merge.plotCellsMax
  const [name, setName] = useState('')
  const [base, setBase] = useState('')
  const filled = experiment.tests.prompts.filter((prompt) => prompt.prompt.trim())
  const [promptIds, setPromptIds] = useState<string[]>(() => filled.slice(0, 1).map((prompt) => prompt.id))
  const [x, setX] = useState<Draft>(EMPTY)
  const [y, setY] = useState<Draft | null>(null)

  const candidate = experiment.candidates.find((item) => item.id === base) ?? null
  const recipe: MergeRecipe | null = candidate?.recipe ?? experiment.recipe
  const archView = useMemo(() => experiment.architecture ? architectureView(experiment.architecture, 'model', experiment.blocks.model ?? []) : null, [experiment.architecture, experiment.blocks.model])
  const choices = useMemo(() => {
    if (!recipe || !archView) return []
    try { return axisChoices(recipe, archView) } catch { return [] }
  }, [recipe, archView])

  // the first axis starts as the first kind on offer, strength when there is one
  const startChoice = choices.find((item) => item.kind === 'strength') ?? choices[0] ?? null
  const xDraft = x.choice && choices.some((item) => choiceKey(item) === x.choice) ? x : startChoice ? fresh(startChoice) : EMPTY
  const yDraft = y && y.choice && choices.some((item) => choiceKey(item) === y.choice) ? y : null
  const xChoice = choices.find((item) => choiceKey(item) === xDraft.choice) ?? null
  const yChoice = yDraft ? choices.find((item) => choiceKey(item) === yDraft.choice) ?? null : null
  const xAxis = axisOf(xChoice, xDraft)
  const yAxis = yDraft ? axisOf(yChoice, yDraft) : null

  const chosenPrompts = filled.filter((prompt) => promptIds.includes(prompt.id))
  const nx = xAxis?.values.length ?? 0
  const ny = yAxis?.values.length ?? 1
  const plan = useMemo(() => {
    if (!recipe || !archView || !xAxis) return { cells: null as number | null, problem: null as string | null }
    try { return { cells: planPlot(recipe, xAxis, yAxis, archView).length, problem: null } } catch (cause) { return { cells: null, problem: errorMessage(cause) } }
  }, [recipe, archView, xAxis, yAxis])
  const cells = plan.cells ?? nx * ny
  const renderCount = cells * chosenPrompts.length
  const seconds = estimateSeconds(view, cells, chosenPrompts.length)
  const problem = !recipe ? 'There is no recipe to plot yet. Set one up in Build.'
    : !archView || !choices.length ? 'This recipe has nothing an axis could change yet.'
    : !xAxis ? 'Give the X axis at least one value.'
    : yDraft && !yAxis ? 'Give the Y axis at least one value, or remove it.'
    : plan.problem ?? (cells < 2 ? 'A plot needs at least two cells.'
      : cells > cellsMax ? `That is ${cells} cells; at most ${cellsMax} in one plot.`
      : !chosenPrompts.length ? 'Pick at least one prompt to draw.' : null)

  const toggle = (id: string) => setPromptIds((current) => current.includes(id) ? current.filter((item) => item !== id) : [...current, id])
  const start = () => {
    if (problem || !xAxis) return
    void action.run(async () => {
      const plot = await startMergePlot({ data: { id: experiment.id, name: name.trim() || `XY ${(experiment.plots?.length ?? 0) + 1}`, base: candidate?.id ?? null, x: xAxis, y: yAxis, prompts: chosenPrompts.map((prompt) => prompt.id) } })
      refreshMerge(queryClient)
      onStarted?.(plot)
    })
  }

  if (!recipe || !archView) return <EmptyState icon={Grid2x2} title="Nothing to plot yet">Add models and set up a recipe in Build; an XY plot varies one or two of its numbers across a grid of candidates.</EmptyState>

  return <form onSubmit={(event) => { event.preventDefault(); start() }} onKeyDown={(event) => { if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); start() } }}
    className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,1fr)_19rem]" data-merge="plot-builder">
    <div className="min-w-0 space-y-3">
      <div className="grid gap-3 sm:grid-cols-2">
        <FormField label="Name" size="sm" htmlFor={`${ids}-name`}><Input id={`${ids}-name`} value={name} onChange={(event) => setName(event.target.value)} placeholder={`XY ${(experiment.plots?.length ?? 0) + 1}`} maxLength={200} className="h-8" /></FormField>
        <FormField label="Start from" size="sm" htmlFor={`${ids}-base`} hint="Every cell is this recipe with the axis values applied.">
          <Select id={`${ids}-base`} value={base} onChange={(event) => setBase(event.target.value)} className="h-8">
            <option value="">The working recipe</option>
            {experiment.candidates.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.status}</option>)}
          </Select>
        </FormField>
      </div>

      <AxisEditor title="X axis" hint="across the columns" choices={choices} draft={xDraft} onChange={setX} ids={`${ids}-x`} />
      {yDraft ? <AxisEditor title="Y axis" hint="down the rows" choices={choices} draft={yDraft} onChange={setY} onRemove={() => setY(null)} ids={`${ids}-y`} />
        : <Button type="button" variant="outline" size="sm" onClick={() => setY(startChoice && startChoice.kind !== xChoice?.kind ? fresh(startChoice) : fresh(choices.find((item) => item.kind !== xChoice?.kind) ?? choices[0]!))}><Plus className="size-3.5" />Add a Y axis</Button>}

      <fieldset className="space-y-2 rounded-lg border border-border bg-card p-3">
        <legend className="flex items-center gap-1.5 px-1 text-small font-medium">Prompts<span className="font-normal text-muted-foreground">drawn in every cell</span></legend>
        {filled.length ? <div className="flex flex-wrap gap-1.5">
          {filled.map((prompt, index) => <ToggleChip key={prompt.id} active={promptIds.includes(prompt.id)} onClick={() => toggle(prompt.id)} title={prompt.prompt} className="max-w-64 text-small">
            {index + 1} · {prompt.prompt.trim().slice(0, 40)}
          </ToggleChip>)}
        </div> : <p className="text-small text-muted-foreground">Write a test prompt in the Test tab first.</p>}
        <p className="text-[11px] text-muted-foreground">Each prompt is drawn once per cell with its own seed, so a cell differs from its neighbours only by the axes.</p>
      </fieldset>
    </div>

    <aside className="min-w-0 space-y-3 lg:sticky lg:top-0 lg:self-start">
      <div className="space-y-3 rounded-lg border border-border bg-card p-3">
        <h4 className="font-serif text-ui font-semibold">The plot</h4>
        {nx > 0 ? <div className="overflow-hidden" aria-hidden="true">
          <div className="inline-grid gap-0.5" style={{ gridTemplateColumns: `repeat(${Math.min(nx, 14)}, 0.9rem)` }}>
            {Array.from({ length: Math.min(nx, 14) * Math.min(ny, 10) }, (_, i) => <span key={i} className={cn('h-3.5 rounded-sm bg-primary/25', cells > cellsMax && 'bg-destructive/40')} />)}
          </div>
        </div> : null}
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-small">
          <dt className="text-muted-foreground">Grid</dt><dd className="tabular-nums">{nx} × {ny} = {plural(cells, 'cell')}</dd>
          <dt className="text-muted-foreground">Candidates</dt><dd className="tabular-nums">{cells}</dd>
          <dt className="text-muted-foreground">Renders</dt><dd className="tabular-nums">{renderCount} <span className="text-muted-foreground">({plural(chosenPrompts.length, 'prompt')})</span></dd>
          <dt className="text-muted-foreground">Time</dt><dd className="tabular-nums">{seconds !== null ? `about ${duration(seconds * 1000)}` : <span className="text-muted-foreground">after one merge and one render</span>}</dd>
          <dt className="text-muted-foreground">Limit</dt><dd className={cn('tabular-nums', cells > cellsMax && 'text-destructive')}>{cellsMax} cells</dd>
        </dl>
        {problem ? <p role="status" className="text-small text-muted-foreground">{problem}</p> : null}
        <ErrorLine message={action.error} variant="inline" />
        <div className="flex items-center gap-2">
          <Button type="submit" size="sm" disabled={problem !== null || action.busy} title="Start the plot (Ctrl or ⌘ + Enter)"><Play className="size-3.5" />{action.busy ? 'Starting…' : `Plot ${plural(cells, 'cell')}`}</Button>
          {onCancel ? <Button type="button" variant="ghost" size="sm" onClick={onCancel}>Cancel</Button> : null}
        </div>
      </div>
    </aside>
  </form>
}

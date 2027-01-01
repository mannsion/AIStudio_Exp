import { useQueryClient } from '@tanstack/react-query'
import { Plus, Sparkles, X } from 'lucide-react'
import { useId, useMemo, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { Textarea } from '~/components/ui/textarea'
import { useAction } from '~/lib/hooks/use-action'
import { duration, plural } from '~/lib/format'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import type { MergeOptimizeDimension } from '~/plugins/model-studio/contracts/merge'
import { architectureView } from '~/plugins/model-studio/domain/merge/architectures'
import { axisChoices } from '~/plugins/model-studio/domain/merge/axes'
import type { MergeExperimentView } from './api'
import { refreshMerge } from './hooks'
import { startMergeOptimization } from './api-runs'
import { sourceColor } from './theme'

/** The axis kinds an optimizer run can vary: numbers only. */
const NUMERIC: readonly MergeOptimizeDimension['kind'][] = ['band', 'block', 'element', 'param', 'input-weight']
const KIND_LABEL: Record<MergeOptimizeDimension['kind'], string> = { band: 'Bands (α)', block: 'Blocks (α)', element: 'Elements (α)', param: 'Method parameters', 'input-weight': 'Input weights' }
const EXAMPLES = [
  'Sharper, more natural skin and fabric texture without losing the painterly style',
  'Keep the first model’s composition but the second one’s lighting and color',
  'Clean anatomy and consistent faces, no waxy look',
]
/** What a trial costs when nothing has been measured yet, in seconds. */
const GUESS = { merge: 60, render: 25, judge: 6 }

const dimensionKey = (dimension: { kind: string; node: string | null; target: string | null }) => `${dimension.kind}|${dimension.node ?? ''}|${dimension.target ?? ''}`
const mean = (values: number[], fallback: number) => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : fallback

/**
 * The optimizer's setup: a goal in words, the prompts to judge on, the dimensions to vary (bands, blocks, elements, method
 * parameters, input weights) with their ranges, the budget, the population per round, the seed and the recipe to start from.
 * The run merges, renders and has the picture judge score each trial against the goal; the server refuses to start without a
 * picture judge and says why, which shows here.
 */
export function OptimizeBuilder({ view, onStarted, onCancel }: { view: MergeExperimentView; onStarted: (id: string) => void; onCancel?: () => void }) {
  const { experiment, renders } = view
  const policies = usePolicies()
  const maxBudget = (policies.studio.merge as { optimizeBudgetMax?: number }).optimizeBudgetMax ?? 300
  const queryClient = useQueryClient()
  const { run, busy, error } = useAction()
  const id = useId()
  const ready = experiment.candidates.filter((candidate) => candidate.status === 'ready')
  const [name, setName] = useState('')
  const [goal, setGoal] = useState('')
  const [chosen, setChosen] = useState<string[]>(() => experiment.tests.prompts.slice(0, 3).map((prompt) => prompt.prompt))
  const [extra, setExtra] = useState('')
  const [base, setBase] = useState<string>(experiment.view.candidate && ready.some((candidate) => candidate.id === experiment.view.candidate) ? experiment.view.candidate : '')
  const [dimensions, setDimensions] = useState<MergeOptimizeDimension[]>([])
  const [adding, setAdding] = useState('')
  const [budget, setBudget] = useState(24)
  const [population, setPopulation] = useState(6)
  const [seed, setSeed] = useState(() => Math.floor(Math.random() * 99999) + 1)

  const baseRecipe = (base ? experiment.candidates.find((candidate) => candidate.id === base)?.recipe : null) ?? experiment.recipe
  const choices = useMemo(() => {
    if (!baseRecipe || !experiment.architecture) return []
    const architecture = architectureView(experiment.architecture, 'model', experiment.blocks.model ?? [])
    return axisChoices(baseRecipe, architecture).filter((choice) => (NUMERIC as readonly string[]).includes(choice.kind) && choice.range && choice.target)
  }, [baseRecipe, experiment.architecture, experiment.blocks.model])
  const taken = new Set(dimensions.map(dimensionKey))
  const free = choices.filter((choice) => !taken.has(dimensionKey(choice)))
  const groups = (Object.keys(KIND_LABEL) as MergeOptimizeDimension['kind'][]).map((kind) => ({ kind, items: free.filter((choice) => choice.kind === kind) })).filter((group) => group.items.length)

  const prompts = [...chosen, ...(extra.trim() ? [extra.trim()] : [])]
  const perTrial = mean(experiment.candidates.flatMap((candidate) => candidate.report?.seconds ?? []), GUESS.merge)
    + prompts.length * (mean(renders.filter((render) => render.status === 'complete' && render.finishedAt).map((render) => (render.finishedAt! - render.createdAt) / 1000), GUESS.render) + GUESS.judge)
  const seconds = perTrial * budget
  const problems = [
    !goal.trim() ? 'Say what the result should look like.' : null,
    !prompts.length ? 'Pick at least one prompt.' : null,
    !dimensions.length ? 'Choose at least one dimension to vary.' : null,
    !baseRecipe ? 'There is no recipe to start from.' : null,
  ].filter((item): item is string => item !== null)

  function addDimension(key: string) {
    const choice = choices.find((item) => dimensionKey(item) === key)
    if (!choice?.range || !choice.target) return
    const kind = choice.kind as MergeOptimizeDimension['kind']
    setDimensions((current) => [...current, { kind, node: choice.node, target: choice.target!, min: choice.range![0], max: choice.range![1] }])
    setAdding('')
  }
  const setRange = (index: number, patch: Partial<MergeOptimizeDimension>) => setDimensions((current) => current.map((item, at) => at === index ? { ...item, ...patch } : item))
  const labelOf = (dimension: MergeOptimizeDimension) => choices.find((choice) => dimensionKey(choice) === dimensionKey(dimension))?.label ?? `${dimension.kind} ${dimension.target}`
  const rangeOf = (dimension: MergeOptimizeDimension) => choices.find((choice) => dimensionKey(choice) === dimensionKey(dimension))?.range ?? [dimension.min, dimension.max]

  function start() {
    void run(async () => {
      const result = await startMergeOptimization({ data: { id: experiment.id, name: name.trim() || goal.trim().slice(0, 48) || 'Optimizer run', goal: goal.trim(), prompts, dimensions, budget, population, seed, base: base || null } })
      refreshMerge(queryClient)
      onStarted(result.id)
    })
  }

  return <form data-merge="optimize-builder" className="space-y-4" onSubmit={(event) => { event.preventDefault(); if (!problems.length && !busy) start() }}>
    <div className="flex items-baseline gap-2">
      <h3 className="font-serif text-ui font-semibold">New optimizer run</h3>
      <span className="text-small text-muted-foreground">Merges, renders and has the picture judge score each trial against your goal.</span>
    </div>

    <FormField size="sm" label="Goal" htmlFor={`${id}-goal`} hint="What the judge looks for in the pictures. Describe the look, not the prompt.">
      <Textarea id={`${id}-goal`} value={goal} onChange={(event) => setGoal(event.target.value)} rows={3} placeholder={EXAMPLES[0]} />
      <div className="mt-1.5 flex flex-wrap gap-1.5">
        {EXAMPLES.map((example) => <button key={example} type="button" onClick={() => setGoal(example)} className="max-w-full truncate rounded-full border border-border px-2 py-0.5 text-[11px] text-muted-foreground transition-colors duration-150 hover:border-primary/50 hover:text-foreground" title={example}>{example}</button>)}
      </div>
    </FormField>

    <FormField size="sm" label={`Prompts (${prompts.length})`} hint="Every trial is rendered on each; the score is the mean.">
      {experiment.tests.prompts.length
        ? <div className="flex flex-wrap gap-1.5">
          {experiment.tests.prompts.map((prompt) => {
            const on = chosen.includes(prompt.prompt)
            return <button key={prompt.id} type="button" aria-pressed={on} title={prompt.prompt}
              onClick={() => setChosen((current) => on ? current.filter((item) => item !== prompt.prompt) : [...current, prompt.prompt])}
              className={cn('max-w-64 truncate rounded-md border px-2 py-1 text-small transition-colors duration-150', on ? 'border-primary bg-primary/10 text-foreground' : 'border-border text-muted-foreground hover:border-primary/50')}>{prompt.prompt}</button>
          })}
        </div>
        : <p className="text-small text-muted-foreground">The Test tab has no prompts yet; write one below.</p>}
      <Input value={extra} onChange={(event) => setExtra(event.target.value)} placeholder="Another prompt…" aria-label="Another prompt" className="mt-1.5 h-8" />
    </FormField>

    <FormField size="sm" label="Start from" htmlFor={`${id}-base`} hint="The recipe the trials vary. Dimensions are listed for it.">
      <Select id={`${id}-base`} value={base} onChange={(event) => { setBase(event.target.value); setDimensions([]) }} className="h-8">
        <option value="">The working recipe</option>
        {ready.map((candidate) => <option key={candidate.id} value={candidate.id}>{candidate.name}{candidate.score != null ? ` · score ${candidate.score.toFixed(2)}` : ''}</option>)}
      </Select>
    </FormField>

    <div className="space-y-2 rounded-lg border border-border bg-muted/20 p-3">
      <div className="flex items-center gap-2">
        <p className="text-small font-medium">Dimensions to vary ({dimensions.length})</p>
        <div className="ml-auto flex items-center gap-1.5">
          <Select aria-label="Add a dimension" value={adding} disabled={!groups.length} onChange={(event) => addDimension(event.target.value)} className="h-7 w-56" containerClassName="w-56">
            <option value="">{groups.length ? 'Add a dimension…' : 'Nothing left to add'}</option>
            {groups.map((group) => <optgroup key={group.kind} label={KIND_LABEL[group.kind]}>
              {group.items.map((choice) => <option key={dimensionKey(choice)} value={dimensionKey(choice)}>{choice.label}</option>)}
            </optgroup>)}
          </Select>
        </div>
      </div>
      {dimensions.length
        ? <ul className="space-y-2">
          {dimensions.map((dimension, index) => {
            const [low, high] = rangeOf(dimension)
            const step = (high - low) / 100 || 0.01
            return <li key={dimensionKey(dimension)} className="grid grid-cols-[1fr_auto] items-center gap-x-2 gap-y-1 rounded-md border border-border bg-background p-2">
              <span className="flex min-w-0 items-center gap-1.5">
                <span className="size-2 shrink-0 rounded-full" style={{ background: sourceColor(String.fromCharCode(65 + (index % 8))) }} aria-hidden="true" />
                <span className="truncate text-small font-medium" title={labelOf(dimension)}>{labelOf(dimension)}</span>
                <span className="shrink-0 text-[10px] text-muted-foreground">{dimension.kind}</span>
              </span>
              <button type="button" aria-label={`Remove ${labelOf(dimension)}`} onClick={() => setDimensions((current) => current.filter((_, at) => at !== index))}
                className="grid size-6 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-foreground"><X className="size-3.5" /></button>
              <div className="col-span-2 grid grid-cols-[4rem_1fr_4rem_1fr] items-center gap-2">
                <NumberBox value={dimension.min} min={low} max={dimension.max} step={step} ariaLabel="Minimum" onCommit={(min) => setRange(index, { min })} />
                <input type="range" aria-label="Minimum" min={low} max={high} step={step} value={dimension.min} onChange={(event) => setRange(index, { min: Math.min(Number(event.target.value), dimension.max) })} className="accent-primary" />
                <NumberBox value={dimension.max} min={dimension.min} max={high} step={step} ariaLabel="Maximum" onCommit={(max) => setRange(index, { max })} />
                <input type="range" aria-label="Maximum" min={low} max={high} step={step} value={dimension.max} onChange={(event) => setRange(index, { max: Math.max(Number(event.target.value), dimension.min) })} className="accent-primary" />
              </div>
            </li>
          })}
        </ul>
        : <EmptyState variant="inline" title="Add the weights the run may change.">Bands or blocks of α, a method parameter, or how much an input counts. Fewer dimensions search faster.</EmptyState>}
    </div>

    <div className="grid gap-3 sm:grid-cols-4">
      <FormField size="sm" label="Budget" hint={`candidates in all, up to ${maxBudget}`}><NumberBox value={budget} integer min={1} max={maxBudget} ariaLabel="Budget" onCommit={setBudget} /></FormField>
      <FormField size="sm" label="Population" hint="candidates per round"><NumberBox value={population} integer min={1} max={Math.max(1, budget)} ariaLabel="Population" onCommit={setPopulation} /></FormField>
      <FormField size="sm" label="Seed" hint="same seed, same search"><NumberBox value={seed} integer min={0} ariaLabel="Seed" onCommit={setSeed} /></FormField>
      <FormField size="sm" label="Name" htmlFor={`${id}-name`} hint="optional"><Input id={`${id}-name`} value={name} onChange={(event) => setName(event.target.value)} className="h-8" maxLength={120} /></FormField>
    </div>

    <div className="flex flex-wrap items-center gap-3 border-t border-border pt-3">
      <p className="text-small text-muted-foreground">About <span className="font-medium text-foreground tabular-nums">{duration(seconds * 1000)}</span> for {plural(budget, 'candidate')} in {Math.ceil(budget / Math.max(1, population))} rounds on {plural(prompts.length, 'prompt')}.</p>
      {error ? <p role="alert" className="basis-full text-small text-destructive">{error}</p> : null}
      {!error && problems.length ? <p className="basis-full text-[11px] text-muted-foreground">{problems[0]}</p> : null}
      <div className="ml-auto flex items-center gap-2">
        {onCancel ? <Button type="button" variant="outline" onClick={onCancel}>Cancel</Button> : null}
        <Button type="submit" disabled={Boolean(problems.length) || busy}>{busy ? <Plus className="size-4 animate-pulse" /> : <Sparkles className="size-4" />}{busy ? 'Starting…' : 'Start optimizing'}</Button>
      </div>
    </div>
  </form>
}

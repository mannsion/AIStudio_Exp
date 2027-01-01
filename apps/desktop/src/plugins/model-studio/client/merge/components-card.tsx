import { Plus, X } from 'lucide-react'
import type { ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import { NumberBox } from '~/components/ui/number-input'
import { Segmented } from '~/components/ui/segmented'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import { Tip } from '~/components/ui/tooltip'
import type { ComponentRecipe, MergeComponent, MergeExperiment, MergeMethodId, MergeRecipe } from '~/plugins/model-studio/contracts/merge'
import { emptyWeights } from '~/plugins/model-studio/domain/merge/matrix'
import { MERGE_METHOD_GROUPS, MERGE_METHODS } from '~/plugins/model-studio/domain/merge/methods'
import { componentPool, isMerge, type MergedComponent, type MergeMethod, type MergeView, newMerge, roleOf, type SourceRole, usesInputWeights, withMethod, withRole } from './hooks'
import { SliderField } from './ingredients'
import type { SourceFeeds } from './source-picker'
import { SourceBadge } from './theme'

type Change = (update: (recipe: MergeRecipe) => MergeRecipe, label?: string) => void
type Params = Record<string, number | boolean>

/** The head of a popover panel: its title and one muted line. */
export function PanelHead({ title, hint, children }: { title: string; hint?: string; children?: ReactNode }) {
  return <div className="flex items-start gap-2">
    <div className="min-w-0 flex-1">
      <h3 className="font-serif text-ui font-semibold">{title}</h3>
      {hint ? <p className="text-small text-muted-foreground">{hint}</p> : null}
    </div>
    {children}
  </div>
}

/** A method's parameters as sliders (numbers with a real range), number boxes (tiny ones such as an epsilon) and switches. */
export function ParamRows({ spec, params, onChange }: { spec: MergeMethod; params: Params; onChange: (params: Params) => void }) {
  if (!spec.params.length) return null
  return <div className="space-y-3 rounded-lg border border-border bg-background/50 p-2.5">
    {spec.params.map((param) => {
      const value = params[param.name] ?? param.default
      const set = (next: number | boolean) => onChange({ ...params, [param.name]: next })
      if (param.kind === 'boolean') {
        return <label key={param.name} className="flex items-start justify-between gap-3">
          <span className="min-w-0"><span className="block text-small font-medium">{param.label}</span><span className="block text-[10px] text-muted-foreground">{param.hint}</span></span>
          <Switch checked={value === true} onCheckedChange={set} aria-label={param.label} />
        </label>
      }
      const min = param.min ?? 0
      const max = param.max ?? Math.max(1, Number(param.default) * 2)
      const number = typeof value === 'number' ? value : Number(param.default)
      if (max - min >= 0.5) return <SliderField key={param.name} label={param.label} hint={param.hint} value={number} min={min} max={max} step={param.step ?? (max - min > 20 ? 1 : 0.01)} onChange={set} />
      return <div key={param.name} className="flex items-start justify-between gap-3">
        <span className="min-w-0"><span className="block text-small font-medium">{param.label}</span><span className="block text-[10px] text-muted-foreground">{param.hint}</span></span>
        <NumberBox value={number} min={min} max={max} step={param.step ?? (max - min) / 100} ariaLabel={param.label} className="w-24" onCommit={set} />
      </div>
    })}
  </div>
}

type Which = { key: 'textEncoder' | 'vae'; component: Extract<MergeComponent, 'text_encoder' | 'vae'>; label: string; noun: string }
const WHICH: Which[] = [
  { key: 'textEncoder', component: 'text_encoder', label: 'Text encoder', noun: 'text encoder' },
  { key: 'vae', component: 'vae', label: 'VAE', noun: 'VAE' },
]

/** One of the two other components: the engine's own, one source kept, or merged from several files. */
function ComponentEditor({ which, experiment, recipe, view, onChange, onAdd, onRemove }: {
  which: Which
  experiment: MergeExperiment
  recipe: MergeRecipe
  view: MergeView | null
  onChange: Change
  onAdd: (feeds: SourceFeeds) => void
  onRemove: (source: string) => void
}) {
  const checkpoint = experiment.architecture === 'sdxl'
  // FLUX.1 pairs two text encoders; a merge there changes the diffusion model only and keeps the engine's pair
  const locked = which.key === 'textEncoder' && experiment.architecture === 'flux1'
  const pool = componentPool(experiment, which.component)
  const sources = experiment.sources.filter((source) => pool.includes(source.id))
  const current: ComponentRecipe = recipe[which.key]
  const merged = isMerge(current) ? current : null
  const spec = merged ? MERGE_METHODS[merged.method] : null
  const set = (next: ComponentRecipe) => onChange((state) => ({ ...state, [which.key]: next }))
  const edit = (change: (component: MergedComponent) => MergedComponent, label?: string) => onChange((state) => {
    const component = state[which.key]
    return isMerge(component) ? { ...state, [which.key]: change(component) } : state
  }, label ? `${which.key}.${label}` : undefined)

  const options: { value: ComponentRecipe['mode']; label: string }[] = [
    ...(checkpoint ? [] : [{ value: 'engine' as const, label: 'Engine’s own' }]),
    { value: 'keep', label: 'Keep one' }, { value: 'merge', label: 'Merge' },
  ]
  function setMode(mode: ComponentRecipe['mode']) {
    if (mode === 'engine') set({ mode: 'engine' })
    else if (mode === 'keep') set({ mode: 'keep', source: pool[0] ?? 'A' })
    else set(newMerge(MERGE_METHODS.weighted_sum, pool, view))
  }

  return <div className="space-y-2.5" data-merge={`component:${which.component}`}>
    <div className="flex items-center justify-between gap-2">
      <h4 className="text-small font-medium">{which.label}</h4>
      {locked ? null : <Segmented label={`${which.label} mode`} value={current.mode === 'graph' ? 'merge' : current.mode} onChange={setMode} options={options} />}
    </div>
    {locked ? <p className="text-[11px] text-muted-foreground">FLUX.1 pairs two text encoders; the engine’s own pair is used.</p> : null}
    {!locked && current.mode === 'engine' ? <p className="text-[11px] text-muted-foreground">The engine loads its own {which.noun}; nothing is merged or replaced.</p> : null}
    {!locked && current.mode === 'keep'
      ? <div className="flex items-center gap-2">
        <Select aria-label={`${which.label} to keep`} value={current.source} onChange={(event) => set({ mode: 'keep', source: event.target.value })} containerClassName="min-w-0 flex-1" className="h-8">
          {sources.map((source) => <option key={source.id} value={source.id}>{source.id} · {source.name}</option>)}
          {!sources.some((source) => source.id === current.source) ? <option value={current.source}>{current.source}</option> : null}
        </Select>
        {checkpoint ? null : <Button variant="outline" size="sm" onClick={() => onAdd(which.component)}><Plus className="size-3.5" />Add</Button>}
      </div>
      : null}
    {!locked && merged && spec
      ? <div className="space-y-2.5">
        {sources.length
          ? <ul className="space-y-1.5">
            {sources.map((source) => {
              const role = roleOf(merged, source.id)
              const weight = merged.inputs.find((input) => input.source === source.id)?.weight ?? 1
              return <li key={source.id} className="flex items-center gap-2 rounded-lg border border-border bg-background/60 p-1.5">
                <SourceBadge id={source.id} />
                <span className="min-w-0 flex-1 truncate text-small" title={source.name}>{source.name}</span>
                <Select aria-label={`Role of ${source.name}`} value={role} containerClassName="w-24"
                  onChange={(event) => edit((component) => withRole(component, MERGE_METHODS[component.method], pool, source.id, event.target.value as SourceRole))} className="h-7 pl-2 text-small">
                  {spec.needsBase ? <option value="base">Base</option> : null}
                  <option value="input">Input</option>
                  <option value="off">Not used</option>
                </Select>
                {role === 'input' && usesInputWeights(spec)
                  ? <NumberBox value={weight} min={0} max={4} step={0.1} ariaLabel={`Weight of ${source.name}`} className="w-16"
                    onCommit={(value) => edit((component) => ({ ...component, inputs: component.inputs.map((input) => input.source === source.id ? { ...input, weight: value } : input) }))} />
                  : null}
                {checkpoint ? null : <Tip label="Remove this file from the experiment"><Button variant="ghost" size="icon-sm" aria-label={`Remove ${source.name}`} onClick={() => onRemove(source.id)}><X className="size-3.5" /></Button></Tip>}
              </li>
            })}
          </ul>
          : <p className="text-small text-muted-foreground">{checkpoint ? 'Add the checkpoints in Ingredients.' : `Add the ${which.noun} files to merge.`}</p>}
        {checkpoint ? null : <Button variant="outline" size="sm" onClick={() => onAdd(which.component)}><Plus className="size-3.5" />Add {which.noun}</Button>}
        <Select aria-label={`${which.label} method`} value={merged.method} className="h-8"
          onChange={(event) => edit((component) => withMethod(component, MERGE_METHODS[event.target.value as MergeMethodId], MERGE_METHODS[component.method], pool))}>
          {MERGE_METHOD_GROUPS.map((group) => <optgroup key={group.id} label={group.label}>
            {Object.values(MERGE_METHODS).filter((item) => item.group === group.id).map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
          </optgroup>)}
        </Select>
        <p className="text-[11px] text-muted-foreground">{spec.description}</p>
        <ParamRows spec={spec} params={merged.params} onChange={(params) => edit((component) => ({ ...component, params }), 'params')} />
        {view
          ? <SliderField label={`α everywhere (${spec.alphaLabel})`} hint="Sets every block the same."
            value={merged.weights.default} min={0} max={spec.group === 'blend' || spec.group === 'average' || spec.group === 'structure' ? 1 : 2} step={0.01}
            onChange={(value) => edit((component) => ({ ...component, weights: emptyWeights(view, value) }), 'alpha')} />
          : null}
      </div>
      : null}
  </div>
}

/** What the text encoder and the VAE are in one word each, for the chip that opens this panel. */
export function componentsSummary(recipe: MergeRecipe | null): string {
  if (!recipe) return 'Text encoder & VAE'
  const word = (component: ComponentRecipe) => component.mode === 'engine' ? 'stock' : component.mode === 'keep' ? `from ${component.source}` : 'merged'
  const [encoder, vae] = [word(recipe.textEncoder), word(recipe.vae)]
  return encoder === vae ? `Text encoder & VAE: ${encoder}` : `Text encoder: ${encoder} · VAE: ${vae}`
}

/**
 * Text encoder & VAE: each is the engine’s own, one source kept as it is, or merged from several files (a checkpoint such as
 * SDXL holds all three in one file, so its parts are kept or merged from the checkpoints). Hosted in the bottom bar's popover.
 */
export function ComponentsCard({ experiment, recipe, views, onChange, onAdd, onRemove }: {
  experiment: MergeExperiment
  recipe: MergeRecipe | null
  views: Partial<Record<MergeComponent, MergeView>>
  onChange: Change
  onAdd: (feeds: SourceFeeds) => void
  onRemove: (source: string) => void
}) {
  return <div className="space-y-3">
    <PanelHead title="Text encoder & VAE" hint="What the prompt is read with and what turns the picture into pixels." />
    {recipe
      ? WHICH.map((which, index) => <div key={which.key} className={index ? 'border-t border-border pt-3' : undefined}>
        <ComponentEditor which={which} experiment={experiment} recipe={recipe} view={views[which.component] ?? null} onChange={onChange} onAdd={onAdd} onRemove={onRemove} />
      </div>)
      : <p className="text-small text-muted-foreground">Available once the experiment has a model.</p>}
  </div>
}

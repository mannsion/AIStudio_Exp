import { Plus, X } from 'lucide-react'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { NumberBox } from '~/components/ui/number-input'
import { Tip } from '~/components/ui/tooltip'
import { plural } from '~/lib/format'
import { usePolicies } from '~/lib/policies/context'
import type { MergeExperiment, MergeLora, MergeRecipe } from '~/plugins/model-studio/contracts/merge'
import { PanelHead } from './components-card'
import { SliderField } from './ingredients'
import { SourceBadge } from './theme'

/** How many LoRAs a recipe uses, for the chip that opens this panel. */
export function lorasSummary(experiment: MergeExperiment, recipe: MergeRecipe | null): string {
  const used = recipe?.loras.filter((item) => experiment.sources.some((source) => source.id === item.source)).length ?? 0
  return used ? `LoRAs baked in: ${used}` : 'Bake in LoRAs'
}

/**
 * LoRAs. In a model experiment these are baked into the merged model after the merge (strength × the α of each block, so a
 * LoRA can be laid on only the late blocks); in a LoRA experiment they are the LoRAs being merged into one, with the
 * rank the result is made at. Hosted in the bottom bar's popover.
 */
export function LoraCard({ experiment, recipe, onChange, onAdd, onRemove }: {
  experiment: MergeExperiment
  recipe: MergeRecipe | null
  onChange: (update: (recipe: MergeRecipe) => MergeRecipe, label?: string) => void
  onAdd: () => void
  onRemove: (source: string) => void
}) {
  const policies = usePolicies()
  const strength = policies.validation.loraStrength
  const sources = experiment.sources.filter((source) => source.feeds === 'lora')
  const merging = experiment.mergeKind === 'lora'
  const title = merging ? 'LoRAs to merge' : 'LoRAs'
  const full = experiment.sources.length >= policies.studio.merge.sourcesMax || sources.length >= policies.studio.merge.lorasMax
  if (!recipe) return <div className="space-y-3"><PanelHead title={title} /><p className="text-small text-muted-foreground">Available once the experiment has a model.</p></div>

  const used = (id: string) => recipe.loras.find((item) => item.source === id)
  const patch = (id: string, change: Partial<MergeLora>) => onChange((current) => ({ ...current, loras: current.loras.map((item) => item.source === id ? { ...item, ...change } : item) }), `lora.${id}`)
  const use = (id: string) => onChange((current) => ({ ...current, loras: [...current.loras, { source: id, strength: 1, clipStrength: 1, weights: null }] }))
  const remove = (id: string) => {
    onChange((current) => ({ ...current, loras: current.loras.filter((item) => item.source !== id) }))
    onRemove(id)
  }
  const baked = recipe.loras.filter((item) => sources.some((source) => source.id === item.source)).length

  return <div className="space-y-3" data-merge="loras">
    <PanelHead title={title} hint={baked ? `${plural(baked, 'LoRA')} ${merging ? 'merged' : 'baked in after the merge'}` : merging ? 'Merge several LoRAs into one.' : 'Optional: bake a LoRA into the merged model.'}>
      <Button variant="outline" size="sm" disabled={full} onClick={onAdd}><Plus className="size-3.5" />Add LoRA</Button>
    </PanelHead>
    {sources.length
      ? <ul className="space-y-2">
        {sources.map((source) => {
          const entry = used(source.id)
          return <li key={source.id} className="rounded-lg border border-border bg-background/60 p-2">
            <div className="flex items-center gap-2">
              <SourceBadge id={source.id} />
              <div className="min-w-0 flex-1">
                <p className="truncate text-small font-medium" title={source.name}>{source.name}{source.version ? <span className="font-normal text-muted-foreground"> · {source.version}</span> : null}</p>
                {source.triggerWords.length ? <p className="truncate font-mono text-[10px] text-muted-foreground">{source.triggerWords.slice(0, 3).join(', ')}</p> : null}
              </div>
              {entry ? null : <Button variant="outline" size="xs" onClick={() => use(source.id)}>Use</Button>}
              <Tip label="Remove this LoRA from the experiment"><Button variant="ghost" size="icon-sm" aria-label={`Remove ${source.name}`} onClick={() => remove(source.id)}><X className="size-3.5" /></Button></Tip>
            </div>
            {entry
              ? <div className="mt-2 flex items-end gap-3">
                <div className="min-w-0 flex-1"><SliderField label={merging ? 'Strength' : 'Strength (model)'} value={entry.strength} min={strength.min} max={strength.max} step={0.05} onChange={(value) => patch(source.id, { strength: value })} /></div>
                {merging
                  ? null
                  : <div className="shrink-0 space-y-1">
                    <p className="text-small font-medium">Text</p>
                    <NumberBox value={entry.clipStrength} min={strength.min} max={strength.max} step={0.05} ariaLabel={`Text strength of ${source.name}`} className="w-16" onCommit={(value) => patch(source.id, { clipStrength: value })} />
                  </div>}
              </div>
              : <p className="mt-1.5 text-[11px] text-muted-foreground">On the list, but not used in the merge.</p>}
          </li>
        })}
      </ul>
      : <EmptyState variant="inline" title={merging ? 'No LoRAs yet.' : 'No LoRAs baked in.'}>
        {merging ? 'Add the LoRAs to merge into one. The result is a new LoRA at the rank you choose.' : 'Add a LoRA to bake into the merged model.'}
      </EmptyState>}
    {merging && recipe.lora
      ? <div className="flex items-center justify-between gap-3 rounded-lg border border-border bg-background/50 p-2.5">
        <span className="min-w-0"><span className="block text-small font-medium">Rank of the result</span><span className="block text-[10px] text-muted-foreground">Empty keeps every rank (concatenating adds them up); a number compresses with SVD.</span></span>
        <NumberBox value={recipe.lora.rank} allowEmpty integer min={1} max={policies.studio.merge.loraRankMax} ariaLabel="Rank" placeholder="all" className="w-20"
          onCommit={(rank) => onChange((current) => current.lora ? { ...current, lora: { ...current.lora, rank } } : current)} />
      </div>
      : null}
  </div>
}
